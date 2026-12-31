"""Inject controllable quality issues into otherwise clean interviews.

Each function mutates an InterviewRecord in place and sets the matching
interview- and question-level labels. Issue assignment happens in generator.py
so prevalence stays a simple independent Bernoulli draw per interview.
"""

from __future__ import annotations

from datetime import timedelta
from typing import List, Optional

import numpy as np

from survey_forge.baseline import EnumeratorProfile, InterviewRecord, QuestionRecord
from survey_forge.questionnaire import BATTERIES, QUESTION_BY_ID


def _asked(interview: InterviewRecord) -> List[QuestionRecord]:
    return interview.asked_questions()


def _lerp(extreme: float, subtle: float, difficulty: float) -> float:
    """Interpolate from the current extreme value (difficulty=1) toward a subtler one."""
    return extreme + (1.0 - difficulty) * (subtle - extreme)


def apply_speeding(
    interview: InterviewRecord,
    rng: np.random.Generator,
    difficulty: float = 1.0,
) -> None:
    """Compress a contiguous block of asked questions to implausible times.

    Speeding is applied to a middle or late stretch of the interview, which
    matches the common pattern of rushing after the enumerator settles in.
    Answers are left unchanged: the interview still has responses, they were
    just captured too quickly.
    """
    asked = _asked(interview)
    if len(asked) < 4:
        return

    block_len = int(rng.integers(4, min(10, len(asked)) + 1))
    start_idx = int(rng.integers(1, len(asked) - block_len + 1))
    block = asked[start_idx : start_idx + block_len]

    for row in block:
        question = QUESTION_BY_ID[row.question_id]
        # Well below the plausible floor, but not identically zero.
        # Lower difficulty raises both ends of the speeding window.
        extreme_ceiling = max(0.6, question.min_plausible_sec * 0.45)
        subtle_ceiling = max(extreme_ceiling + 0.35, question.min_plausible_sec * 0.92)
        ceiling = _lerp(extreme_ceiling, subtle_ceiling, difficulty)
        floor = _lerp(0.4, min(ceiling - 0.15, question.min_plausible_sec * 0.55), difficulty)
        floor = min(floor, ceiling - 0.05)
        row.time_spent_sec = round(float(rng.uniform(floor, ceiling)), 2)
        row.is_speeding = True
        row.n_backs = 0
        row.n_changes = 0
        # response_pattern is intentionally preserved.

    interview.has_speeding = True


def apply_straightlining(interview: InterviewRecord, rng: np.random.Generator) -> None:
    """Overwrite a realistic Likert battery with one repeated value.

    Clean generation already produces differentiated battery answers. This
    injector replaces those answers with a constant, which is the detectable
    straightlining pattern. The repeated value is either the respondent's
    first battery answer or a common satisficing choice (1, 3, or 5).
    """
    asked_ids = {q.question_id for q in _asked(interview)}
    battery_names = [name for name, items in BATTERIES.items() if all(qid in asked_ids for qid in items)]
    if not battery_names:
        return

    n_batteries = 2 if (len(battery_names) > 1 and rng.random() < 0.35) else 1
    chosen = list(rng.choice(battery_names, size=n_batteries, replace=False))
    rows_by_id = {q.question_id: q for q in interview.questions}

    for battery_name in chosen:
        first_id = BATTERIES[battery_name][0]
        first_answer = rows_by_id[first_id].response_pattern
        if first_answer in {"1", "2", "3", "4", "5"} and rng.random() < 0.45:
            value = first_answer
        else:
            # Straightliners often park on an endpoint or the midpoint.
            value = str(rng.choice(["1", "3", "5"], p=[0.30, 0.25, 0.45]))
        for qid in BATTERIES[battery_name]:
            row = rows_by_id[qid]
            row.response_pattern = value
            row.is_straightlining = True
            # Straightlining is usually a bit faster than careful differentiation.
            row.time_spent_sec = round(max(1.2, row.time_spent_sec * float(rng.uniform(0.55, 0.80))), 2)

    interview.has_straightlining = True


def apply_fabricated_timing(
    interview: InterviewRecord,
    rng: np.random.Generator,
    pattern: Optional[str] = None,
    difficulty: float = 1.0,
) -> str:
    """Make timing look filled-in after the interview rather than observed.

    One of three simple patterns is chosen:
    - too_regular: asked items all receive nearly the same duration
    - duration_mismatch: interview length does not match the sum of item times
    - timestamp_mismatch: end timestamp is inconsistent with start + duration

    Speeding items are left untouched so a co-occurring speeding label still
    matches short observed times. Returns the pattern name for later repair.
    """
    asked = _asked(interview)
    if not asked:
        interview.has_fabricated_timing = True
        return pattern or "duration_mismatch"

    if pattern is None:
        pattern = str(rng.choice(["too_regular", "duration_mismatch", "timestamp_mismatch"]))

    editable = [row for row in asked if not row.is_speeding]

    if pattern == "too_regular":
        # Fabricators often type a round number such as 10 or 15 seconds.
        fill = float(rng.choice([8.0, 10.0, 12.0, 15.0]))
        jitter_half = _lerp(0.15, 2.0, difficulty)
        for row in editable:
            jitter = float(rng.uniform(-jitter_half, jitter_half))
            row.time_spent_sec = round(fill + jitter, 2)
            row.is_fabricated_timing = True
        asked_sum = sum(q.time_spent_sec for q in asked)
        interview.total_duration_sec = round(asked_sum + float(rng.uniform(20.0, 40.0)), 2)
        interview.end_timestamp = interview.start_timestamp + timedelta(seconds=interview.total_duration_sec)

    elif pattern == "duration_mismatch":
        asked_sum = sum(q.time_spent_sec for q in asked)
        # Reported interview length is far from the item-time total.
        if rng.random() < 0.5:
            low = _lerp(0.35, 0.78, difficulty)
            high = _lerp(0.55, 0.90, difficulty)
            interview.total_duration_sec = round(asked_sum * float(rng.uniform(low, high)), 2)
        else:
            low = _lerp(1.7, 1.12, difficulty)
            high = _lerp(2.4, 1.28, difficulty)
            extra = _lerp(80.0, 20.0, difficulty)
            interview.total_duration_sec = round(asked_sum * float(rng.uniform(low, high)) + extra, 2)
        interview.end_timestamp = interview.start_timestamp + timedelta(seconds=interview.total_duration_sec)
        for row in asked:
            row.is_fabricated_timing = True

    else:  # timestamp_mismatch
        # Duration field looks plausible, but the clock times do not support it.
        drift_low = _lerp(90.0, 25.0, difficulty)
        drift_high = _lerp(240.0, 70.0, difficulty)
        drift = float(rng.choice([-1.0, 1.0]) * rng.uniform(drift_low, drift_high))
        interview.end_timestamp = interview.start_timestamp + timedelta(
            seconds=interview.total_duration_sec + drift
        )
        for row in asked:
            row.is_fabricated_timing = True

    interview.has_fabricated_timing = True
    return pattern


def apply_navigation_anomaly(
    interview: InterviewRecord,
    rng: np.random.Generator,
    difficulty: float = 1.0,
) -> None:
    """Add excessive backs, skips, or edits on a handful of asked items."""
    asked = _asked(interview)
    if len(asked) < 3:
        return

    n_targets = int(rng.integers(2, min(6, len(asked)) + 1))
    target_idx = rng.choice(len(asked), size=n_targets, replace=False)

    for idx in target_idx:
        row = asked[int(idx)]
        style = str(rng.choice(["backs", "skips", "changes", "mixed"]))
        if style == "backs":
            row.n_backs = int(rng.integers(3, 8))
        elif style == "skips":
            row.n_skips = int(rng.integers(2, 5))
        elif style == "changes":
            row.n_changes = int(rng.integers(3, 7))
        else:
            row.n_backs = int(rng.integers(2, 5))
            row.n_skips = int(rng.integers(1, 3))
            row.n_changes = int(rng.integers(2, 5))
        if difficulty < 1.0:
            # Keep the same RNG draws, then shrink counts toward milder anomalies.
            row.n_backs = max(1, int(round(row.n_backs * _lerp(1.0, 0.45, difficulty)))) if row.n_backs else 0
            row.n_skips = max(1, int(round(row.n_skips * _lerp(1.0, 0.50, difficulty)))) if row.n_skips else 0
            row.n_changes = max(1, int(round(row.n_changes * _lerp(1.0, 0.45, difficulty)))) if row.n_changes else 0
        row.is_navigation_anomaly = True
        # Chaotic navigation inflates item time even when answers look ordinary.
        extra = 4.0 * row.n_backs + 2.5 * row.n_skips + 2.0 * row.n_changes
        row.time_spent_sec = round(row.time_spent_sec + extra, 2)

    interview.has_navigation_anomaly = True


def apply_gps_clustering(
    interview: InterviewRecord,
    enumerator: EnumeratorProfile,
    rng: np.random.Generator,
    difficulty: float = 1.0,
) -> None:
    """Snap interview GPS to an enumerator-specific depot with tiny jitter.

    Clean interviews record household coordinates that vary within a cluster.
    Clustered interviews look as if the enumerator reused one office or home
    location instead of capturing GPS at the dwelling.
    """
    # difficulty=1 keeps the current tight depot jitter; lower values spread GPS out.
    sigma = _lerp(0.00004, 0.0016, difficulty)
    interview.gps_lat = round(float(enumerator.depot_lat + rng.normal(0.0, sigma)), 6)
    interview.gps_lon = round(float(enumerator.depot_lon + rng.normal(0.0, sigma)), 6)
    interview.has_gps_clustering = True
