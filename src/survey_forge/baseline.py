"""Generate clean (issue-free) interview and question-level paradata."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from survey_forge.config import GenerationConfig
from survey_forge.questionnaire import DEVICE_TYPES, QUESTIONS, Question
from survey_forge.responses import RespondentProfile, draw_respondent, response_for, should_ask


@dataclass
class QuestionRecord:
    """Mutable question-level paradata row used during generation."""

    interview_id: str
    question_id: str
    section: str
    qtype: str
    battery_id: Optional[str]
    asked: bool
    time_spent_sec: float
    response_pattern: str
    n_backs: int
    n_skips: int
    n_changes: int
    is_speeding: bool = False
    is_straightlining: bool = False
    is_fabricated_timing: bool = False
    is_navigation_anomaly: bool = False

    @property
    def navigation_events(self) -> str:
        return f"backs={self.n_backs};skips={self.n_skips};changes={self.n_changes}"

    @property
    def is_question_clean(self) -> bool:
        return not (
            self.is_speeding
            or self.is_straightlining
            or self.is_fabricated_timing
            or self.is_navigation_anomaly
        )


@dataclass
class InterviewRecord:
    """Mutable interview-level record plus its question rows."""

    interview_id: str
    enumerator_id: str
    cluster_id: str
    start_timestamp: datetime
    end_timestamp: datetime
    total_duration_sec: float
    gps_lat: float
    gps_lon: float
    device_type: str
    questions: List[QuestionRecord] = field(default_factory=list)
    has_speeding: bool = False
    has_straightlining: bool = False
    has_fabricated_timing: bool = False
    has_navigation_anomaly: bool = False
    has_gps_clustering: bool = False

    @property
    def is_clean(self) -> bool:
        return not (
            self.has_speeding
            or self.has_straightlining
            or self.has_fabricated_timing
            or self.has_navigation_anomaly
            or self.has_gps_clustering
        )

    def asked_questions(self) -> List[QuestionRecord]:
        return [q for q in self.questions if q.asked]


@dataclass
class EnumeratorProfile:
    """Stable interviewer style used to make paradata look clustered."""

    enumerator_id: str
    speed_factor: float
    device_type: str
    change_proneness: float
    depot_lat: float
    depot_lon: float


def _clip_time(seconds: float, floor: float = 0.4) -> float:
    return float(max(floor, round(seconds, 2)))


def build_enumerators(config: GenerationConfig, rng: np.random.Generator) -> List[EnumeratorProfile]:
    """Create a small pool of enumerators with mild pace differences and devices."""
    enumerators = []
    for i in range(config.n_enumerators):
        # Depot points sit near the study area and are used only if GPS clustering fires.
        depot_lat = float(config.study_lat + rng.normal(0.0, 0.008))
        depot_lon = float(config.study_lon + rng.normal(0.0, 0.008))
        enumerators.append(
            EnumeratorProfile(
                enumerator_id=f"E{i + 1:03d}",
                # Mild, stable pace: most interviewers stay close to 1.0.
                speed_factor=float(np.clip(rng.normal(1.0, 0.08), 0.85, 1.20)),
                device_type=str(rng.choice(DEVICE_TYPES, p=[0.62, 0.28, 0.10])),
                change_proneness=float(np.clip(rng.normal(0.08, 0.03), 0.02, 0.18)),
                depot_lat=round(depot_lat, 6),
                depot_lon=round(depot_lon, 6),
            )
        )
    return enumerators


def _clean_time(
    question: Question,
    enumerator: EnumeratorProfile,
    interview_pace: float,
    rng: np.random.Generator,
) -> float:
    """Draw a right-skewed clean item time from a truncated lognormal.

    The lognormal median sits near the item's base time. Enumerator pace and a
    per-interview pace multiplier then shift the draw, and the result is clipped
    to a plausible range so clean interviews stay distinguishable from speeding.
    """
    cv = max(0.18, question.time_sd_sec / max(question.base_time_sec, 1.0))
    sigma = float(np.sqrt(np.log(1.0 + cv ** 2)))
    mu = float(np.log(max(question.base_time_sec, 0.5)))
    raw = float(rng.lognormal(mean=mu, sigma=sigma))
    raw *= enumerator.speed_factor * interview_pace
    # Occasional thoughtful pauses keep a realistic right tail.
    if rng.random() < 0.05:
        raw += float(rng.lognormal(mean=np.log(5.0), sigma=0.35))
    ceiling = max(question.base_time_sec * 4.5, question.min_plausible_sec + 8.0)
    raw = min(raw, ceiling)
    return _clip_time(raw, floor=question.min_plausible_sec)


def _clean_navigation(
    question: Question,
    enumerator: EnumeratorProfile,
    rng: np.random.Generator,
) -> tuple:
    """Most items are answered once, forward, with rare backs or edits."""
    n_backs = 1 if rng.random() < 0.04 else 0
    n_skips = 0
    n_changes = 1 if rng.random() < enumerator.change_proneness else 0
    if question.qtype == "open" and rng.random() < 0.10:
        n_changes = max(n_changes, 1)
    return n_backs, n_skips, n_changes


def _start_timestamp(config: GenerationConfig, rng: np.random.Generator) -> datetime:
    day_offset = int(rng.integers(0, config.fieldwork_days))
    # Fieldwork clustered in morning and afternoon blocks.
    if rng.random() < 0.55:
        hour = int(rng.integers(8, 12))
    else:
        hour = int(rng.integers(13, 17))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    start = datetime.fromisoformat(config.fieldwork_start)
    return start + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def _gps_for_cluster(config: GenerationConfig, cluster_index: int, rng: np.random.Generator) -> Tuple[float, float]:
    # Household GPS jitters a few hundred metres around the cluster centroid.
    lat0 = config.study_lat + (cluster_index - config.n_clusters / 2) * 0.018
    lon0 = config.study_lon + ((cluster_index % 3) - 1) * 0.016
    lat = float(lat0 + rng.normal(0, 0.0025))
    lon = float(lon0 + rng.normal(0, 0.0025))
    return round(lat, 6), round(lon, 6)


def generate_clean_interview(
    interview_index: int,
    config: GenerationConfig,
    enumerators: List[EnumeratorProfile],
    rng: np.random.Generator,
) -> InterviewRecord:
    """Build one issue-free interview with internally consistent paradata."""
    interview_id = f"I{interview_index + 1:05d}"
    enumerator = enumerators[int(rng.integers(0, len(enumerators)))]
    cluster_index = int(rng.integers(0, config.n_clusters))
    cluster_id = f"C{cluster_index + 1:02d}"
    respondent: RespondentProfile = draw_respondent(rng)
    start = _start_timestamp(config, rng)
    gps_lat, gps_lon = _gps_for_cluster(config, cluster_index, rng)
    # Day-of pace varies a little around the enumerator's usual speed.
    interview_pace = float(np.clip(rng.normal(1.0, 0.05), 0.88, 1.14))

    answers: Dict[str, str] = {}
    question_rows: List[QuestionRecord] = []
    asked_time = 0.0

    for question in QUESTIONS:
        asked = should_ask(question, answers)
        if not asked:
            # Keep a row for every item so joins stay rectangular, but mark skips.
            question_rows.append(
                QuestionRecord(
                    interview_id=interview_id,
                    question_id=question.question_id,
                    section=question.section,
                    qtype=question.qtype,
                    battery_id=question.battery_id,
                    asked=False,
                    time_spent_sec=0.0,
                    response_pattern="",
                    n_backs=0,
                    n_skips=1,
                    n_changes=0,
                )
            )
            continue

        response = response_for(question, respondent, rng)
        answers[question.question_id] = response
        time_spent = _clean_time(question, enumerator, interview_pace, rng)
        n_backs, n_skips, n_changes = _clean_navigation(question, enumerator, rng)
        # A back or an edit costs a little extra time.
        time_spent = _clip_time(time_spent + 3.5 * n_backs + 2.0 * n_changes)
        asked_time += time_spent
        question_rows.append(
            QuestionRecord(
                interview_id=interview_id,
                question_id=question.question_id,
                section=question.section,
                qtype=question.qtype,
                battery_id=question.battery_id,
                asked=True,
                time_spent_sec=time_spent,
                response_pattern=response,
                n_backs=n_backs,
                n_skips=n_skips,
                n_changes=n_changes,
            )
        )

    # Consent, introductions, and moving between sections add overhead.
    overhead = float(np.clip(rng.lognormal(mean=np.log(42.0), sigma=0.22), 20.0, 90.0))
    total_duration = round(asked_time + overhead, 2)
    end = start + timedelta(seconds=total_duration)

    return InterviewRecord(
        interview_id=interview_id,
        enumerator_id=enumerator.enumerator_id,
        cluster_id=cluster_id,
        start_timestamp=start,
        end_timestamp=end,
        total_duration_sec=total_duration,
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        device_type=enumerator.device_type,
        questions=question_rows,
    )
