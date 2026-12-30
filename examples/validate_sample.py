#!/usr/bin/env python3
"""Validate a Survey Forge sample: rates, timing, and label consistency.

Run from the repository root after generating a sample:

    python examples/generate_sample.py
    python examples/validate_sample.py

If the sample is missing, this script generates the default 500-interview
dataset first. Matplotlib is not required; timing is summarized with tables
and a small text histogram.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from survey_forge import GenerationConfig, SurveyForge

SAMPLE_DIR = Path(__file__).resolve().parent / "output"
ISSUE_RATE_FIELDS = [
    ("speeding_rate", "has_speeding"),
    ("straightlining_rate", "has_straightlining"),
    ("fabricated_timing_rate", "has_fabricated_timing"),
    ("navigation_anomaly_rate", "has_navigation_anomaly"),
    ("gps_clustering_rate", "has_gps_clustering"),
]


def _load_or_generate(sample_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    interviews_path = sample_dir / "interviews.parquet"
    questions_path = sample_dir / "questions.parquet"
    metadata_path = sample_dir / "metadata.json"
    if not (interviews_path.exists() and questions_path.exists() and metadata_path.exists()):
        print(f"Sample not found in {sample_dir}; generating the default dataset.")
        SurveyForge(GenerationConfig()).generate_and_save(sample_dir)

    interviews = pd.read_parquet(interviews_path)
    questions = pd.read_parquet(questions_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return interviews, questions, metadata


def _ascii_hist(values: pd.Series, bins: int = 8, width: int = 28) -> str:
    counts = pd.cut(values, bins=bins).value_counts().sort_index()
    peak = max(int(counts.max()), 1)
    lines = []
    for interval, count in counts.items():
        bar = "#" * int(round(width * int(count) / peak))
        lines.append(f"  {str(interval):<22} {int(count):5d} {bar}")
    return "\n".join(lines)


def _check(name: str, ok: bool, failures: list[str]) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}")
    if not ok:
        failures.append(name)


def main() -> int:
    interviews, questions, metadata = _load_or_generate(SAMPLE_DIR)
    params = metadata["generation_parameters"]
    failures: list[str] = []

    print("Survey Forge sample validation")
    print(f"Interviews: {len(interviews)}  Question rows: {len(questions)}")
    print()

    print("Configured vs realized issue rates")
    print(f"  {'issue':<28} {'configured':>10} {'realized':>10} {'count':>8}")
    for rate_name, flag in ISSUE_RATE_FIELDS:
        configured = float(params.get(rate_name, 0.0))
        realized = float(interviews[flag].mean()) if len(interviews) else 0.0
        count = int(interviews[flag].sum())
        print(f"  {flag:<28} {configured:10.3f} {realized:10.3f} {count:8d}")
    print(f"  {'is_clean':<28} {'':>10} {interviews['is_clean'].mean():10.3f} {int(interviews['is_clean'].sum()):8d}")
    print()

    asked = questions[questions["asked"]].copy()
    speeding_ids = set(interviews.loc[interviews["has_speeding"], "interview_id"])
    clean_ids = set(interviews.loc[interviews["is_clean"], "interview_id"])
    speeding_times = asked.loc[asked["is_speeding"], "time_spent_sec"]
    clean_times = asked.loc[asked["interview_id"].isin(clean_ids), "time_spent_sec"]

    print("Timing distributions (asked items, seconds)")
    summary = pd.DataFrame(
        {
            "clean_interviews": clean_times.describe(),
            "speeding_items": speeding_times.describe(),
        }
    )
    print(summary.round(2).to_string())
    print()
    print("Clean interview item times")
    print(_ascii_hist(clean_times))
    print("Speeding item times")
    print(_ascii_hist(speeding_times) if not speeding_times.empty else "  (no speeding items)")
    print()

    print("Label consistency")
    issue_flags = [flag for _, flag in ISSUE_RATE_FIELDS]
    expected_clean = ~interviews[issue_flags].any(axis=1)
    _check("is_clean matches absence of all issue flags", bool((interviews["is_clean"] == expected_clean).all()), failures)

    expected_types = interviews.apply(
        lambda row: "|".join(
            name
            for name, flag in [
                ("speeding", "has_speeding"),
                ("straightlining", "has_straightlining"),
                ("fabricated_timing", "has_fabricated_timing"),
                ("navigation_anomaly", "has_navigation_anomaly"),
                ("gps_clustering", "has_gps_clustering"),
            ]
            if row[flag]
        ),
        axis=1,
    )
    _check("quality_issue_types matches multi-hot flags", bool((interviews["quality_issue_types"] == expected_types).all()), failures)

    q_speeding_ids = set(questions.loc[questions["is_speeding"], "interview_id"])
    _check("question speeding labels match interview has_speeding", q_speeding_ids == speeding_ids, failures)

    q_straight_ids = set(questions.loc[questions["is_straightlining"], "interview_id"])
    iv_straight_ids = set(interviews.loc[interviews["has_straightlining"], "interview_id"])
    _check("question straightlining labels match interview has_straightlining", q_straight_ids == iv_straight_ids, failures)

    speeding_answers = asked.loc[asked["is_speeding"], "response_pattern"]
    _check("speeding items still have answers", bool((speeding_answers.astype(str).str.len() > 0).all()) if len(speeding_answers) else True, failures)
    _check("speeding item times are short", bool((speeding_times < 2.0).all()) if len(speeding_times) else True, failures)

    straight = questions[questions["is_straightlining"]]
    if straight.empty:
        _check("straightlined batteries are constant", True, failures)
    else:
        nunique = straight.groupby(["interview_id", "battery_id"])["response_pattern"].nunique()
        _check("straightlined batteries are constant", bool((nunique == 1).all()), failures)

    clustered = interviews[interviews["has_gps_clustering"]]
    if clustered.empty:
        _check("GPS-clustered interviews share enumerator coordinates", True, failures)
    else:
        spread = clustered.groupby("enumerator_id")[["gps_lat", "gps_lon"]].std().fillna(0.0)
        # Depot jitter is tiny; household GPS varies by ~0.0025 degrees.
        _check(
            "GPS-clustered interviews share enumerator coordinates",
            bool((spread.max().max() < 0.0003)),
            failures,
        )

    print()
    if failures:
        print("Validation failed:")
        for name in failures:
            print(f"  - {name}")
        return 1

    print("Validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
