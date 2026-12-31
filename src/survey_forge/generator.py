"""Orchestrate clean generation, issue injection, labeling, and export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from survey_forge.baseline import (
    EnumeratorProfile,
    InterviewRecord,
    build_enumerators,
    generate_clean_interview,
)
from survey_forge.config import GenerationConfig
from survey_forge.export import write_metadata, write_tables
from survey_forge.issues import (
    apply_fabricated_timing,
    apply_gps_clustering,
    apply_navigation_anomaly,
    apply_speeding,
    apply_straightlining,
)
from survey_forge.labels import format_issue_types

PathLike = Union[str, Path]


@dataclass
class SurveyDataset:
    """In-memory result of one generation run."""

    interviews: pd.DataFrame
    questions: pd.DataFrame
    config: GenerationConfig
    metadata_path: Optional[str] = None
    artifacts: Optional[Dict[str, str]] = None


def _interview_to_row(interview: InterviewRecord) -> dict:
    flags = {
        "speeding": interview.has_speeding,
        "straightlining": interview.has_straightlining,
        "fabricated_timing": interview.has_fabricated_timing,
        "navigation_anomaly": interview.has_navigation_anomaly,
        "gps_clustering": interview.has_gps_clustering,
    }
    return {
        "interview_id": interview.interview_id,
        "enumerator_id": interview.enumerator_id,
        "cluster_id": interview.cluster_id,
        "total_duration_sec": interview.total_duration_sec,
        "start_timestamp": interview.start_timestamp.isoformat(sep=" "),
        "end_timestamp": interview.end_timestamp.isoformat(sep=" "),
        "gps_lat": interview.gps_lat,
        "gps_lon": interview.gps_lon,
        "device_type": interview.device_type,
        "n_questions_asked": len(interview.asked_questions()),
        "is_clean": interview.is_clean,
        "quality_issue_types": format_issue_types(flags),
        "has_speeding": interview.has_speeding,
        "has_straightlining": interview.has_straightlining,
        "has_fabricated_timing": interview.has_fabricated_timing,
        "has_navigation_anomaly": interview.has_navigation_anomaly,
        "has_gps_clustering": interview.has_gps_clustering,
    }


def _question_to_row(row) -> dict:
    return {
        "interview_id": row.interview_id,
        "question_id": row.question_id,
        "section": row.section,
        "qtype": row.qtype,
        "battery_id": row.battery_id if row.battery_id is not None else "",
        "asked": row.asked,
        "time_spent_sec": row.time_spent_sec,
        "response_pattern": row.response_pattern,
        "navigation_events": row.navigation_events,
        "n_backs": row.n_backs,
        "n_skips": row.n_skips,
        "n_changes": row.n_changes,
        "is_speeding": row.is_speeding,
        "is_straightlining": row.is_straightlining,
        "is_fabricated_timing": row.is_fabricated_timing,
        "is_navigation_anomaly": row.is_navigation_anomaly,
        "is_question_clean": row.is_question_clean,
    }


def _inject_issues(
    interview: InterviewRecord,
    enumerator: EnumeratorProfile,
    rng: np.random.Generator,
    config: GenerationConfig,
) -> None:
    """Assign issues independently, then apply them in a stable order.

    Straightlining and navigation run first because they change answers and
    times. Fabricated timing runs next. Speeding runs last among time edits
    so implausibly short item times remain visible when issues co-occur.
    GPS clustering is independent of timing and is applied last.
    """
    speeding = rng.random() < config.speeding_rate
    straightlining = rng.random() < config.straightlining_rate
    fabricated = rng.random() < config.fabricated_timing_rate
    navigation = rng.random() < config.navigation_anomaly_rate
    gps_clustering = rng.random() < config.gps_clustering_rate

    original_asked_time = sum(q.time_spent_sec for q in interview.asked_questions())
    overhead = max(18.0, interview.total_duration_sec - original_asked_time)

    difficulty = config.difficulty

    if straightlining:
        apply_straightlining(interview, rng)
    if navigation:
        apply_navigation_anomaly(interview, rng, difficulty=difficulty)

    fabricated_pattern = None
    if fabricated:
        fabricated_pattern = apply_fabricated_timing(interview, rng, difficulty=difficulty)

    if speeding:
        apply_speeding(interview, rng, difficulty=difficulty)

    # Keep clocks consistent after time-changing issues, unless fabricated
    # timing is meant to break that consistency.
    if (speeding or straightlining or navigation) and not fabricated:
        asked_time = sum(q.time_spent_sec for q in interview.asked_questions())
        interview.total_duration_sec = round(asked_time + overhead, 2)
        interview.end_timestamp = interview.start_timestamp + timedelta(
            seconds=interview.total_duration_sec
        )
    elif fabricated and speeding and fabricated_pattern is not None:
        # Speeding changed item times after fabrication; restore the same
        # interview-level inconsistency using the updated item totals.
        apply_fabricated_timing(
            interview, rng, pattern=fabricated_pattern, difficulty=config.difficulty
        )

    if gps_clustering:
        apply_gps_clustering(interview, enumerator, rng, difficulty=config.difficulty)


class SurveyForge:
    """Generate labeled synthetic survey paradata from a GenerationConfig."""

    def __init__(self, config: Optional[GenerationConfig] = None) -> None:
        self.config = config or GenerationConfig()

    def generate(self) -> SurveyDataset:
        rng = np.random.default_rng(self.config.seed)
        enumerators = build_enumerators(self.config, rng)

        enumerators_by_id = {e.enumerator_id: e for e in enumerators}
        interviews: List[InterviewRecord] = []
        for i in range(self.config.n_interviews):
            interview = generate_clean_interview(i, self.config, enumerators, rng)
            _inject_issues(interview, enumerators_by_id[interview.enumerator_id], rng, self.config)
            interviews.append(interview)

        interview_df = pd.DataFrame([_interview_to_row(iv) for iv in interviews])
        question_rows = [_question_to_row(q) for iv in interviews for q in iv.questions]
        question_df = pd.DataFrame(question_rows)
        return SurveyDataset(interviews=interview_df, questions=question_df, config=self.config)

    def generate_and_save(self, output_dir: PathLike) -> SurveyDataset:
        dataset = self.generate()
        artifacts = write_tables(dataset.interviews, dataset.questions, output_dir, self.config)
        metadata_path = write_metadata(
            output_dir,
            self.config,
            dataset.interviews,
            dataset.questions,
            artifacts,
        )
        artifacts["metadata"] = metadata_path
        dataset.artifacts = artifacts
        dataset.metadata_path = metadata_path
        return dataset


def generate_dataset(
    output_dir: Optional[PathLike] = None,
    config: Optional[GenerationConfig] = None,
    **overrides,
) -> SurveyDataset:
    """Convenience entry point.

    Examples
    --------
    >>> generate_dataset()  # in-memory, default 500 interviews
    >>> generate_dataset("output", n_interviews=200, speeding_rate=0.2)
    """
    cfg = config or GenerationConfig()
    if overrides:
        values = cfg.to_dict()
        extra = values.pop("extra", {})
        values.update(overrides)
        values["extra"] = extra
        cfg = GenerationConfig(**values)

    forge = SurveyForge(cfg)
    if output_dir is None:
        return forge.generate()
    return forge.generate_and_save(output_dir)
