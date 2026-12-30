"""Write interview tables, question tables, and generation metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd

from survey_forge.config import GenerationConfig
from survey_forge.labels import LABEL_DEFINITIONS
from survey_forge.questionnaire import questionnaire_as_records

PathLike = Union[str, Path]


def _prepare_output_dir(output_dir: PathLike) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_tables(
    interviews: pd.DataFrame,
    questions: pd.DataFrame,
    output_dir: PathLike,
    config: GenerationConfig,
) -> Dict[str, str]:
    """Write Parquet and/or CSV files. Returns a map of artifact name to path."""
    out = _prepare_output_dir(output_dir)
    written: Dict[str, str] = {}

    if config.write_parquet:
        interviews_path = out / "interviews.parquet"
        questions_path = out / "questions.parquet"
        interviews.to_parquet(interviews_path, index=False)
        questions.to_parquet(questions_path, index=False)
        written["interviews_parquet"] = str(interviews_path)
        written["questions_parquet"] = str(questions_path)

    if config.write_csv:
        interviews_path = out / "interviews.csv"
        questions_path = out / "questions.csv"
        interviews.to_csv(interviews_path, index=False)
        questions.to_csv(questions_path, index=False)
        written["interviews_csv"] = str(interviews_path)
        written["questions_csv"] = str(questions_path)

    return written


def write_metadata(
    output_dir: PathLike,
    config: GenerationConfig,
    interviews: pd.DataFrame,
    questions: pd.DataFrame,
    artifacts: Dict[str, str],
) -> str:
    """Write metadata.json describing parameters, labels, and realized rates."""
    out = _prepare_output_dir(output_dir)
    n = len(interviews)
    realized = {
        "n_interviews": int(n),
        "n_question_rows": int(len(questions)),
        "n_clean_interviews": int(interviews["is_clean"].sum()),
        "speeding_rate": float(interviews["has_speeding"].mean()) if n else 0.0,
        "straightlining_rate": float(interviews["has_straightlining"].mean()) if n else 0.0,
        "fabricated_timing_rate": float(interviews["has_fabricated_timing"].mean()) if n else 0.0,
        "navigation_anomaly_rate": float(interviews["has_navigation_anomaly"].mean()) if n else 0.0,
        "gps_clustering_rate": float(interviews["has_gps_clustering"].mean()) if n else 0.0,
    }
    payload: Dict[str, Any] = {
        "package": "survey-forge",
        "version": "0.2.0",
        "generation_parameters": config.to_dict(),
        "realized_rates": realized,
        "label_definitions": LABEL_DEFINITIONS,
        "questionnaire": questionnaire_as_records(),
        "artifacts": artifacts,
        "notes": [
            "Issue rates are independent interview-level Bernoulli draws, so some interviews carry multiple issues.",
            "Question rows include items skipped by design (asked=False); those rows are not issue-injected.",
            "quality_issue_types is a pipe-separated string so CSV and Parquet share the same schema.",
            "GPS clustering is an interview-level issue: flagged interviews share near-identical enumerator depot coordinates.",
        ],
    }
    path = out / "metadata.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(path)
