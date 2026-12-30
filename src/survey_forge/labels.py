"""Label names and human-readable definitions used in outputs and metadata."""

from __future__ import annotations

from typing import Dict, List

ISSUE_SPEEDING = "speeding"
ISSUE_STRAIGHTLINING = "straightlining"
ISSUE_FABRICATED_TIMING = "fabricated_timing"
ISSUE_NAVIGATION_ANOMALY = "navigation_anomaly"
ISSUE_GPS_CLUSTERING = "gps_clustering"

ISSUE_TYPES: List[str] = [
    ISSUE_SPEEDING,
    ISSUE_STRAIGHTLINING,
    ISSUE_FABRICATED_TIMING,
    ISSUE_NAVIGATION_ANOMALY,
    ISSUE_GPS_CLUSTERING,
]

# Interview-level multi-hot columns, in a stable order.
INTERVIEW_LABEL_COLUMNS: List[str] = [
    "has_speeding",
    "has_straightlining",
    "has_fabricated_timing",
    "has_navigation_anomaly",
    "has_gps_clustering",
]

QUESTION_LABEL_COLUMNS: List[str] = [
    "is_speeding",
    "is_straightlining",
    "is_fabricated_timing",
    "is_navigation_anomaly",
]

LABEL_DEFINITIONS: Dict[str, str] = {
    "is_clean": (
        "True when the interview has none of the five injected quality issues."
    ),
    "quality_issue_types": (
        "Pipe-separated issue names present on the interview, e.g. "
        "'speeding|straightlining'. Empty string if the interview is clean."
    ),
    "has_speeding": (
        "Interview contains a block of implausibly short question times."
    ),
    "has_straightlining": (
        "Interview repeats the same Likert value across at least one battery."
    ),
    "has_fabricated_timing": (
        "Interview timing is internally inconsistent or unnaturally regular, "
        "as if durations were filled in after the fact."
    ),
    "has_navigation_anomaly": (
        "Interview has excessive backs, skips, or response changes relative "
        "to a normal forward path."
    ),
    "has_gps_clustering": (
        "Interview GPS was snapped to an enumerator-specific depot instead of "
        "a household location inside the sample cluster."
    ),
    "is_speeding": (
        "Question time is implausibly short because speeding was injected. "
        "The recorded answer is left unchanged."
    ),
    "is_straightlining": (
        "Question belongs to a battery that was straightlined on this interview."
    ),
    "is_fabricated_timing": (
        "Question belongs to an interview whose timing was fabricated or made inconsistent."
    ),
    "is_navigation_anomaly": (
        "Question has an anomalous navigation pattern (backs, skips, or changes)."
    ),
    "is_question_clean": (
        "True when the question row has none of the question-level issue flags. "
        "GPS clustering is an interview-level issue and does not set a question flag."
    ),
}


def format_issue_types(flags: Dict[str, bool]) -> str:
    """Join active issue names in the canonical ISSUE_TYPES order."""
    present = [name for name in ISSUE_TYPES if flags.get(name)]
    return "|".join(present)
