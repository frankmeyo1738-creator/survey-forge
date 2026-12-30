"""Default household questionnaire used by the generator.

The instrument is small on purpose: enough structure for realistic paradata
(batteries, skip logic, mixed item types) without turning Survey Forge into
a full survey-authoring tool.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Question:
    """One questionnaire item and the timing / response rules it uses."""

    question_id: str
    section: str
    qtype: str  # consent, single, likert, numeric, multi, open
    text: str
    options: Tuple[str, ...] = ()
    battery_id: Optional[str] = None
    # Skip this item unless the named earlier question equals skip_equals.
    skip_if_question: Optional[str] = None
    skip_equals: Optional[str] = None
    # Typical clean response time (seconds) before enumerator / respondent noise.
    base_time_sec: float = 8.0
    time_sd_sec: float = 3.0
    # Plausible floor used later to flag speeding.
    min_plausible_sec: float = 3.0
    # Additive shift applied to the latent Likert mean for this item.
    likert_offset: float = 0.0


# Two Likert batteries are the natural place for straightlining.
SATISFACTION_BATTERY = "sat_battery"
TRUST_BATTERY = "trust_battery"

QUESTIONS: Tuple[Question, ...] = (
    Question(
        "Q01", "intro", "consent", "Do you agree to participate?",
        options=("yes", "no"), base_time_sec=6.0, time_sd_sec=2.0, min_plausible_sec=2.5,
    ),
    Question(
        "Q02", "demo", "numeric", "How old are you?",
        base_time_sec=7.0, time_sd_sec=2.5, min_plausible_sec=3.0,
    ),
    Question(
        "Q03", "demo", "single", "What is your gender?",
        options=("female", "male", "other"), base_time_sec=5.0, time_sd_sec=1.8, min_plausible_sec=2.0,
    ),
    Question(
        "Q04", "demo", "single", "What is the highest level of education you completed?",
        options=("none", "primary", "secondary", "tertiary"),
        base_time_sec=8.0, time_sd_sec=2.5, min_plausible_sec=3.0,
    ),
    Question(
        "Q05", "demo", "single", "Are you currently employed?",
        options=("yes", "no"), base_time_sec=5.5, time_sd_sec=1.8, min_plausible_sec=2.0,
    ),
    Question(
        "Q06", "demo", "single", "What is your occupation?",
        options=("agriculture", "trade", "services", "public", "other"),
        skip_if_question="Q05", skip_equals="yes",
        base_time_sec=9.0, time_sd_sec=3.0, min_plausible_sec=3.5,
    ),
    Question(
        "Q07", "sat", "likert", "I am satisfied with local health services.",
        options=("1", "2", "3", "4", "5"), battery_id=SATISFACTION_BATTERY,
        base_time_sec=7.5, time_sd_sec=2.4, min_plausible_sec=2.8, likert_offset=0.05,
    ),
    Question(
        "Q08", "sat", "likert", "I am satisfied with local schools.",
        options=("1", "2", "3", "4", "5"), battery_id=SATISFACTION_BATTERY,
        base_time_sec=7.0, time_sd_sec=2.2, min_plausible_sec=2.8, likert_offset=0.10,
    ),
    Question(
        "Q09", "sat", "likert", "I am satisfied with road quality.",
        options=("1", "2", "3", "4", "5"), battery_id=SATISFACTION_BATTERY,
        base_time_sec=6.8, time_sd_sec=2.2, min_plausible_sec=2.8, likert_offset=-0.45,
    ),
    Question(
        "Q10", "sat", "likert", "I am satisfied with water supply.",
        options=("1", "2", "3", "4", "5"), battery_id=SATISFACTION_BATTERY,
        base_time_sec=6.8, time_sd_sec=2.2, min_plausible_sec=2.8, likert_offset=-0.30,
    ),
    Question(
        "Q11", "sat", "likert", "I am satisfied with electricity supply.",
        options=("1", "2", "3", "4", "5"), battery_id=SATISFACTION_BATTERY,
        base_time_sec=6.8, time_sd_sec=2.2, min_plausible_sec=2.8, likert_offset=-0.20,
    ),
    Question(
        "Q12", "trust", "likert", "I trust local government officials.",
        options=("1", "2", "3", "4", "5"), battery_id=TRUST_BATTERY,
        base_time_sec=8.0, time_sd_sec=2.6, min_plausible_sec=3.0, likert_offset=-0.15,
    ),
    Question(
        "Q13", "trust", "likert", "I trust the police.",
        options=("1", "2", "3", "4", "5"), battery_id=TRUST_BATTERY,
        base_time_sec=7.5, time_sd_sec=2.4, min_plausible_sec=3.0, likert_offset=-0.35,
    ),
    Question(
        "Q14", "trust", "likert", "I trust community leaders.",
        options=("1", "2", "3", "4", "5"), battery_id=TRUST_BATTERY,
        base_time_sec=7.2, time_sd_sec=2.3, min_plausible_sec=3.0, likert_offset=0.30,
    ),
    Question(
        "Q15", "trust", "likert", "I trust local news sources.",
        options=("1", "2", "3", "4", "5"), battery_id=TRUST_BATTERY,
        base_time_sec=7.2, time_sd_sec=2.3, min_plausible_sec=3.0, likert_offset=0.00,
    ),
    Question(
        "Q16", "econ", "single", "Which category best describes household income?",
        options=("low", "lower_middle", "middle", "upper_middle", "high"),
        base_time_sec=11.0, time_sd_sec=3.5, min_plausible_sec=4.0,
    ),
    Question(
        "Q17", "econ", "multi", "Which of these assets does the household own?",
        options=("radio", "tv", "phone", "bicycle", "motorbike"),
        base_time_sec=12.0, time_sd_sec=4.0, min_plausible_sec=4.5,
    ),
    Question(
        "Q18", "close", "open", "Is there anything else you would like to add?",
        base_time_sec=14.0, time_sd_sec=6.0, min_plausible_sec=4.0,
    ),
)

QUESTION_BY_ID: Dict[str, Question] = {q.question_id: q for q in QUESTIONS}

BATTERIES: Dict[str, Tuple[str, ...]] = {
    SATISFACTION_BATTERY: tuple(q.question_id for q in QUESTIONS if q.battery_id == SATISFACTION_BATTERY),
    TRUST_BATTERY: tuple(q.question_id for q in QUESTIONS if q.battery_id == TRUST_BATTERY),
}

DEVICE_TYPES: Tuple[str, ...] = ("android_phone", "android_tablet", "ios_phone")

OPEN_RESPONSES: Tuple[str, ...] = (
    "none",
    "roads need repair",
    "water is irregular",
    "school fees are high",
    "clinic wait times are long",
    "thank you",
)


def questionnaire_as_records() -> List[dict]:
    """Serialize the instrument for metadata.json."""
    records = []
    for q in QUESTIONS:
        records.append(
            {
                "question_id": q.question_id,
                "section": q.section,
                "qtype": q.qtype,
                "text": q.text,
                "options": list(q.options),
                "battery_id": q.battery_id,
                "skip_if_question": q.skip_if_question,
                "skip_equals": q.skip_equals,
            }
        )
    return records


def battery_ids() -> Sequence[str]:
    return tuple(BATTERIES.keys())
