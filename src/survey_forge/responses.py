"""Realistic clean-interview response generation.

Answers are drawn from a small respondent model: demographics are correlated,
Likert items jitter around a latent attitude plus an item offset, and assets
and open comments depend on income and satisfaction. The goal is plausible
marginal distributions, not a full microsimulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from survey_forge.questionnaire import OPEN_RESPONSES, Question


@dataclass
class RespondentProfile:
    """Latent respondent traits that drive correlated answers."""

    age: int
    gender: str
    education: str
    employed: str
    occupation: str
    satisfaction: float
    trust: float
    income: str
    assets: List[str]


def _choice(rng: np.random.Generator, options: Tuple[str, ...], probs: Tuple[float, ...]) -> str:
    return str(rng.choice(options, p=probs))


def draw_respondent(rng: np.random.Generator) -> RespondentProfile:
    """Sample one adult respondent with correlated demographics."""
    # Adult household-survey age mix: many working-age adults, fewer elderly.
    age_band = _choice(rng, ("18-24", "25-34", "35-44", "45-59", "60+"), (0.16, 0.27, 0.24, 0.21, 0.12))
    age_ranges = {
        "18-24": (18, 24),
        "25-34": (25, 34),
        "35-44": (35, 44),
        "45-59": (45, 59),
        "60+": (60, 82),
    }
    lo, hi = age_ranges[age_band]
    age = int(rng.integers(lo, hi + 1))

    gender = _choice(rng, ("female", "male", "other"), (0.51, 0.47, 0.02))

    if age >= 60:
        education = _choice(rng, ("none", "primary", "secondary", "tertiary"), (0.24, 0.40, 0.26, 0.10))
    elif age <= 24:
        education = _choice(rng, ("none", "primary", "secondary", "tertiary"), (0.05, 0.20, 0.50, 0.25))
    else:
        education = _choice(rng, ("none", "primary", "secondary", "tertiary"), (0.10, 0.32, 0.40, 0.18))

    p_employed = 0.74
    if education == "none":
        p_employed = 0.58
    elif education == "tertiary":
        p_employed = 0.82
    if age >= 65:
        p_employed = 0.26
    elif age <= 22:
        p_employed = 0.48
    employed = "yes" if rng.random() < p_employed else "no"

    if education == "tertiary":
        occupation = _choice(rng, ("agriculture", "trade", "services", "public", "other"), (0.08, 0.16, 0.34, 0.32, 0.10))
    elif education in ("none", "primary"):
        occupation = _choice(rng, ("agriculture", "trade", "services", "public", "other"), (0.46, 0.26, 0.14, 0.04, 0.10))
    else:
        occupation = _choice(rng, ("agriculture", "trade", "services", "public", "other"), (0.24, 0.28, 0.24, 0.12, 0.12))

    # Latent attitudes. Item-level offsets are applied later.
    satisfaction = float(np.clip(rng.normal(3.15, 0.75), 1.3, 4.7))
    trust = float(np.clip(rng.normal(2.95, 0.80), 1.3, 4.7))

    income_probs = {
        "none": (0.42, 0.34, 0.18, 0.05, 0.01),
        "primary": (0.30, 0.36, 0.24, 0.08, 0.02),
        "secondary": (0.16, 0.30, 0.34, 0.16, 0.04),
        "tertiary": (0.06, 0.16, 0.34, 0.30, 0.14),
    }[education]
    if employed == "no":
        # Shift mass toward the lower income categories.
        income_probs = (
            min(0.70, income_probs[0] + 0.12),
            income_probs[1],
            max(0.05, income_probs[2] - 0.06),
            max(0.02, income_probs[3] - 0.04),
            max(0.01, income_probs[4] - 0.02),
        )
        total = sum(income_probs)
        income_probs = tuple(p / total for p in income_probs)
    income = _choice(rng, ("low", "lower_middle", "middle", "upper_middle", "high"), income_probs)

    asset_boost = {
        "low": -0.12,
        "lower_middle": -0.04,
        "middle": 0.04,
        "upper_middle": 0.12,
        "high": 0.20,
    }[income]
    base_assets = {"radio": 0.52, "tv": 0.46, "phone": 0.84, "bicycle": 0.32, "motorbike": 0.16}
    assets = [
        name
        for name, p in base_assets.items()
        if rng.random() < float(np.clip(p + asset_boost, 0.05, 0.97))
    ]
    if not assets:
        assets = ["phone"]

    return RespondentProfile(
        age=age,
        gender=gender,
        education=education,
        employed=employed,
        occupation=occupation,
        satisfaction=satisfaction,
        trust=trust,
        income=income,
        assets=assets,
    )


def likert_from_latent(latent: float, offset: float, rng: np.random.Generator) -> str:
    """Map a latent attitude to a 1-5 response with modest item noise."""
    value = int(np.clip(np.round(latent + offset + rng.normal(0.0, 0.48)), 1, 5))
    return str(value)


def _open_response(respondent: RespondentProfile, rng: np.random.Generator) -> str:
    # Dissatisfied respondents are more likely to leave a complaint.
    if respondent.satisfaction < 2.6:
        probs = (0.18, 0.22, 0.20, 0.16, 0.16, 0.08)
    elif respondent.satisfaction > 3.8:
        probs = (0.55, 0.08, 0.07, 0.06, 0.06, 0.18)
    else:
        probs = (0.42, 0.14, 0.12, 0.10, 0.10, 0.12)
    return str(rng.choice(OPEN_RESPONSES, p=probs))


def response_for(question: Question, respondent: RespondentProfile, rng: np.random.Generator) -> str:
    """Return the clean recorded answer for one administered item."""
    qid = question.question_id
    if qid == "Q01":
        # Completed interviews in this generator all consented.
        return "yes"
    if qid == "Q02":
        return str(respondent.age)
    if qid == "Q03":
        return respondent.gender
    if qid == "Q04":
        return respondent.education
    if qid == "Q05":
        return respondent.employed
    if qid == "Q06":
        return respondent.occupation
    if question.battery_id == "sat_battery":
        return likert_from_latent(respondent.satisfaction, question.likert_offset, rng)
    if question.battery_id == "trust_battery":
        return likert_from_latent(respondent.trust, question.likert_offset, rng)
    if qid == "Q16":
        return respondent.income
    if qid == "Q17":
        return "|".join(respondent.assets)
    if qid == "Q18":
        return _open_response(respondent, rng)
    return ""


def should_ask(question: Question, answers: Dict[str, str]) -> bool:
    if question.skip_if_question is None:
        return True
    return answers.get(question.skip_if_question) == question.skip_equals
