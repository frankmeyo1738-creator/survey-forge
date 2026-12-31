"""Smoke tests for generation, labels, and export."""

from pathlib import Path

import pandas as pd

from survey_forge import GenerationConfig, SurveyForge, generate_dataset
from survey_forge.questionnaire import QUESTIONS

ISSUE_FLAGS = [
    "has_speeding",
    "has_straightlining",
    "has_fabricated_timing",
    "has_navigation_anomaly",
    "has_gps_clustering",
]


def test_generate_shapes_and_labels():
    config = GenerationConfig(n_interviews=80, n_enumerators=8, seed=7)
    dataset = SurveyForge(config).generate()

    assert len(dataset.interviews) == 80
    assert len(dataset.questions) == 80 * len(QUESTIONS)
    assert dataset.interviews["interview_id"].is_unique
    assert set(dataset.questions["interview_id"]) == set(dataset.interviews["interview_id"])

    interviews = dataset.interviews
    expected_clean = ~interviews[ISSUE_FLAGS].any(axis=1)
    assert (interviews["is_clean"] == expected_clean).all()

    # Realized rates should land near the configured prevalence on this seed.
    assert 0.02 <= interviews["has_speeding"].mean() <= 0.25
    assert interviews["has_straightlining"].any()
    assert interviews["has_fabricated_timing"].any()
    assert interviews["has_navigation_anomaly"].any()
    assert interviews["has_gps_clustering"].any()


def test_question_labels_align_with_interview_flags():
    dataset = generate_dataset(n_interviews=60, seed=11)
    interviews = dataset.interviews.set_index("interview_id")
    questions = dataset.questions

    speeding_ids = set(questions.loc[questions["is_speeding"], "interview_id"])
    assert speeding_ids == set(interviews.index[interviews["has_speeding"]])

    straight_ids = set(questions.loc[questions["is_straightlining"], "interview_id"])
    assert straight_ids == set(interviews.index[interviews["has_straightlining"]])


def test_straightlined_batteries_are_constant():
    dataset = generate_dataset(n_interviews=120, seed=3, straightlining_rate=0.4, speeding_rate=0.0)
    flagged = dataset.questions[dataset.questions["is_straightlining"]]
    assert not flagged.empty
    grouped = flagged.groupby(["interview_id", "battery_id"])["response_pattern"].nunique()
    assert (grouped == 1).all()


def test_clean_batteries_are_usually_differentiated():
    dataset = generate_dataset(
        n_interviews=80,
        seed=5,
        speeding_rate=0.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=0.0,
    )
    battery = dataset.questions[
        (dataset.questions["battery_id"] == "sat_battery") & dataset.questions["asked"]
    ]
    nunique = battery.groupby("interview_id")["response_pattern"].nunique()
    assert (nunique > 1).mean() > 0.7


def test_speeding_keeps_answers_and_short_times():
    dataset = generate_dataset(
        n_interviews=40,
        seed=21,
        speeding_rate=1.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=0.0,
    )
    sped = dataset.questions[dataset.questions["is_speeding"]]
    assert not sped.empty
    assert (sped["time_spent_sec"] < 2.0).all()
    assert (sped["response_pattern"].astype(str).str.len() > 0).all()


def test_export_writes_parquet_csv_and_metadata(tmp_path: Path):
    config = GenerationConfig(n_interviews=20, seed=1, write_csv=True, write_parquet=True)
    dataset = SurveyForge(config).generate_and_save(tmp_path)

    assert (tmp_path / "interviews.parquet").exists()
    assert (tmp_path / "questions.parquet").exists()
    assert (tmp_path / "interviews.csv").exists()
    assert (tmp_path / "questions.csv").exists()
    assert (tmp_path / "metadata.json").exists()

    loaded = pd.read_parquet(tmp_path / "interviews.parquet")
    assert len(loaded) == 20
    assert "has_gps_clustering" in loaded.columns
    assert dataset.metadata_path is not None


def test_speeding_times_stay_short_when_combined_with_fabrication():
    dataset = generate_dataset(
        n_interviews=80,
        seed=21,
        speeding_rate=1.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=1.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=0.0,
    )
    sped = dataset.questions[dataset.questions["is_speeding"]]
    assert not sped.empty
    assert (sped["time_spent_sec"] < 2.0).all()
    assert (sped["response_pattern"].astype(str).str.len() > 0).all()


def test_gps_clustering_collapses_enumerator_coordinates():
    dataset = generate_dataset(
        n_interviews=120,
        seed=13,
        speeding_rate=0.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=1.0,
    )
    interviews = dataset.interviews
    assert interviews["has_gps_clustering"].all()
    assert (~interviews["is_clean"]).all()
    spread = interviews.groupby("enumerator_id")[["gps_lat", "gps_lon"]].std().fillna(0.0)
    assert spread.max().max() < 0.0003


def test_zero_issue_rates_produce_clean_data():
    dataset = generate_dataset(
        n_interviews=30,
        seed=99,
        speeding_rate=0.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=0.0,
    )
    assert dataset.interviews["is_clean"].all()
    assert dataset.questions["is_question_clean"].all()
    # Household GPS should still vary inside the sample.
    assert dataset.interviews["gps_lat"].std() > 0.001


def test_default_difficulty_keeps_current_speeding_severity():
    dataset = generate_dataset(
        n_interviews=40,
        seed=21,
        speeding_rate=1.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=0.0,
    )
    sped = dataset.questions[dataset.questions["is_speeding"]]
    assert (sped["time_spent_sec"] < 2.0).all()
    assert GenerationConfig().difficulty == 1.0


def test_lower_difficulty_makes_speeding_and_gps_subtler():
    hard = generate_dataset(
        n_interviews=80,
        seed=17,
        difficulty=1.0,
        speeding_rate=1.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=1.0,
    )
    easy = generate_dataset(
        n_interviews=80,
        seed=17,
        difficulty=0.35,
        speeding_rate=1.0,
        straightlining_rate=0.0,
        fabricated_timing_rate=0.0,
        navigation_anomaly_rate=0.0,
        gps_clustering_rate=1.0,
    )
    hard_speed = hard.questions.loc[hard.questions["is_speeding"], "time_spent_sec"].mean()
    easy_speed = easy.questions.loc[easy.questions["is_speeding"], "time_spent_sec"].mean()
    assert easy_speed > hard_speed

    hard_spread = hard.interviews.groupby("enumerator_id")[["gps_lat", "gps_lon"]].std().fillna(0.0).max().max()
    easy_spread = easy.interviews.groupby("enumerator_id")[["gps_lat", "gps_lon"]].std().fillna(0.0).max().max()
    assert easy_spread > hard_spread


def test_invalid_difficulty_raises():
    try:
        GenerationConfig(difficulty=0.0)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_cli_generates_sample(tmp_path: Path):
    from survey_forge.cli import main

    exit_code = main(["--output", str(tmp_path), "--n-interviews", "12", "--seed", "4"])
    assert exit_code == 0
    assert (tmp_path / "interviews.parquet").exists()
    assert (tmp_path / "metadata.json").exists()


def test_v01_config_kwargs_still_work():
    # Existing call sites that omit the new rate should keep working.
    config = GenerationConfig(
        n_interviews=25,
        seed=42,
        speeding_rate=0.10,
        straightlining_rate=0.08,
        fabricated_timing_rate=0.07,
        navigation_anomaly_rate=0.08,
    )
    dataset = SurveyForge(config).generate()
    assert len(dataset.interviews) == 25
    assert config.gps_clustering_rate == 0.06
