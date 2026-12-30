#!/usr/bin/env python3
"""Generate a 500-interview sample dataset for Survey Forge.

Run from the repository root after installing the package:

    python examples/generate_sample.py
"""

from pathlib import Path

from survey_forge import GenerationConfig, SurveyForge


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    config = GenerationConfig(
        n_interviews=500,
        n_enumerators=25,
        seed=42,
        speeding_rate=0.10,
        straightlining_rate=0.08,
        fabricated_timing_rate=0.07,
        navigation_anomaly_rate=0.08,
        gps_clustering_rate=0.06,
    )
    dataset = SurveyForge(config).generate_and_save(output_dir)

    interviews = dataset.interviews
    print(f"Wrote {len(interviews)} interviews to {output_dir}")
    print(f"Question rows: {len(dataset.questions)}")
    print(f"Clean interviews: {int(interviews['is_clean'].sum())}")
    print("Issue counts:")
    for col in [
        "has_speeding",
        "has_straightlining",
        "has_fabricated_timing",
        "has_navigation_anomaly",
        "has_gps_clustering",
    ]:
        print(f"  {col}: {int(interviews[col].sum())}")
    print(f"Metadata: {dataset.metadata_path}")


if __name__ == "__main__":
    main()
