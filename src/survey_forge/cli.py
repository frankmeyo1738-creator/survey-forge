"""Command-line entry point for generating a Survey Forge sample."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from survey_forge.config import GenerationConfig
from survey_forge.generator import SurveyForge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="survey-forge",
        description="Generate synthetic survey paradata with controllable quality-issue labels.",
    )
    parser.add_argument("--output", "-o", default="output", help="Output directory (default: output)")
    parser.add_argument("--n-interviews", type=int, default=500, help="Number of interviews (default: 500)")
    parser.add_argument("--n-enumerators", type=int, default=25, help="Number of enumerators (default: 25)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--difficulty", type=float, default=1.0, help="Issue severity in (0, 1]; 1.0 is the default")
    parser.add_argument("--speeding-rate", type=float, default=0.10)
    parser.add_argument("--straightlining-rate", type=float, default=0.08)
    parser.add_argument("--fabricated-timing-rate", type=float, default=0.07)
    parser.add_argument("--navigation-anomaly-rate", type=float, default=0.08)
    parser.add_argument("--gps-clustering-rate", type=float, default=0.06)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = GenerationConfig(
        n_interviews=args.n_interviews,
        n_enumerators=args.n_enumerators,
        seed=args.seed,
        difficulty=args.difficulty,
        speeding_rate=args.speeding_rate,
        straightlining_rate=args.straightlining_rate,
        fabricated_timing_rate=args.fabricated_timing_rate,
        navigation_anomaly_rate=args.navigation_anomaly_rate,
        gps_clustering_rate=args.gps_clustering_rate,
    )
    output_dir = Path(args.output)
    dataset = SurveyForge(config).generate_and_save(output_dir)
    interviews = dataset.interviews
    print(f"Wrote {len(interviews)} interviews to {output_dir}")
    print(f"Clean interviews: {int(interviews['is_clean'].sum())}")
    print(f"Difficulty: {config.difficulty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
