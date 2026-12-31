"""Generation parameters for Survey Forge datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


def _check_rate(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


@dataclass
class GenerationConfig:
    """Controls sample size, fieldwork context, and quality-issue prevalence.

    Issue rates are independent interview-level probabilities. An interview
    can receive more than one issue type, which is realistic and useful for
    multi-label detection experiments.
    """

    n_interviews: int = 500
    n_enumerators: int = 25
    seed: int = 42

    # Independent P(interview receives this issue).
    speeding_rate: float = 0.10
    straightlining_rate: float = 0.08
    fabricated_timing_rate: float = 0.07
    navigation_anomaly_rate: float = 0.08
    gps_clustering_rate: float = 0.06

    # 1.0 keeps the current issue severity. Lower values make issues subtler.
    difficulty: float = 1.0

    # Fieldwork window and geography (synthetic "North District").
    fieldwork_start: str = "2026-03-02"
    fieldwork_days: int = 18
    study_lat: float = 1.2921
    study_lon: float = 36.8219
    n_clusters: int = 5

    # Output options.
    write_csv: bool = True
    write_parquet: bool = True

    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_interviews < 1:
            raise ValueError("n_interviews must be at least 1")
        if self.n_enumerators < 1:
            raise ValueError("n_enumerators must be at least 1")
        if self.fieldwork_days < 1:
            raise ValueError("fieldwork_days must be at least 1")
        if self.n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        _check_rate("speeding_rate", self.speeding_rate)
        _check_rate("straightlining_rate", self.straightlining_rate)
        _check_rate("fabricated_timing_rate", self.fabricated_timing_rate)
        _check_rate("navigation_anomaly_rate", self.navigation_anomaly_rate)
        _check_rate("gps_clustering_rate", self.gps_clustering_rate)
        if not 0.0 < self.difficulty <= 1.0:
            raise ValueError(f"difficulty must be in (0, 1], got {self.difficulty}")
        if not self.write_csv and not self.write_parquet:
            raise ValueError("At least one of write_csv or write_parquet must be True")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
