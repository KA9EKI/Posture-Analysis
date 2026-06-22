"""Feature calibration for ICU posture analysis.

Calibration records feature values from representative patient videos and
summarizes their distributions. The report is intended to guide per-camera and
per-ward threshold selection without hardcoding medical assumptions in code.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from config.loader import CalibrationConfig
from movement.types import MovementFeatures


FEATURE_COLUMNS = [
    "motion_intensity",
    "active_joint_score",
    "motion_energy",
    "movement_frequency",
    "body_stability",
    "rhythmicity",
    "immobility_duration_s",
    "seizure_like_score",
]


@dataclass(frozen=True)
class FeatureStats:
    """Distribution summary for one feature."""

    mean: float
    std: float
    min: float
    max: float
    median: float
    percentile_95: float


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration output containing statistics and estimated thresholds."""

    sample_count: int
    feature_stats: dict[str, FeatureStats]
    estimated_thresholds: dict[str, float]


class FeatureCalibrator:
    """Collect feature values and generate calibration reports."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self._records: list[dict[str, float]] = []

    def record(self, features: MovementFeatures) -> None:
        """Append one frame's feature values."""

        self._records.append(
            {name: float(getattr(features, name)) for name in FEATURE_COLUMNS}
        )

    def extend(self, features: Iterable[MovementFeatures]) -> None:
        """Append many feature records."""

        for item in features:
            self.record(item)

    def report(self) -> CalibrationReport:
        """Compute summary statistics and threshold suggestions."""

        stats: dict[str, FeatureStats] = {}
        thresholds: dict[str, float] = {}

        for name in FEATURE_COLUMNS:
            values = np.asarray([record[name] for record in self._records], dtype=np.float64)
            if values.size == 0:
                stats[name] = FeatureStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                thresholds[name] = 0.0
                continue

            p95 = float(np.percentile(values, 95))
            stats[name] = FeatureStats(
                mean=float(np.mean(values)),
                std=float(np.std(values)),
                min=float(np.min(values)),
                max=float(np.max(values)),
                median=float(np.median(values)),
                percentile_95=p95,
            )
            thresholds[name] = p95

        return CalibrationReport(
            sample_count=len(self._records),
            feature_stats=stats,
            estimated_thresholds=thresholds,
        )

    def save_csv(self, path: str | Path) -> None:
        """Save raw calibration records as CSV."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
            writer.writeheader()
            writer.writerows(self._records)

    def save_report(self, path: str | Path) -> CalibrationReport:
        """Compute and save a JSON calibration report."""

        report = self.report()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            "sample_count": report.sample_count,
            "feature_stats": {
                name: asdict(value) for name, value in report.feature_stats.items()
            },
            "estimated_thresholds": report.estimated_thresholds,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, sort_keys=True)
        return report
