"""CSV logger for raw calibration feature measurements."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO


RAW_FEATURE_COLUMNS = [
    "video",
    "frame",
    "timestamp",
    "avg_velocity",
    "max_velocity",
    "median_velocity",
    "active_joint_count",
    "motion_energy",
    "pose_variance",
    "movement_transition",
    "confidence",
    "valid_keypoints",
]


@dataclass(frozen=True)
class RawFeatureRecord:
    """One frame of raw, unnormalized calibration measurements."""

    video: str
    frame: int
    timestamp: float
    avg_velocity: float
    max_velocity: float
    median_velocity: float
    active_joint_count: int
    motion_energy: float
    pose_variance: float
    movement_transition: int
    confidence: float
    valid_keypoints: int


@dataclass
class RawFeatureLogger:
    """Write raw calibration records to ``raw_features.csv``."""

    output_path: str | Path = "raw_features.csv"

    def __post_init__(self) -> None:
        self.path = Path(self.output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = None
        self._writer: csv.DictWriter | None = None

    def __enter__(self) -> "RawFeatureLogger":
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=RAW_FEATURE_COLUMNS)
        self._writer.writeheader()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def write(self, record: RawFeatureRecord) -> None:
        """Append one raw feature record."""

        if self._writer is None:
            raise RuntimeError("RawFeatureLogger must be opened before writing.")
        self._writer.writerow(asdict(record))

    def close(self) -> None:
        """Close the underlying CSV file."""

        if self._file is not None:
            self._file.close()
        self._file = None
        self._writer = None
