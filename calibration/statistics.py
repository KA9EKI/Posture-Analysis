"""Compute descriptive statistics for raw calibration features."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd


IDENTIFIER_COLUMNS = {"video", "frame"}


@dataclass(frozen=True)
class StatisticsPaths:
    """Input and output paths for calibration statistics."""

    raw_features: Path = Path("raw_features.csv")
    output: Path = Path("feature_statistics.csv")


def numerical_feature_columns(data: pd.DataFrame) -> list[str]:
    """Return numeric calibration feature columns, excluding identifiers."""

    return [
        column
        for column in data.select_dtypes(include=[np.number]).columns
        if column not in IDENTIFIER_COLUMNS
    ]


def compute_feature_statistics(raw_features: str | Path) -> pd.DataFrame:
    """Compute summary statistics for every numerical raw feature."""

    data = pd.read_csv(raw_features)
    rows: list[dict[str, float | str]] = []

    for column in numerical_feature_columns(data):
        values = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy()
        if values.size == 0:
            rows.append(
                {
                    "feature": column,
                    "minimum": 0.0,
                    "maximum": 0.0,
                    "mean": 0.0,
                    "median": 0.0,
                    "standard_deviation": 0.0,
                    "percentile_90": 0.0,
                    "percentile_95": 0.0,
                    "percentile_99": 0.0,
                }
            )
            continue

        rows.append(
            {
                "feature": column,
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "standard_deviation": float(np.std(values, ddof=0)),
                "percentile_90": float(np.percentile(values, 90)),
                "percentile_95": float(np.percentile(values, 95)),
                "percentile_99": float(np.percentile(values, 99)),
            }
        )

    return pd.DataFrame(rows)


def save_feature_statistics(
    raw_features: str | Path = "raw_features.csv",
    output: str | Path = "feature_statistics.csv",
) -> Path:
    """Save ``feature_statistics.csv`` and return its path."""

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = compute_feature_statistics(raw_features)
    stats.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Compute statistics for raw posture calibration features."
    )
    parser.add_argument("--raw-features", default="raw_features.csv")
    parser.add_argument("--output", default="feature_statistics.csv")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    output = save_feature_statistics(args.raw_features, args.output)
    print(f"Feature statistics saved to {output}")


if __name__ == "__main__":
    main()
