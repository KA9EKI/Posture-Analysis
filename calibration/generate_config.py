"""Generate suggested normalization parameters from raw calibration data."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class SuggestedCalibrationConfig:
    """Suggested raw-scale parameters for runtime normalization."""

    motion_intensity_scale: float
    motion_energy_scale: float
    active_velocity_px_s: float
    stability_variance_scale: float
    frequency_scale_hz: float


@dataclass(frozen=True)
class SuggestionExplanation:
    """A suggested value and the statistic used to derive it."""

    value: float
    statistic: str
    reason: str


def _finite_values(data: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _percentile(data: pd.DataFrame, column: str, percentile: float) -> float:
    values = _finite_values(data, column)
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, percentile))


def _round_scale(value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        return 0.0
    if value < 10:
        return float(round(value, 2))
    if value < 100:
        return float(round(value, 1))
    return float(round(value))


def _active_velocity_threshold(avg_velocity: np.ndarray) -> tuple[float, str]:
    if avg_velocity.size == 0:
        return 0.0, "No valid average velocity samples were available."

    low_band = avg_velocity[avg_velocity <= np.percentile(avg_velocity, 25)]
    high_band = avg_velocity[avg_velocity >= np.percentile(avg_velocity, 75)]
    still_p95 = float(np.percentile(low_band, 95)) if low_band.size else 0.0
    normal_p5 = float(np.percentile(high_band, 5)) if high_band.size else still_p95
    midpoint = (still_p95 + normal_p5) / 2.0
    reason = (
        "Midpoint between the 95th percentile of low-motion frames "
        f"({still_p95:.3f} px/s) and the 5th percentile of high-motion frames "
        f"({normal_p5:.3f} px/s)."
    )
    return float(midpoint), reason


def _frequency_scale_hz(data: pd.DataFrame) -> tuple[float, str]:
    if data.empty or "movement_transition" not in data.columns:
        return 0.0, "No movement transition samples were available."

    rates: list[float] = []
    grouped = data.sort_values(["video", "timestamp"]).groupby("video", sort=False)
    for _, group in grouped:
        timestamps = _finite_values(group, "timestamp")
        transitions = _finite_values(group, "movement_transition")
        if timestamps.size < 2 or transitions.size == 0:
            continue
        duration = max(float(np.max(timestamps) - np.min(timestamps)), 1e-6)
        # Two transitions represent one full movement cycle, matching production logic.
        rates.append(float(np.sum(transitions > 0.0)) / (2.0 * duration))

    if not rates:
        return 0.0, "No video contained enough timestamps to estimate transition frequency."
    value = float(np.percentile(np.asarray(rates, dtype=float), 95))
    return value, "95th percentile of per-video movement transition frequency."


def suggest_parameters(
    raw_features: str | Path = "raw_features.csv",
) -> tuple[SuggestedCalibrationConfig, dict[str, SuggestionExplanation]]:
    """Suggest normalization parameters from raw calibration measurements."""

    data = pd.read_csv(raw_features)
    avg_velocity = _finite_values(data, "avg_velocity")
    active_velocity, active_reason = _active_velocity_threshold(avg_velocity)
    frequency_scale, frequency_reason = _frequency_scale_hz(data)

    suggestions = SuggestedCalibrationConfig(
        motion_intensity_scale=_round_scale(_percentile(data, "avg_velocity", 95)),
        motion_energy_scale=_round_scale(_percentile(data, "motion_energy", 95)),
        active_velocity_px_s=_round_scale(active_velocity),
        stability_variance_scale=_round_scale(_percentile(data, "pose_variance", 95)),
        frequency_scale_hz=_round_scale(frequency_scale),
    )

    explanations = {
        "motion_intensity_scale": SuggestionExplanation(
            value=suggestions.motion_intensity_scale,
            statistic="95th percentile of average joint velocity",
            reason="95% of observed frame-level average velocities fall below this value.",
        ),
        "motion_energy_scale": SuggestionExplanation(
            value=suggestions.motion_energy_scale,
            statistic="95th percentile of raw motion energy",
            reason="95% of observed mean squared velocity energy falls below this value.",
        ),
        "active_velocity_px_s": SuggestionExplanation(
            value=suggestions.active_velocity_px_s,
            statistic="Midpoint between low-motion and high-motion velocity bands",
            reason=active_reason,
        ),
        "stability_variance_scale": SuggestionExplanation(
            value=suggestions.stability_variance_scale,
            statistic="95th percentile of raw torso-centroid pose variance",
            reason="95% of observed torso-centroid variance falls below this value.",
        ),
        "frequency_scale_hz": SuggestionExplanation(
            value=suggestions.frequency_scale_hz,
            statistic="95th percentile of transition frequency",
            reason=frequency_reason,
        ),
    }
    return suggestions, explanations


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = yaml.safe_load(f) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return value


def generate_config(
    raw_features: str | Path = "raw_features.csv",
    base_config: str | Path = "config/config.yaml",
    output: str | Path = "config_calibrated.yaml",
) -> tuple[Path, SuggestedCalibrationConfig, dict[str, SuggestionExplanation]]:
    """Write a calibrated config copy without overwriting the original config."""

    base_path = Path(base_config)
    output_path = Path(output)
    config = _load_yaml(base_path)
    suggestions, explanations = suggest_parameters(raw_features)

    config.setdefault("features", {})
    config.setdefault("velocity", {})
    config["features"]["motion_intensity_scale"] = suggestions.motion_intensity_scale
    config["features"]["motion_energy_scale"] = suggestions.motion_energy_scale
    config["features"]["stability_variance_scale"] = suggestions.stability_variance_scale
    config["features"]["frequency_scale_hz"] = suggestions.frequency_scale_hz
    config["velocity"]["active_velocity_px_s"] = suggestions.active_velocity_px_s

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    return output_path, suggestions, explanations


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Generate calibrated posture normalization config."
    )
    parser.add_argument("--raw-features", default="raw_features.csv")
    parser.add_argument("--base-config", default="config/config.yaml")
    parser.add_argument("--output", default="config_calibrated.yaml")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    output, _, _ = generate_config(args.raw_features, args.base_config, args.output)
    print(f"Calibrated config saved to {output}")


if __name__ == "__main__":
    main()
