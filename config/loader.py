"""Typed YAML configuration for ICU posture analysis.

The production pipeline keeps thresholds in ``config/config.yaml`` so movement
metrics can be calibrated per camera, bed geometry, and RTMPose checkpoint
without editing code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem paths used by inference, logging, and evaluation."""

    pose_config: str
    checkpoint: str
    video_source: str
    session_log_dir: str
    evaluation_output_dir: str


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings for model device, display, and frame timing."""

    device: str = "cuda:0"
    display_width: int = 1280
    display_height: int = 720
    use_video_fps: bool = True
    fallback_fps: float = 30.0


@dataclass(frozen=True)
class PoseConfig:
    """SLP-14 keypoint metadata and confidence policy.

    The expected ordering follows the common LSP-style 14-joint layout used by
    many SLP conversions: ankles, knees, hips, wrists, elbows, shoulders,
    thorax, and head top. Torso indices intentionally exclude ``head_top`` for
    body stability because head jitter is not a reliable bed-center signal.
    """

    expected_keypoints: int = 14
    confidence_threshold: float = 0.45
    carry_forward_missing: bool = True
    keypoint_names: list[str] = field(default_factory=list)
    torso_indices: list[int] = field(default_factory=lambda: [2, 3, 8, 9, 12])
    limb_indices: list[int] = field(default_factory=lambda: [0, 1, 4, 5, 6, 7, 10, 11])


@dataclass(frozen=True)
class FilteringConfig:
    """Temporal filtering parameters for keypoint positions."""

    ema_alpha: float = 0.72
    max_joint_jump_px: float = 80.0
    min_valid_keypoints: int = 3


@dataclass(frozen=True)
class VelocityConfig:
    """Velocity estimation thresholds in image pixels per second."""

    dead_zone_px: float = 2.0
    max_velocity_px_s: float = 250.0
    smoothing_alpha: float = 0.55
    active_velocity_px_s: float = 18.0


@dataclass(frozen=True)
class FeatureConfig:
    """Normalization and windowing parameters for movement features."""

    motion_intensity_scale: float = 80.0
    motion_energy_scale: float = 6500.0
    stability_variance_scale: float = 900.0
    immobility_motion_threshold: float = 0.08
    immobility_report_scale_s: float = 300.0
    frequency_window: int = 90
    frequency_scale_hz: float = 2.5
    rhythmicity_window: int = 128
    rhythmicity_min_samples: int = 32
    rhythmicity_min_hz: float = 0.5
    rhythmicity_max_hz: float = 6.0
    seizure_energy_threshold: float = 0.35
    seizure_active_threshold: float = 0.25
    seizure_rhythmicity_threshold: float = 0.45
    seizure_sustain_s: float = 2.0


@dataclass(frozen=True)
class StateClassifierConfig:
    """Thresholds used to map continuous features into patient movement state."""

    still_motion: float = 0.04
    sleeping_immobility_s: float = 120.0
    minor_motion: float = 0.18
    normal_motion: float = 0.45
    restless_motion: float = 0.65
    restless_active: float = 0.35
    seizure_score: float = 0.70


@dataclass(frozen=True)
class CalibrationConfig:
    """Calibration report settings."""

    percentile: int = 95
    min_samples: int = 100


@dataclass(frozen=True)
class VisualizationConfig:
    """OpenCV overlay settings."""

    confidence_draw_threshold: float = 0.45
    font_scale: float = 0.58
    line_height: int = 28


@dataclass(frozen=True)
class ICUPostureConfig:
    """Top-level application configuration."""

    paths: PathsConfig
    runtime: RuntimeConfig
    pose: PoseConfig
    filtering: FilteringConfig
    velocity: VelocityConfig
    features: FeatureConfig
    state_classifier: StateClassifierConfig
    calibration: CalibrationConfig
    visualization: VisualizationConfig


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return value


def load_config(path: str | Path = "config/config.yaml") -> ICUPostureConfig:
    """Load and validate the YAML configuration file.

    Args:
        path: Path to a YAML file containing the top-level config sections.

    Returns:
        A frozen ``ICUPostureConfig`` dataclass tree.
    """

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    return ICUPostureConfig(
        paths=PathsConfig(**_section(raw, "paths")),
        runtime=RuntimeConfig(**_section(raw, "runtime")),
        pose=PoseConfig(**_section(raw, "pose")),
        filtering=FilteringConfig(**_section(raw, "filtering")),
        velocity=VelocityConfig(**_section(raw, "velocity")),
        features=FeatureConfig(**_section(raw, "features")),
        state_classifier=StateClassifierConfig(**_section(raw, "state_classifier")),
        calibration=CalibrationConfig(**_section(raw, "calibration")),
        visualization=VisualizationConfig(**_section(raw, "visualization")),
    )
