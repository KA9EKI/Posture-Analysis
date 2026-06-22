"""Immobility duration tracking using video time, not wall-clock time."""

from __future__ import annotations

from dataclasses import dataclass

from config.loader import FeatureConfig


@dataclass
class ImmobilityTracker:
    """Track how long the patient has remained below movement threshold.

    Formula:
        If ``motion_intensity > immobility_motion_threshold``, reset the
        counter. Otherwise accumulate ``dt`` seconds. The returned value is raw
        seconds because clinicians and downstream rules need interpretable
        duration, not only a normalized score.
    """

    config: FeatureConfig = FeatureConfig()

    def __init__(
        self,
        config: FeatureConfig | None = None,
        motion_threshold: float | None = None,
    ) -> None:
        self.config = config or FeatureConfig()
        self.motion_threshold = (
            self.config.immobility_motion_threshold
            if motion_threshold is None
            else float(motion_threshold)
        )
        self.immobile_seconds = 0.0

    def compute(self, motion_intensity: float, dt: float | None = None) -> float:
        step = 0.0 if dt is None else max(float(dt), 0.0)
        if motion_intensity > self.motion_threshold:
            self.immobile_seconds = 0.0
        else:
            self.immobile_seconds += step
        return float(self.immobile_seconds)

    def normalized(self) -> float:
        """Return immobility duration normalized to ``[0, 1]`` for models."""

        return min(self.immobile_seconds / self.config.immobility_report_scale_s, 1.0)
