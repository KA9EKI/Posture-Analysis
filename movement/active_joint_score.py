"""Active joint fraction with confidence-aware denominator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import VelocityConfig
from movement.feature_utils import clip01, valid_velocities
from movement.types import VelocityFrame


@dataclass
class ActiveJointScore:
    """Fraction of visible joints moving above the configured speed threshold.

    Formula:
        ``active_joint_score = count(v_j >= active_velocity_px_s) / count(valid_j)``.

    The denominator is only valid joints, not all 14 SLP joints. This prevents
    blankets or occlusions from making true visible motion look artificially
    inactive.
    """

    config: VelocityConfig = VelocityConfig()

    def __init__(
        self,
        config: VelocityConfig | None = None,
        threshold: float | None = None,
    ) -> None:
        self.config = config or VelocityConfig()
        self.threshold = (
            self.config.active_velocity_px_s if threshold is None else float(threshold)
        )

    def compute(self, velocities: VelocityFrame | np.ndarray) -> float:
        values = valid_velocities(velocities)
        if values.size == 0:
            return 0.0
        return clip01(float(np.sum(values >= self.threshold)) / float(values.size))
