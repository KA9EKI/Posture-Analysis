"""Normalized motion energy from robust per-joint velocities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01, valid_velocities
from movement.types import VelocityFrame


@dataclass
class MotionEnergy:
    """Compute bounded average kinetic proxy.

    Formula:
        ``energy = mean(min(v_j^2, motion_energy_scale)) / motion_energy_scale``.

    The mean is over valid joints only, and each joint contribution is capped
    before averaging. This is a deliberate ICU safety choice: a single jittery
    wrist or hidden ankle should not create a seizure-like energy spike.
    """

    config: FeatureConfig = FeatureConfig()

    def compute(self, velocities: VelocityFrame | np.ndarray) -> float:
        values = valid_velocities(velocities)
        if values.size == 0:
            return 0.0
        squared = np.square(values)
        capped = np.minimum(squared, self.config.motion_energy_scale)
        return clip01(float(np.mean(capped)) / self.config.motion_energy_scale)
