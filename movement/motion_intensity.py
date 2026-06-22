"""Normalized motion intensity for lying ICU patients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01, valid_velocities
from movement.types import VelocityFrame


@dataclass
class MotionIntensity:
    """Compute robust normalized movement magnitude.

    Formula:
        Let ``V`` be finite speeds for currently valid joints. Each joint is
        first normalized and capped:
        ``n_j = clip(v_j / motion_intensity_scale, 0, 1)``.
        The score is the mean of the top 40 percent of ``n_j`` values. This
        detects sparse limb movement while limiting the maximum contribution of
        any single noisy joint.

    Expected input is a ``VelocityFrame``. Raw arrays are accepted for backward
    compatibility and treated as fully valid.
    """

    config: FeatureConfig = FeatureConfig()

    def compute(self, velocities: VelocityFrame | np.ndarray) -> float:
        values = valid_velocities(velocities)
        if values.size == 0:
            return 0.0
        normalized = np.clip(values / self.config.motion_intensity_scale, 0.0, 1.0)
        top_count = max(1, int(np.ceil(0.4 * normalized.size)))
        strongest = np.sort(normalized)[-top_count:]
        return clip01(float(np.mean(strongest)))
