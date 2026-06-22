"""Movement-derived distress proxy for ICU monitoring.

This module is retained for compatibility, but the production pipeline now
emits patient movement states instead of treating a single distress scalar as a
medical conclusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01


@dataclass
class DistressScore:
    """Compute a bounded movement distress proxy.

    Formula:
        ``0.30*motion + 0.20*active + 0.20*instability + 0.20*seizure_like
        + 0.10*recent_mobility``.

    Long immobility is not automatically distress; it only lowers the
    recent-mobility term. Clinical distress interpretation should come from a
    larger multimodal ICU system.
    """

    config: FeatureConfig = FeatureConfig()

    def compute(
        self,
        motion_intensity: float,
        active_joint_score: float,
        body_stability: float,
        immobile_seconds: float,
        seizure_score: float,
    ) -> float:
        instability = 1.0 - body_stability
        recent_mobility = 1.0 - min(
            immobile_seconds / self.config.immobility_report_scale_s,
            1.0,
        )
        score = (
            0.30 * motion_intensity
            + 0.20 * active_joint_score
            + 0.20 * instability
            + 0.20 * seizure_score
            + 0.10 * recent_mobility
        )
        return clip01(float(np.clip(score, 0.0, 1.0)))
