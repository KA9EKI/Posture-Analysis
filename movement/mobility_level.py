"""Compatibility normalized mobility proxy."""

from __future__ import annotations

from dataclasses import dataclass

from config.loader import FeatureConfig
from movement.feature_utils import clip01


@dataclass
class MobilityLevel:
    """Estimate visible mobility from normalized movement features."""

    config: FeatureConfig = FeatureConfig()

    def compute(
        self,
        active_joint_score: float,
        motion_energy: float,
        immobile_seconds: float,
    ) -> float:
        immobile_penalty = min(
            immobile_seconds / self.config.immobility_report_scale_s,
            1.0,
        )
        mobility = (
            0.55 * active_joint_score
            + 0.35 * motion_energy
            - 0.20 * immobile_penalty
        )
        return clip01(mobility)
