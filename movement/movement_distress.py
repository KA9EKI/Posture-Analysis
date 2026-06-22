"""Compatibility wrapper for movement distress proxy."""

from __future__ import annotations

from dataclasses import dataclass

from movement.feature_utils import clip01


@dataclass
class MovementDistress:
    """Combine normalized posture distress and movement features.

    Inputs are expected to already be normalized to ``[0, 1]``. This class is
    retained for integrations that still consume a scalar movement-distress
    proxy; new ICU code should prefer ``PatientState``.
    """

    posture_weight: float = 0.5
    intensity_weight: float = 0.3
    energy_weight: float = 0.2

    def compute(
        self,
        posture_distress_score: float,
        motion_intensity: float,
        motion_energy: float,
    ) -> float:
        score = (
            self.posture_weight * posture_distress_score
            + self.intensity_weight * motion_intensity
            + self.energy_weight * motion_energy
        )
        return clip01(score)
