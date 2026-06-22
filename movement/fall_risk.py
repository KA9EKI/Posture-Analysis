"""Compatibility fall-risk proxy for bed movement."""

from __future__ import annotations

from dataclasses import dataclass

from movement.feature_utils import clip01


@dataclass
class FallRisk:
    """Compute a bounded instability proxy from normalized features.

    For lying ICU posture analysis this is not a general fall detector. It is
    retained only for consumers that already expect a fall-risk-like signal.
    """

    motion_weight: float = 0.55
    instability_weight: float = 0.45

    def compute(
        self,
        motion_intensity: float,
        body_stability: float,
    ) -> float:
        instability = 1.0 - body_stability
        return clip01(self.motion_weight * motion_intensity + self.instability_weight * instability)
