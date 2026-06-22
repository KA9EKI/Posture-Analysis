"""Conservative seizure-like movement score for ICU posture monitoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01


@dataclass
class SeizureScore:
    """Combine sustained energy, active joints, and rhythmicity.

    This is not a clinical seizure diagnosis. It is a conservative
    ``SEIZURE_LIKE`` motion flag intended to reduce false positives from pose
    jitter and single-joint artifacts.

    Formula:
        ``instant = 0.45*energy + 0.25*active + 0.30*rhythmicity`` only when
        energy, active-joint score, and rhythmicity exceed configured minimums.
        Otherwise the instant score is damped. A leaky temporal accumulator then
        requires sustained evidence for roughly ``seizure_sustain_s`` seconds.
    """

    config: FeatureConfig = FeatureConfig()

    def __post_init__(self) -> None:
        self._evidence_seconds = 0.0

    def compute(
        self,
        motion_energy: float,
        active_joint_score: float,
        rhythmicity: float,
        dt: float | None = None,
    ) -> float:
        meets_gate = (
            motion_energy >= self.config.seizure_energy_threshold
            and active_joint_score >= self.config.seizure_active_threshold
            and rhythmicity >= self.config.seizure_rhythmicity_threshold
        )

        instant = (
            0.45 * motion_energy
            + 0.25 * active_joint_score
            + 0.30 * rhythmicity
        )
        if not meets_gate:
            instant *= 0.35

        step = 0.0 if dt is None else max(float(dt), 0.0)
        if meets_gate:
            self._evidence_seconds += step
        else:
            self._evidence_seconds = max(0.0, self._evidence_seconds - 2.0 * step)

        sustain = clip01(self._evidence_seconds / self.config.seizure_sustain_s)
        return clip01(float(np.clip(instant, 0.0, 1.0)) * (0.5 + 0.5 * sustain))


SeizureLikeScore = SeizureScore
