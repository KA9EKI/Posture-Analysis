"""Patient movement state classification for ICU posture monitoring."""

from __future__ import annotations

from dataclasses import dataclass

from config.loader import StateClassifierConfig
from movement.types import MovementFeatures, PatientState


@dataclass
class MovementStateClassifier:
    """Classify frame-level patient movement state from normalized features.

    Assumptions:
        This classifier is for bed-bound ICU patients, not generic action
        recognition. It intentionally prioritizes stillness, sleep-like
        immobility, restlessness, and seizure-like motion patterns.
    """

    config: StateClassifierConfig = StateClassifierConfig()

    def classify(self, features: MovementFeatures) -> PatientState:
        """Return one of the six supported patient movement states."""

        if features.seizure_like_score >= self.config.seizure_score:
            return PatientState.SEIZURE_LIKE

        if (
            features.motion_intensity <= self.config.still_motion
            and features.active_joint_score <= self.config.still_motion
        ):
            if features.immobility_duration_s >= self.config.sleeping_immobility_s:
                return PatientState.SLEEPING
            return PatientState.STILL

        restless = (
            features.motion_intensity >= self.config.restless_motion
            or (
                features.motion_intensity >= self.config.normal_motion
                and features.active_joint_score >= self.config.restless_active
                and features.body_stability < 0.65
            )
        )
        if restless:
            return PatientState.RESTLESS

        if features.motion_intensity >= self.config.normal_motion:
            return PatientState.NORMAL_MOVEMENT

        if features.motion_intensity >= self.config.minor_motion:
            return PatientState.MINOR_MOVEMENT

        return PatientState.MINOR_MOVEMENT
