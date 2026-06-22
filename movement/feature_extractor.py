"""High-level movement feature extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from config.loader import FeatureConfig, PoseConfig, VelocityConfig
from movement.active_joint_score import ActiveJointScore
from movement.body_stability import BodyStability
from movement.immobility import ImmobilityTracker
from movement.motion_energy import MotionEnergy
from movement.motion_intensity import MotionIntensity
from movement.movement_frequency import MovementFrequency
from movement.rhythmicity import RhythmicityDetector
from movement.seizure_score import SeizureScore
from movement.types import MovementFeatures, PoseFrame, VelocityFrame


@dataclass
class MovementFeatureExtractor:
    """Compute all production movement features for a processed frame."""

    feature_config: FeatureConfig
    velocity_config: VelocityConfig
    pose_config: PoseConfig

    def __post_init__(self) -> None:
        self.motion_intensity = MotionIntensity(self.feature_config)
        self.active_joint_score = ActiveJointScore(self.velocity_config)
        self.motion_energy = MotionEnergy(self.feature_config)
        self.movement_frequency = MovementFrequency(self.feature_config)
        self.body_stability = BodyStability(
            pose_config=self.pose_config,
            feature_config=self.feature_config,
        )
        self.immobility = ImmobilityTracker(self.feature_config)
        self.rhythmicity = RhythmicityDetector(self.feature_config)
        self.seizure_like = SeizureScore(self.feature_config)

    def compute(self, pose_frame: PoseFrame, velocity_frame: VelocityFrame) -> MovementFeatures:
        """Return normalized movement features for the current frame."""

        motion_intensity = self.motion_intensity.compute(velocity_frame)
        active_joint_score = self.active_joint_score.compute(velocity_frame)
        motion_energy = self.motion_energy.compute(velocity_frame)
        body_stability = self.body_stability.compute(pose_frame)
        immobility_duration_s = self.immobility.compute(motion_intensity, pose_frame.dt)
        movement_frequency = self.movement_frequency.compute(
            motion_intensity,
            pose_frame.timestamp,
        )
        rhythmicity = self.rhythmicity.compute(motion_intensity, pose_frame.timestamp)
        seizure_like_score = self.seizure_like.compute(
            motion_energy=motion_energy,
            active_joint_score=active_joint_score,
            rhythmicity=rhythmicity,
            dt=pose_frame.dt,
        )

        return MovementFeatures(
            motion_intensity=motion_intensity,
            active_joint_score=active_joint_score,
            motion_energy=motion_energy,
            movement_frequency=movement_frequency,
            rhythmicity=rhythmicity,
            body_stability=body_stability,
            immobility_duration_s=immobility_duration_s,
            seizure_like_score=seizure_like_score,
        )
