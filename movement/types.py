"""Shared data models for posture movement analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class PatientState(str, Enum):
    """Discrete ICU patient movement states emitted by the classifier."""

    STILL = "STILL"
    SLEEPING = "SLEEPING"
    MINOR_MOVEMENT = "MINOR_MOVEMENT"
    NORMAL_MOVEMENT = "NORMAL_MOVEMENT"
    RESTLESS = "RESTLESS"
    SEIZURE_LIKE = "SEIZURE_LIKE"


@dataclass(frozen=True)
class PoseFrame:
    """A confidence-filtered pose frame.

    Attributes:
        keypoints: ``(N, 2)`` smoothed keypoints in image coordinates. Missing
            joints may be carried forward for temporal continuity but remain
            invalid in ``valid_mask``.
        scores: ``(N,)`` RTMPose keypoint confidence scores.
        valid_mask: ``(N,)`` mask after confidence, finite-value, and outlier
            filtering.
        dt: Seconds since the previous processed video frame.
        timestamp: Video timestamp in seconds.
    """

    keypoints: FloatArray
    scores: FloatArray
    valid_mask: BoolArray
    dt: float
    timestamp: float


@dataclass(frozen=True)
class VelocityFrame:
    """Per-joint robust speed estimates.

    ``velocities`` contains non-negative per-joint speeds in pixels/second after
    confidence gating, dead-zone suppression, clipping, and temporal smoothing.
    Invalid joints are set to zero and excluded by ``valid_mask``.
    """

    velocities: FloatArray
    valid_mask: BoolArray
    dt: float
    timestamp: float


@dataclass(frozen=True)
class MovementFeatures:
    """Normalized movement feature vector for one frame.

    All score fields are normalized to ``[0, 1]`` except
    ``immobility_duration_s``, which remains an interpretable duration.
    """

    motion_intensity: float
    active_joint_score: float
    motion_energy: float
    movement_frequency: float
    rhythmicity: float
    body_stability: float
    immobility_duration_s: float
    seizure_like_score: float
