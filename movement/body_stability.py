"""Body stability score for bed-bound SLP-14 pose streams."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig, PoseConfig
from movement.feature_utils import clip01
from movement.types import PoseFrame


@dataclass
class BodyStability:
    """Compute stability from the variance of the visible torso centroid.

    Formula:
        For configured torso joints ``T``, compute the valid centroid
        ``c_t = mean(x_t[j] for j in T if valid_j)``. Over a rolling window,
        ``variance = var(c_x) + var(c_y)`` and
        ``stability = 1 - clip(variance / stability_variance_scale, 0, 1)``.

    SLP assumption:
        The default torso indices are hips, shoulders, and thorax
        ``[2, 3, 8, 9, 12]``. The head-top keypoint is excluded because it is
        often unstable under blankets, pillows, and partial occlusion.
    """

    pose_config: PoseConfig = PoseConfig()
    feature_config: FeatureConfig = FeatureConfig()
    history_size: int = 30

    def __post_init__(self) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=self.history_size)

    def compute(self, pose_frame: PoseFrame | np.ndarray) -> float:
        if isinstance(pose_frame, PoseFrame):
            keypoints = pose_frame.keypoints
            valid_mask = pose_frame.valid_mask
        else:
            keypoints = np.asarray(pose_frame, dtype=np.float64)
            valid_mask = np.isfinite(keypoints).all(axis=1)

        torso_indices = np.asarray(self.pose_config.torso_indices, dtype=int)
        torso_indices = torso_indices[torso_indices < len(keypoints)]
        if torso_indices.size == 0:
            return 1.0

        visible = torso_indices[valid_mask[torso_indices]]
        if visible.size < 2:
            return 1.0

        centroid = np.mean(keypoints[visible], axis=0)
        if not np.isfinite(centroid).all():
            return 1.0

        self.history.append(centroid)
        if len(self.history) < 5:
            return 1.0

        points = np.asarray(self.history, dtype=np.float64)
        variance = float(np.var(points[:, 0]) + np.var(points[:, 1]))
        instability = clip01(variance / self.feature_config.stability_variance_scale)
        return clip01(1.0 - instability)

    def get_variance(self) -> float:
        """Return raw torso-centroid variance for diagnostics."""

        if len(self.history) < 5:
            return 0.0
        points = np.asarray(self.history, dtype=np.float64)
        return float(np.var(points[:, 0]) + np.var(points[:, 1]))
