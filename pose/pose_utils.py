"""Pose preprocessing utilities for SLP-14 RTMPose output.

This module converts raw RTMPose keypoints into stable ``PoseFrame`` objects.
It is intentionally conservative for ICU monitoring: low-confidence or
implausibly jumping joints are marked invalid, and carried-forward coordinates
are used only to maintain temporal continuity for filters, not as evidence of
movement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import FilteringConfig, PoseConfig
from movement.types import BoolArray, FloatArray, PoseFrame


@dataclass
class KeypointPreprocessor:
    """Confidence-aware missing-value, outlier, and EMA filter.

    Mathematical formulation:
        For a valid joint ``j`` with observed position ``x_t[j]`` and previous
        smoothed position ``s_{t-1}[j]``, the filtered coordinate is
        ``s_t[j] = alpha * s_{t-1}[j] + (1 - alpha) * x_t[j]``.

    A joint is valid only if its confidence exceeds the configured threshold,
    coordinates are finite, and its raw displacement from the previous smoothed
    position is below ``max_joint_jump_px``. Invalid joints are excluded from
    metrics. If ``carry_forward_missing`` is true, their coordinates are copied
    from the previous smoothed frame so that one dropped detection does not
    create a large artificial velocity on reappearance.
    """

    pose_config: PoseConfig
    filtering_config: FilteringConfig

    def __post_init__(self) -> None:
        self._prev_smoothed: FloatArray | None = None
        self._prev_valid: BoolArray | None = None

    def process(
        self,
        keypoints: np.ndarray,
        scores: np.ndarray,
        dt: float,
        timestamp: float,
    ) -> PoseFrame | None:
        """Build a filtered ``PoseFrame`` from raw model outputs.

        Args:
            keypoints: Raw ``(14, 2)`` RTMPose SLP keypoints.
            scores: Raw ``(14,)`` confidence scores.
            dt: Seconds since the previous video frame.
            timestamp: Video timestamp in seconds.

        Returns:
            ``PoseFrame`` when enough valid joints are present, otherwise
            ``None``. Returning ``None`` prevents downstream modules from
            interpreting a nearly invisible body as stillness.
        """

        points = np.asarray(keypoints, dtype=np.float64)
        conf = np.asarray(scores, dtype=np.float64)
        expected = self.pose_config.expected_keypoints

        if points.shape != (expected, 2):
            raise ValueError(f"Expected keypoints shape ({expected}, 2), got {points.shape}.")
        if conf.shape != (expected,):
            raise ValueError(f"Expected scores shape ({expected},), got {conf.shape}.")

        finite_mask = np.isfinite(points).all(axis=1) & np.isfinite(conf)
        confidence_mask = conf >= self.pose_config.confidence_threshold
        valid_mask = finite_mask & confidence_mask

        prev_finite = np.zeros(expected, dtype=bool)
        if self._prev_smoothed is not None:
            prev_finite = np.isfinite(self._prev_smoothed).all(axis=1)
            displacement = np.linalg.norm(points - self._prev_smoothed, axis=1)
            outlier_mask = displacement <= self.filtering_config.max_joint_jump_px
            valid_mask &= outlier_mask | ~prev_finite

        smoothed = np.full_like(points, np.nan, dtype=np.float64)
        alpha = self.filtering_config.ema_alpha

        if self._prev_smoothed is None:
            smoothed[valid_mask] = points[valid_mask]
        else:
            smooth_mask = valid_mask & prev_finite
            initialize_mask = valid_mask & ~prev_finite

            smoothed[smooth_mask] = (
                alpha * self._prev_smoothed[smooth_mask]
                + (1.0 - alpha) * points[smooth_mask]
            )
            smoothed[initialize_mask] = points[initialize_mask]

            missing_mask = ~valid_mask
            if self.pose_config.carry_forward_missing:
                smoothed[missing_mask] = self._prev_smoothed[missing_mask]

        valid_mask &= np.isfinite(smoothed).all(axis=1)

        if int(np.sum(valid_mask)) < self.filtering_config.min_valid_keypoints:
            if self._prev_smoothed is not None and self.pose_config.carry_forward_missing:
                smoothed = self._prev_smoothed.copy()
            self._prev_smoothed = smoothed.copy()
            self._prev_valid = valid_mask.copy()
            return None

        self._prev_smoothed = smoothed.copy()
        self._prev_valid = valid_mask.copy()

        return PoseFrame(
            keypoints=smoothed,
            scores=conf,
            valid_mask=valid_mask,
            dt=max(float(dt), 1e-6),
            timestamp=float(timestamp),
        )


class KeypointSmoother:
    """Backward-compatible wrapper around ``KeypointPreprocessor``.

    Older code called ``smooth(keypoints)`` without confidence scores. New code
    should use ``KeypointPreprocessor.process`` so invalid joints are visible to
    every movement module.
    """

    def __init__(self, window_size: int = 5, alpha: float = 0.9) -> None:
        del window_size
        self.alpha = alpha
        self.prev: FloatArray | None = None

    def smooth(self, keypoints: np.ndarray) -> FloatArray:
        points = np.asarray(keypoints, dtype=np.float64)
        if self.prev is None:
            self.prev = points.copy()
            return points
        smoothed = self.alpha * self.prev + (1.0 - self.alpha) * points
        self.prev = smoothed.copy()
        return smoothed
