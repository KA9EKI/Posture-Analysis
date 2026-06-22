"""Robust confidence-aware velocity estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.loader import VelocityConfig
from movement.types import FloatArray, PoseFrame, VelocityFrame


@dataclass
class VelocityCalculator:
    """Estimate per-joint speed while suppressing pose jitter.

    Mathematical formulation:
        For valid joint ``j``, raw speed is
        ``v_t[j] = ||s_t[j] - s_{t-1}[j]||_2 / dt``.

    If displacement is below ``dead_zone_px`` it is treated as detector jitter
    and speed becomes zero. Speeds are clipped at ``max_velocity_px_s`` and then
    smoothed as ``u_t = beta * u_{t-1} + (1 - beta) * v_t``. Invalid joints are
    zeroed and excluded from feature aggregation through ``valid_mask``.
    """

    config: VelocityConfig = VelocityConfig()

    def __post_init__(self) -> None:
        self._prev_pose: PoseFrame | None = None
        self._prev_velocity: FloatArray | None = None

    def compute(
        self,
        pose_frame: PoseFrame | None = None,
        keypoints: np.ndarray | None = None,
        scores: np.ndarray | None = None,
        dt: float | None = None,
        confidence_threshold: float = 0.8,
    ) -> VelocityFrame | FloatArray:
        """Compute velocity from a ``PoseFrame`` or legacy arrays.

        New pipeline code should pass ``pose_frame``. The legacy array path is
        retained so external notebooks importing this class do not break.
        """

        if pose_frame is None:
            if keypoints is None or scores is None or dt is None:
                raise ValueError("Either pose_frame or keypoints, scores, and dt are required.")
            return self._compute_legacy(keypoints, scores, dt, confidence_threshold)

        if self._prev_pose is None:
            self._prev_pose = pose_frame
            self._prev_velocity = np.zeros(len(pose_frame.keypoints), dtype=np.float64)
            return VelocityFrame(
                velocities=self._prev_velocity.copy(),
                valid_mask=np.zeros_like(pose_frame.valid_mask),
                dt=pose_frame.dt,
                timestamp=pose_frame.timestamp,
            )

        valid_mask = pose_frame.valid_mask & self._prev_pose.valid_mask
        displacement = np.linalg.norm(
            pose_frame.keypoints - self._prev_pose.keypoints,
            axis=1,
        )
        displacement[~np.isfinite(displacement)] = 0.0

        raw = np.zeros(len(displacement), dtype=np.float64)
        moving_mask = valid_mask & (displacement >= self.config.dead_zone_px)
        raw[moving_mask] = displacement[moving_mask] / max(pose_frame.dt, 1e-6)
        raw = np.clip(raw, 0.0, self.config.max_velocity_px_s)

        if self._prev_velocity is None:
            smoothed = raw
        else:
            beta = self.config.smoothing_alpha
            smoothed = beta * self._prev_velocity + (1.0 - beta) * raw
            smoothed[~valid_mask] = 0.0

        self._prev_pose = pose_frame
        self._prev_velocity = smoothed.copy()

        return VelocityFrame(
            velocities=smoothed,
            valid_mask=valid_mask,
            dt=pose_frame.dt,
            timestamp=pose_frame.timestamp,
        )

    def _compute_legacy(
        self,
        keypoints: np.ndarray,
        scores: np.ndarray,
        dt: float,
        confidence_threshold: float,
    ) -> FloatArray:
        points = np.asarray(keypoints, dtype=np.float64)
        conf = np.asarray(scores, dtype=np.float64)
        valid = conf >= confidence_threshold

        frame = PoseFrame(
            keypoints=points,
            scores=conf,
            valid_mask=valid,
            dt=max(float(dt), 1e-6),
            timestamp=0.0,
        )
        velocity_frame = self.compute(pose_frame=frame)
        if isinstance(velocity_frame, VelocityFrame):
            return velocity_frame.velocities
        return velocity_frame
