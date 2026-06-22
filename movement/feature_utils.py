"""Common helpers for normalized movement feature computation."""

from __future__ import annotations

import numpy as np

from movement.types import FloatArray, VelocityFrame


def clip01(value: float) -> float:
    """Clamp a scalar to the normalized score range ``[0, 1]``."""

    return float(np.clip(value, 0.0, 1.0))


def valid_velocities(
    velocity_frame: VelocityFrame | np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> FloatArray:
    """Return finite valid speeds from either a ``VelocityFrame`` or array."""

    if isinstance(velocity_frame, VelocityFrame):
        velocities = velocity_frame.velocities
        mask = velocity_frame.valid_mask
    else:
        velocities = np.asarray(velocity_frame, dtype=np.float64)
        mask = np.ones_like(velocities, dtype=bool) if valid_mask is None else valid_mask

    finite = np.isfinite(velocities)
    values = velocities[mask & finite]
    return np.asarray(values, dtype=np.float64)
