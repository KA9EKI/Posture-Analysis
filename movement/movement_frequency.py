"""Movement frequency over a rolling temporal window."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01


@dataclass
class MovementFrequency:
    """Estimate how often motion state toggles in recent frames.

    Formula:
        A binary activity sample is ``1`` when normalized motion intensity is
        above the immobility threshold, otherwise ``0``. Frequency is estimated
        from activity transitions:
        ``Hz = transitions / (2 * duration_seconds)``.

    The normalized output is ``clip(Hz / frequency_scale_hz, 0, 1)``.
    """

    config: FeatureConfig = FeatureConfig()

    def __post_init__(self) -> None:
        self._history: deque[tuple[float, int]] = deque(maxlen=self.config.frequency_window)

    def compute(self, motion_intensity: float, timestamp: float) -> float:
        active = int(motion_intensity >= self.config.immobility_motion_threshold)
        self._history.append((float(timestamp), active))

        if len(self._history) < 4:
            return 0.0

        samples = list(self._history)
        duration = max(samples[-1][0] - samples[0][0], 1e-6)
        states = np.array([state for _, state in samples], dtype=np.int8)
        transitions = int(np.sum(states[1:] != states[:-1]))
        hz = transitions / (2.0 * duration)
        return clip01(hz / self.config.frequency_scale_hz)
