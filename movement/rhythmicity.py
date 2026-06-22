"""Rhythmic movement detector with sampling-rate-aware FFT."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from config.loader import FeatureConfig
from movement.feature_utils import clip01


@dataclass
class RhythmicityDetector:
    """Estimate periodicity of recent motion intensity.

    Formula:
        Given recent ``(timestamp, motion_intensity)`` samples, subtract the
        mean, compute the real FFT, restrict power to the configured clinical
        movement band, and return
        ``dominant_band_power / total_band_power``.

    The frequency band prevents slow repositioning or one-off detector bounces
    from looking rhythmic. Output is normalized to ``[0, 1]``.
    """

    config: FeatureConfig = FeatureConfig()

    def __init__(
        self,
        config: FeatureConfig | None = None,
        history_size: int | None = None,
    ) -> None:
        self.config = config or FeatureConfig()
        size = self.config.rhythmicity_window if history_size is None else int(history_size)
        self.history: deque[tuple[float, float]] = deque(maxlen=size)

    def compute(self, motion_intensity: float, timestamp: float | None = None) -> float:
        if timestamp is None:
            timestamp = float(len(self.history))
        self.history.append((float(timestamp), float(motion_intensity)))

        if len(self.history) < self.config.rhythmicity_min_samples:
            return 0.0

        samples = list(self.history)
        times = np.asarray([t for t, _ in samples], dtype=np.float64)
        signal = np.asarray([v for _, v in samples], dtype=np.float64)
        duration = max(times[-1] - times[0], 1e-6)
        sample_rate = max((len(signal) - 1) / duration, 1e-6)

        signal = signal - float(np.mean(signal))
        if float(np.std(signal)) < 1e-6:
            return 0.0

        fft = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)
        power = np.square(np.abs(fft))
        band = (
            (freqs >= self.config.rhythmicity_min_hz)
            & (freqs <= self.config.rhythmicity_max_hz)
        )

        band_power = power[band]
        total_power = float(np.sum(band_power))
        if total_power <= 1e-12:
            return 0.0

        return clip01(float(np.max(band_power)) / total_power)
