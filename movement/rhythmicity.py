import numpy as np
from collections import deque


class RhythmicityDetector:

    def __init__(self, history_size=128):

        self.history = deque(maxlen=history_size)

    def compute(self, motion_intensity):

        self.history.append(motion_intensity)

        if len(self.history) < 32:
            return 0.0

        signal = np.array(self.history)

        signal = signal - np.mean(signal)

        fft = np.fft.rfft(signal)

        power = np.abs(fft) ** 2

        power[0] = 0

        total_power = np.sum(power)

        if total_power == 0:
            return 0.0

        dominant_power = np.max(power)

        rhythmicity = dominant_power / total_power

        return float(rhythmicity)