import numpy as np


class MotionIntensity:

    def __init__(self):
        pass

    def compute(self, velocities):

        if len(velocities) == 0:
            return 0.0

        return float(np.mean(velocities))