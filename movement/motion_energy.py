import numpy as np


class MotionEnergy:

    def __init__(self):
        pass

    def compute(self, velocities):

        if len(velocities) == 0:
            return 0.0

        energy = np.sum(
            np.square(velocities)
        )

        return float(energy)