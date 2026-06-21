import numpy as np


class ActiveJointScore:

    def __init__(self, threshold=20.0):
        """
        threshold:
            velocity threshold (px/sec)
            above which a joint is considered active
        """
        self.threshold = threshold

    def compute(self, velocities):

        if len(velocities) == 0:
            return 0.0

        active_joints = np.sum(
            velocities > self.threshold
        )

        total_joints = len(velocities)

        score = active_joints / total_joints

        return float(score)