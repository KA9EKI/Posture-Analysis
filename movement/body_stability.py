import numpy as np
from collections import deque


class BodyStability:

    def __init__(self, history_size=30):

        self.history = deque(maxlen=history_size)

    def compute(self, keypoints):

        torso = keypoints[[2, 3, 12, 13]]

        centroid_x = np.mean(torso[:, 0])
        centroid_y = np.mean(torso[:, 1])

        centroid = np.array([
            centroid_x,
            centroid_y
        ])

        self.history.append(centroid)

        if len(self.history) < 5:
            return 1.0

        points = np.array(self.history)

        variance_x = np.var(points[:, 0])
        variance_y = np.var(points[:, 1])

        total_variance = variance_x + variance_y

        stability = 1.0 / (1.0 + total_variance)

        return float(stability)

    def get_variance(self):

        if len(self.history) < 5:
            return 0.0

        points = np.array(self.history)

        variance_x = np.var(points[:, 0])
        variance_y = np.var(points[:, 1])

        return float(
            variance_x +
            variance_y
        )