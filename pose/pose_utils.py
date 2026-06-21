import numpy as np
from collections import deque


class KeypointSmoother:

    def __init__(
        self,
        window_size=5,
        alpha=0.9
    ):

        self.window_size = window_size
        self.alpha = alpha

        self.history = deque(maxlen=window_size)

        self.prev = None

    def smooth(self, keypoints):

        self.history.append(keypoints.copy())

        if len(self.history) < self.window_size:

            median_points = keypoints

        else:

            median_points = np.median(
                np.array(self.history),
                axis=0
            )

        if self.prev is None:

            self.prev = median_points.copy()

            return median_points

        smoothed = (
            self.alpha * self.prev
            +
            (1 - self.alpha) * median_points
        )

        self.prev = smoothed.copy()

        return smoothed