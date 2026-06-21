import numpy as np


class VelocityCalculator:

    def __init__(self):

        self.prev_keypoints = None
        self.prev_scores = None

    def compute(
        self,
        keypoints,
        scores,
        dt,
        confidence_threshold=0.8
    ):

        if self.prev_keypoints is None:

            self.prev_keypoints = keypoints.copy()
            self.prev_scores = scores.copy()

            return np.zeros(len(keypoints))

        velocities = np.zeros(len(keypoints))

        for i in range(len(keypoints)):

            # ignore unreliable keypoints
            if (
                scores[i] < confidence_threshold
                or
                self.prev_scores[i] < confidence_threshold
            ):
                continue

            displacement = np.linalg.norm(
                keypoints[i] -
                self.prev_keypoints[i]
            )

            velocities[i] = displacement / dt

        self.prev_keypoints = keypoints.copy()
        self.prev_scores = scores.copy()

        return velocities