import time


class ImmobilityTracker:

    def __init__(self, motion_threshold=10.0):

        self.motion_threshold = motion_threshold

        self.last_motion_time = time.time()

    def compute(self, motion_intensity):

        current_time = time.time()

        if motion_intensity > self.motion_threshold:

            self.last_motion_time = current_time

            return 0.0

        immobile_duration = (
            current_time -
            self.last_motion_time
        )

        return float(immobile_duration)