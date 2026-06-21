import numpy as np


class DistressScore:

    def __init__(self):

        self.motion_intensity_scale = 100.0

        self.immobility_scale = 300.0

    def compute(
        self,
        motion_intensity,
        active_joint_score,
        body_stability,
        immobile_seconds,
        seizure_score
    ):

        # normalize motion intensity

        mi_norm = min(
            motion_intensity /
            self.motion_intensity_scale,
            1.0
        )

        # invert stability
        # stable -> low distress

        instability = 1.0 - body_stability

        # invert immobility
        # long immobility -> low distress

        immobility_factor = 1.0 - min(
            immobile_seconds /
            self.immobility_scale,
            1.0
        )

        distress = (
            0.25 * mi_norm +
            0.20 * active_joint_score +
            0.20 * instability +
            0.15 * seizure_score +
            0.20 * immobility_factor
        )

        distress = np.clip(
            distress,
            0.0,
            1.0
        )

        return float(distress)