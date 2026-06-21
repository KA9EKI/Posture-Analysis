import numpy as np


class MovementDistress:

    def compute(
        self,
        posture_distress_score,
        motion_intensity,
        motion_energy
    ):

        mi_norm = min(
            motion_intensity / 50.0,
            1.0
        )

        me_norm = min(
            motion_energy / 50000.0,
            1.0
        )

        score = (
            0.5 * posture_distress_score +
            0.3 * mi_norm +
            0.2 * me_norm
        )

        return float(np.clip(score, 0, 1))