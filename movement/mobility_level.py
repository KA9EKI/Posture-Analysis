import numpy as np


class MobilityLevel:

    def compute(
        self,
        active_joint_score,
        motion_energy,
        immobile_seconds
    ):

        me_norm = min(
            motion_energy / 50000.0,
            1.0
        )

        immobile_penalty = min(
            immobile_seconds / 300.0,
            1.0
        )

        mobility = (
            0.5 * active_joint_score +
            0.3 * me_norm -
            0.2 * immobile_penalty
        )

        return float(
            np.clip(mobility, 0, 1)
        )