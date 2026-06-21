import numpy as np


class SeizureScore:

    def __init__(self):

        self.energy_scale = 50000.0

    def compute(
        self,
        motion_energy,
        active_joint_score,
        rhythmicity
    ):

        # normalize motion energy

        me_norm = min(
            motion_energy /
            self.energy_scale,
            1.0
        )

        score = (
            0.5 * me_norm +
            0.2 * active_joint_score +
            0.3 * rhythmicity
        )

        score = np.clip(
            score,
            0.0,
            1.0
        )

        return float(score)