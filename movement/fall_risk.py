import numpy as np


class FallRisk:

    def compute(
        self,
        motion_intensity,
        body_stability
    ):

        mi_norm = min(
            motion_intensity / 50.0,
            1.0
        )

        instability = (
            1.0 - body_stability
        )

        score = (
            0.6 * mi_norm +
            0.4 * instability
        )

        return float(
            np.clip(score, 0, 1)
        )