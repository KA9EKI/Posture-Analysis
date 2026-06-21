import numpy as np


class SeizureRisk:

    def compute(
        self,
        seizure_score,
        rhythmicity
    ):

        risk = (
            0.7 * seizure_score +
            0.3 * rhythmicity
        )

        return float(
            np.clip(risk, 0, 1)
        )