"""Compatibility seizure-risk proxy."""

from __future__ import annotations

from dataclasses import dataclass

from movement.feature_utils import clip01


@dataclass
class SeizureRisk:
    """Combine normalized seizure-like score and rhythmicity."""

    seizure_weight: float = 0.75
    rhythmicity_weight: float = 0.25

    def compute(
        self,
        seizure_score: float,
        rhythmicity: float,
    ) -> float:
        return clip01(
            self.seizure_weight * seizure_score
            + self.rhythmicity_weight * rhythmicity
        )
