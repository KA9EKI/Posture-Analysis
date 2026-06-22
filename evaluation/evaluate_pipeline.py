"""Evaluation utilities for ICU posture-analysis session logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_FEATURES = [
    "motion_intensity",
    "active_joint_score",
    "motion_energy",
    "movement_frequency",
    "body_stability",
    "rhythmicity",
    "immobility_duration_s",
    "seizure_like_score",
]


class PipelineEvaluator:
    """Generate distributions, temporal plots, and state transition statistics."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_csv(self, csv_path: str | Path) -> List[Dict[str, str]]:
        """Load a session CSV written by ``SessionLogger``."""

        with Path(csv_path).open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def plot_histograms(
        self,
        rows: Iterable[Dict[str, str]],
        feature_names: List[str] | None = None,
    ) -> None:
        """Save one histogram per feature."""

        cached = list(rows)
        for feature in feature_names or DEFAULT_FEATURES:
            values = self._feature_values(cached, feature)
            if values.size == 0:
                continue
            plt.figure()
            plt.hist(values, bins=30, color="steelblue", edgecolor="black")
            plt.title(f"Distribution of {feature}")
            plt.xlabel(feature)
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{feature}_histogram.png")
            plt.close()

    def plot_temporal(
        self,
        rows: Iterable[Dict[str, str]],
        feature_names: List[str] | None = None,
    ) -> None:
        """Save one temporal trend plot per feature."""

        cached = list(rows)
        for feature in feature_names or DEFAULT_FEATURES:
            values = self._feature_values(cached, feature)
            if values.size < 2:
                continue
            x = np.arange(len(values))
            plt.figure()
            plt.plot(x, values, linewidth=1.5)
            plt.title(f"Temporal trend of {feature}")
            plt.xlabel("Frame")
            plt.ylabel(feature)
            plt.tight_layout()
            plt.savefig(self.output_dir / f"{feature}_temporal.png")
            plt.close()

    def summarize_features(
        self,
        rows: Iterable[Dict[str, str]],
        feature_names: List[str] | None = None,
    ) -> Dict[str, Dict[str, float]]:
        """Return mean, std, min, max, median, and p95 for each feature."""

        cached = list(rows)
        summary: Dict[str, Dict[str, float]] = {}
        for feature in feature_names or DEFAULT_FEATURES:
            values = self._feature_values(cached, feature)
            if values.size == 0:
                continue
            summary[feature] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "median": float(np.median(values)),
                "percentile_95": float(np.percentile(values, 95)),
            }
        return summary

    def summarize_states(self, rows: Iterable[Dict[str, str]]) -> Dict[str, int]:
        """Count frames assigned to each state."""

        counts: Dict[str, int] = {}
        for row in rows:
            state = row.get("state", "")
            counts[state] = counts.get(state, 0) + 1
        return counts

    def state_transitions(self, rows: Iterable[Dict[str, str]]) -> Dict[str, int]:
        """Count adjacent state transitions as ``FROM->TO`` keys."""

        states = [row.get("state", "") for row in rows if row.get("state", "")]
        transitions: Dict[str, int] = {}
        for before, after in zip(states[:-1], states[1:]):
            if before == after:
                continue
            key = f"{before}->{after}"
            transitions[key] = transitions.get(key, 0) + 1
        return transitions

    def save_summary(self, rows: Iterable[Dict[str, str]], output_path: str | Path) -> None:
        """Save feature and state summaries as JSON."""

        cached = list(rows)
        summary = {
            "feature_stats": self.summarize_features(cached),
            "state_counts": self.summarize_states(cached),
            "state_transitions": self.state_transitions(cached),
        }
        with Path(output_path).open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)

    @staticmethod
    def _feature_values(rows: Iterable[Dict[str, str]], feature: str) -> np.ndarray:
        values = [
            float(row[feature])
            for row in rows
            if row.get(feature) not in (None, "")
        ]
        return np.asarray(values, dtype=np.float64)
