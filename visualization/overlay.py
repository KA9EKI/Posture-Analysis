"""OpenCV overlays for movement features and patient state."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config.loader import VisualizationConfig
from movement.types import MovementFeatures, PatientState, PoseFrame


STATE_COLORS: dict[PatientState, tuple[int, int, int]] = {
    PatientState.STILL: (180, 220, 180),
    PatientState.SLEEPING: (255, 200, 80),
    PatientState.MINOR_MOVEMENT: (80, 220, 255),
    PatientState.NORMAL_MOVEMENT: (80, 190, 80),
    PatientState.RESTLESS: (0, 165, 255),
    PatientState.SEIZURE_LIKE: (0, 0, 255),
}


@dataclass
class ICUOverlay:
    """Draw confidence-filtered keypoints and movement metrics on frames."""

    config: VisualizationConfig

    def draw(
        self,
        frame: np.ndarray,
        pose_frame: PoseFrame | None,
        features: MovementFeatures | None,
        state: PatientState | None,
    ) -> np.ndarray:
        """Return a frame annotated with posture-analysis status."""

        if pose_frame is not None:
            for (x, y), conf, valid in zip(
                pose_frame.keypoints,
                pose_frame.scores,
                pose_frame.valid_mask,
            ):
                if (
                    not valid
                    or conf < self.config.confidence_draw_threshold
                    or not np.isfinite([x, y]).all()
                ):
                    continue
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)

        if features is None or state is None:
            cv2.putText(
                frame,
                "No reliable pose",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                (0, 0, 255),
                2,
            )
            return frame

        color = STATE_COLORS[state]
        cv2.rectangle(frame, (14, 12), (430, 245), (20, 20, 20), -1)
        cv2.rectangle(frame, (14, 12), (430, 245), color, 2)

        rows = [
            f"State: {state.value}",
            f"Motion Intensity: {features.motion_intensity:.2f}",
            f"Active Joints: {features.active_joint_score:.2f}",
            f"Motion Energy: {features.motion_energy:.2f}",
            f"Body Stability: {features.body_stability:.2f}",
            f"Rhythmicity: {features.rhythmicity:.2f}",
            f"Immobility: {features.immobility_duration_s:.1f}s",
            f"Seizure-like: {features.seizure_like_score:.2f}",
        ]
        y = 38
        for idx, text in enumerate(rows):
            row_color = color if idx == 0 else (235, 235, 235)
            cv2.putText(
                frame,
                text,
                (24, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                row_color,
                2,
            )
            y += self.config.line_height
        return frame
