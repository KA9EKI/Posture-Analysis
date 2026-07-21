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

# Reference resolution the original fixed pixel values were tuned against.
# All dynamic sizing below is expressed as a ratio of the current frame's
# shorter side to this reference, so the overlay scales consistently for
# both portrait and landscape video.
_REFERENCE_SHORT_SIDE = 720.0


@dataclass
class ICUOverlay:
    """Draw confidence-filtered keypoints and movement metrics on frames."""

    config: VisualizationConfig

    def _scale(self, frame: np.ndarray) -> float:
        """Return a scale factor derived from the frame's short side."""
        h, w = frame.shape[:2]
        short_side = min(h, w)
        # Clamp so extreme resolutions don't produce illegible or
        # comically oversized overlays.
        return float(np.clip(short_side / _REFERENCE_SHORT_SIDE, 0.5, 3.0))

    def draw(
        self,
        frame: np.ndarray,
        pose_frame: PoseFrame | None,
        features: MovementFeatures | None,
        state: PatientState | None,
    ) -> np.ndarray:
        """Return a frame annotated with posture-analysis status."""

        h, w = frame.shape[:2]
        scale = self._scale(frame)

        keypoint_radius = max(1, round(4 * scale))
        margin = round(14 * scale)
        thickness = max(1, round(2 * scale))
        font_scale = self.config.font_scale * scale
        line_height = max(1, round(self.config.line_height * scale))
        text_x = margin + round(10 * scale)
        text_y0 = margin + round(24 * scale)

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
                cv2.circle(frame, (int(x), int(y)), keypoint_radius, (0, 255, 0), -1)

        if features is None or state is None:
            cv2.putText(
                frame,
                "No reliable pose",
                (text_x, text_y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 255),
                thickness,
            )
            return frame

        color = STATE_COLORS[state]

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

        # Size the panel to fit both the text content and the frame,
        # instead of a fixed 430x245 box that clips or floats oddly
        # depending on resolution.
        (max_text_w, _), _ = max(
            (
                cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                for text in rows
            ),
            key=lambda size: size[0][0],
        )
        panel_w = min(w - 2 * margin, text_x - margin + max_text_w + round(16 * scale))
        panel_h = min(
            h - 2 * margin,
            text_y0 - round(20 * scale) + line_height * len(rows) + round(14 * scale),
        )

        cv2.rectangle(
            frame,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            (20, 20, 20),
            -1,
        )
        cv2.rectangle(
            frame,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            color,
            thickness,
        )

        y = text_y0
        for idx, text in enumerate(rows):
            row_color = color if idx == 0 else (235, 235, 235)
            cv2.putText(
                frame,
                text,
                (text_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                row_color,
                thickness,
            )
            y += line_height
        return frame