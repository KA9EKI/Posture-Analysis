"""RTMPose inference wrapper for SLP-14 lying-patient keypoints."""

from __future__ import annotations

import numpy as np

from mmpose.apis import inference_topdown, init_model


class PoseEstimator:
    """Run top-down RTMPose over the full frame.

    Expected output:
        ``keypoints`` shape ``(14, 2)`` and ``scores`` shape ``(14,)`` for the
        fine-tuned SLP model. The full frame is used as the person bounding box
        because ICU bed videos commonly contain one lying patient with partial
        occlusion.
    """

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        device: str = "cuda:0",
        expected_keypoints: int = 14,
    ) -> None:
        self.expected_keypoints = expected_keypoints
        self.model = init_model(
            config_path,
            checkpoint_path,
            device=device,
        )

    def get_pose(self, frame: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return SLP keypoints and confidence scores for one frame."""

        h, w = frame.shape[:2]
        results = inference_topdown(
            self.model,
            frame,
            bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
        )

        if len(results) == 0:
            return None, None

        pred = results[0].pred_instances
        keypoints = np.asarray(pred.keypoints[0], dtype=np.float64)
        scores = np.asarray(pred.keypoint_scores[0], dtype=np.float64)

        if keypoints.shape != (self.expected_keypoints, 2):
            raise ValueError(
                f"RTMPose returned {keypoints.shape}; expected "
                f"({self.expected_keypoints}, 2) SLP keypoints."
            )
        if scores.shape != (self.expected_keypoints,):
            raise ValueError(
                f"RTMPose returned scores {scores.shape}; expected "
                f"({self.expected_keypoints},)."
            )

        return keypoints, scores
