import numpy as np

from mmpose.apis import init_model, inference_topdown


class PoseEstimator:

    def __init__(
        self,
        config_path,
        checkpoint_path,
        device='cuda:0'
    ):

        self.model = init_model(
            config_path,
            checkpoint_path,
            device=device
        )

    def get_pose(self, frame):

        h, w = frame.shape[:2]

        results = inference_topdown(
            self.model,
            frame,
            bboxes=np.array([[0, 0, w, h]])
        )

        if len(results) == 0:
            return None, None

        pred = results[0].pred_instances

        keypoints = pred.keypoints[0]
        scores = pred.keypoint_scores[0]

        return keypoints, scores