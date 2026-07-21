
"""ICU Posture Analysis Module entrypoint.

Pipeline:
    RTMPose -> KeypointPreprocessor -> VelocityCalculator ->
    MovementFeatureExtractor -> MovementStateClassifier -> logging/overlay.

The module is designed for SLP-14 lying-patient keypoints, where occlusion,
blankets, sleep, and immobility are normal operating conditions.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
import threading
import cv2
import requests

from config import ICUPostureConfig, load_config
from logs.session_logger import SessionLogger
from movement.feature_extractor import MovementFeatureExtractor
from movement.movement_state_classifier import MovementStateClassifier
from movement.types import MovementFeatures, PatientState, PoseFrame
from movement.velocity import VelocityCalculator
from pose.pose_estimator import PoseEstimator
from pose.pose_utils import KeypointPreprocessor
from visualization.overlay import ICUOverlay

print("\n  PATIENT SELECTION — POSTURE ANALYSIS")
print("  1. P001 — Vivaan Gupta (Bed 01)")
print("  2. P002 — Aarav Sharma (Bed 02)")
entry = input("Select patient (1/2, default 1): ").strip()
PATIENT_ID = "P002" if entry == "2" else "P001"
print(f"  >>> Monitoring: {PATIENT_ID} <<<\n")

BACKEND_URL = f"http://172.20.10.2:8000/api/pose/{PATIENT_ID}"
STREAM_URL  = "http://172.20.10.2:8000/api/stream/pose"


def send_to_backend(posture_features):
    try:
        requests.post(
            BACKEND_URL,
            json=posture_features,
            timeout=1,
        )
    except Exception as e:
        print(f"[Backend Error] {e}")

def send_frame_to_backend(frame):
    def worker():
        try:
            _, buffer = cv2.imencode(".jpg", frame)

            requests.post(
                STREAM_URL,
                files={
                    "frame": ("frame.jpg", buffer.tobytes(), "image/jpeg")
                },
                timeout=0.2,
            )

        except Exception:
            pass

    threading.Thread(target=worker, daemon=True).start()


def _video_timing(
    cap: cv2.VideoCapture,
    frame_index: int,
    config: ICUPostureConfig,
) -> tuple[float, float]:
    """Return ``(timestamp, dt)`` from video metadata with safe fallback."""

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = config.runtime.fallback_fps

    if config.runtime.use_video_fps:
        timestamp = frame_index / fps
        dt = 1.0 / fps
        return timestamp, dt

    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if frame_index == 0:
        return timestamp, 1.0 / fps
    previous = max((frame_index - 1) / fps, 0.0)
    return timestamp, max(timestamp - previous, 1.0 / fps)


def _draw_and_show(
    frame,
    overlay: ICUOverlay,
    pose_frame: PoseFrame | None,
    features: MovementFeatures | None,
    state: PatientState | None,
    config: ICUPostureConfig,
) -> None:
    annotated = overlay.draw(
        frame,
        pose_frame,
        features,
        state,
    )

    annotated = cv2.resize(
        annotated,
        (
            config.runtime.display_width,
            config.runtime.display_height,
        )
    )

    send_frame_to_backend(annotated)

    cv2.imshow(
        "ICU Posture Analysis",
        annotated,
    )


def run(config: ICUPostureConfig) -> Path:
    """Run posture analysis and return the CSV session log path."""

    pose = PoseEstimator(
        config_path=config.paths.pose_config,
        checkpoint_path=config.paths.checkpoint,
        device=config.runtime.device,
        expected_keypoints=config.pose.expected_keypoints,
    )
    preprocessor = KeypointPreprocessor(config.pose, config.filtering)
    velocity = VelocityCalculator(config.velocity)
    features = MovementFeatureExtractor(
        feature_config=config.features,
        velocity_config=config.velocity,
        pose_config=config.pose,
    )
    classifier = MovementStateClassifier(config.state_classifier)
    overlay = ICUOverlay(config.visualization)

    cap = cv2.VideoCapture(config.paths.video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {config.paths.video_source}")

    frame_index = 0
    with SessionLogger(config.paths.session_log_dir) as logger:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp, dt = _video_timing(cap, frame_index, config)
            keypoints, scores = pose.get_pose(frame)

            pose_frame: PoseFrame | None = None
            movement_features: MovementFeatures | None = None
            state: PatientState | None = None

            if keypoints is not None and scores is not None:
                pose_frame = preprocessor.process(keypoints, scores, dt, timestamp)
                if pose_frame is not None:
                    velocity_frame = velocity.compute(pose_frame=pose_frame)
                    movement_features = features.compute(pose_frame, velocity_frame)
                    timestamp_unix = time.time()
                    posture_features = {
                        "timestamp_unix": timestamp_unix,
                        "patient_id": PATIENT_ID,
                        "motion_intensity": movement_features.motion_intensity,
                        "active_joint_score": movement_features.active_joint_score,
                        "motion_energy": movement_features.motion_energy,
                        "movement_frequency": movement_features.movement_frequency,
                        "rhythmicity": movement_features.rhythmicity,
                        "body_stability": movement_features.body_stability,
                        "immobility_duration": movement_features.immobility_duration_s,
                        "seizure_like_score": movement_features.seizure_like_score,
                        "confidence": 1.0,
                    }
                    send_to_backend(posture_features)
                    state = classifier.classify(movement_features)
                    logger.write(timestamp,dt, movement_features, state)

            _draw_and_show(frame, overlay, pose_frame, movement_features, state, config)
            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        log_path = logger.path

    cap.release()
    cv2.destroyAllWindows()
    return log_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Run ICU posture analysis.")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML configuration.",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional video source override.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional MMPose device override, such as cpu or cuda:0.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    config = load_config(args.config)
    if args.video is not None or args.device is not None:
        config = ICUPostureConfig(
            paths=type(config.paths)(
                **{
                    **config.paths.__dict__,
                    "video_source": args.video or config.paths.video_source,
                }
            ),
            runtime=type(config.runtime)(
                **{
                    **config.runtime.__dict__,
                    "device": args.device or config.runtime.device,
                }
            ),
            pose=config.pose,
            filtering=config.filtering,
            velocity=config.velocity,
            features=config.features,
            state_classifier=config.state_classifier,
            calibration=config.calibration,
            visualization=config.visualization,
        )


    log_path = run(config)
    print(f"Session log saved to {log_path}")


if __name__ == "__main__":
    main()