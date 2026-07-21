"""Run raw-feature calibration over a folder of videos."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from calibration.raw_feature_logger import RawFeatureLogger, RawFeatureRecord
from config import ICUPostureConfig, load_config
from movement.feature_extractor import MovementFeatureExtractor
from movement.movement_state_classifier import MovementStateClassifier
from movement.types import PatientState, PoseFrame, VelocityFrame
from movement.velocity import VelocityCalculator
from pose.pose_estimator import PoseEstimator
from pose.pose_utils import KeypointPreprocessor


@dataclass(frozen=True)
class CalibrationInputs:
    """Paths and settings used by the calibration runner."""

    videos: Path
    config: Path = Path("config/config.yaml")
    output: Path = Path("raw_features.csv")
    device: str | None = None


def _video_timing(
    cap: cv2.VideoCapture,
    frame_index: int,
    config: ICUPostureConfig,
) -> tuple[float, float]:
    """Return ``(timestamp, dt)`` using the same timing policy as runtime."""

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = config.runtime.fallback_fps

    if config.runtime.use_video_fps:
        return frame_index / fps, 1.0 / fps

    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if frame_index == 0:
        return timestamp, 1.0 / fps
    previous = max((frame_index - 1) / fps, 0.0)
    return timestamp, max(timestamp - previous, 1.0 / fps)


def _valid_velocity_values(velocity_frame: VelocityFrame) -> np.ndarray:
    finite = np.isfinite(velocity_frame.velocities)
    return velocity_frame.velocities[velocity_frame.valid_mask & finite]


def _raw_record(
    video_name: str,
    frame_index: int,
    pose_frame: PoseFrame,
    velocity_frame: VelocityFrame,
    pose_variance: float,
    state: PatientState,
    previous_state: PatientState | None,
    active_velocity_px_s: float,
) -> RawFeatureRecord:
    values = _valid_velocity_values(velocity_frame)
    if values.size == 0:
        avg_velocity = 0.0
        max_velocity = 0.0
        median_velocity = 0.0
        motion_energy = 0.0
        active_joint_count = 0
    else:
        avg_velocity = float(np.mean(values))
        max_velocity = float(np.max(values))
        median_velocity = float(np.median(values))
        motion_energy = float(np.mean(np.square(values)))
        active_joint_count = int(np.sum(values >= active_velocity_px_s))

    valid_scores = pose_frame.scores[pose_frame.valid_mask & np.isfinite(pose_frame.scores)]
    confidence = float(np.mean(valid_scores)) if valid_scores.size else 0.0
    movement_transition = int(previous_state is not None and state != previous_state)

    return RawFeatureRecord(
        video=video_name,
        frame=frame_index,
        timestamp=float(pose_frame.timestamp),
        avg_velocity=avg_velocity,
        max_velocity=max_velocity,
        median_velocity=median_velocity,
        active_joint_count=active_joint_count,
        motion_energy=motion_energy,
        pose_variance=float(pose_variance),
        movement_transition=movement_transition,
        confidence=confidence,
        valid_keypoints=int(np.sum(pose_frame.valid_mask)),
    )


def _process_video(
    video_path: Path,
    config: ICUPostureConfig,
    pose: PoseEstimator,
    logger: RawFeatureLogger,
) -> int:
    preprocessor = KeypointPreprocessor(config.pose, config.filtering)
    velocity = VelocityCalculator(config.velocity)
    extractor = MovementFeatureExtractor(
        feature_config=config.features,
        velocity_config=config.velocity,
        pose_config=config.pose,
    )
    classifier = MovementStateClassifier(config.state_classifier)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open calibration video: {video_path}")

    frame_index = 0
    records = 0
    previous_state: PatientState | None = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp, dt = _video_timing(cap, frame_index, config)
        keypoints, scores = pose.get_pose(frame)
        if keypoints is not None and scores is not None:
            pose_frame = preprocessor.process(keypoints, scores, dt, timestamp)
            if pose_frame is not None:
                velocity_frame = velocity.compute(pose_frame=pose_frame)
                if not isinstance(velocity_frame, VelocityFrame):
                    raise TypeError("VelocityCalculator returned legacy velocity output.")

                movement_features = extractor.compute(pose_frame, velocity_frame)
                state = classifier.classify(movement_features)
                record = _raw_record(
                    video_name=video_path.name,
                    frame_index=frame_index,
                    pose_frame=pose_frame,
                    velocity_frame=velocity_frame,
                    pose_variance=extractor.body_stability.get_variance(),
                    state=state,
                    previous_state=previous_state,
                    active_velocity_px_s=config.velocity.active_velocity_px_s,
                )
                logger.write(record)
                previous_state = state
                records += 1

        frame_index += 1

    cap.release()
    return records


def iter_videos(path: str | Path) -> list[Path]:
    """Return all mp4 videos from a calibration video directory."""

    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"Calibration video folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"--videos must point to a directory: {folder}")
    return sorted(folder.glob("*.mp4"))


def run_calibration(inputs: CalibrationInputs) -> Path:
    """Run the posture pipeline on videos and write raw calibration features."""

    config = load_config(inputs.config)
    device = inputs.device or config.runtime.device
    pose = PoseEstimator(
        config_path=config.paths.pose_config,
        checkpoint_path=config.paths.checkpoint,
        device=device,
        expected_keypoints=config.pose.expected_keypoints,
    )

    videos = iter_videos(inputs.videos)
    if not videos:
        raise RuntimeError(f"No mp4 videos found in {inputs.videos}")

    total_records = 0
    with RawFeatureLogger(inputs.output) as logger:
        for video_path in videos:
            print(f"Processing {video_path.name}...")
            count = _process_video(video_path, config, pose, logger)
            total_records += count
            print(f"  wrote {count} raw feature records")

    print(f"Calibration complete: wrote {total_records} records to {inputs.output}")
    return inputs.output


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Collect raw feature distributions from calibration videos."
    )
    parser.add_argument("--videos", required=True, help="Folder containing mp4 videos.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default="raw_features.csv")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()
    run_calibration(
        CalibrationInputs(
            videos=Path(args.videos),
            config=Path(args.config),
            output=Path(args.output),
            device=args.device,
        )
    )


if __name__ == "__main__":
    main()
