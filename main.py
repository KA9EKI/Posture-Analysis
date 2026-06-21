import cv2
import time

from pose.pose_estimator import PoseEstimator

from movement.velocity import VelocityCalculator
from movement.motion_intensity import MotionIntensity
from movement.active_joint_score import ActiveJointScore
from movement.motion_energy import MotionEnergy
from movement.body_stability import BodyStability
from movement.immobility import ImmobilityTracker
from movement.rhythmicity import RhythmicityDetector
from movement.seizure_score import SeizureScore
from movement.distress_score import DistressScore
from pose.pose_utils import KeypointSmoother
from movement.movement_distress import MovementDistress
from movement.mobility_level import MobilityLevel
from movement.fall_risk import FallRisk
from movement.seizure_risk import SeizureRisk

smoother = KeypointSmoother(
    window_size=5,
    alpha=0.9
)


CONFIG = "mmpose/configs/body_2d_keypoint/rtmpose/coco/rtmpose_slp.py"
CHECKPOINT = "models/rtmpose_slp.pth"

DEVICE = "cuda:0"


def main():

    # -------------------------
    # Pose Estimator
    # -------------------------

    pose = PoseEstimator(
        config_path=CONFIG,
        checkpoint_path=CHECKPOINT,
        device=DEVICE
    )

    # -------------------------
    # Feature Modules
    # -------------------------

    velocity_calc = VelocityCalculator()

    motion_intensity = MotionIntensity()

    active_joint_score = ActiveJointScore(
        threshold=20.0
    )

    motion_energy = MotionEnergy()

    body_stability = BodyStability(
        history_size=30
    )

    immobility = ImmobilityTracker(
        motion_threshold=10.0
    )

    rhythmicity = RhythmicityDetector(
        history_size=128
    )

    seizure_detector = SeizureScore()

    distress_detector = DistressScore()

    movement_distress_detector = MovementDistress()

    mobility_detector = MobilityLevel()

    fall_risk_detector = FallRisk()

    seizure_risk_detector = SeizureRisk()

    # -------------------------
    # Camera
    # -------------------------

    cap = cv2.VideoCapture('data/video.mp4')

    if not cap.isOpened():
        print("Failed to open webcam")
        return

    prev_time = time.time()

    print("Press Q to quit")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # -------------------------
        # Timing
        # -------------------------

        current_time = time.time()

        dt = current_time - prev_time

        prev_time = current_time

        # avoid divide-by-zero
        dt = max(dt, 0.001)

        # -------------------------
        # Pose Estimation
        # -------------------------

        keypoints, scores = pose.get_pose(frame)

        if keypoints is not None:

            # -------------------------
            # Velocity
            # -------------------------
            keypoints = smoother.smooth(
                keypoints
            )

            velocities = velocity_calc.compute(
                keypoints=keypoints,
                scores=scores,
                dt=dt
            )

            # -------------------------
            # Motion Features
            # -------------------------

            mi = motion_intensity.compute(
                velocities
            )

            ajs = active_joint_score.compute(
                velocities
            )

            me = motion_energy.compute(
                velocities
            )

            stability = body_stability.compute(
                keypoints
            )

            immobile_seconds = immobility.compute(
                mi
            )

            rh_score = rhythmicity.compute(
                mi
            )

            seizure_score = seizure_detector.compute(
                motion_energy=me,
                active_joint_score=ajs,
                rhythmicity=rh_score
            )

            distress_score = distress_detector.compute(
                motion_intensity=mi,
                active_joint_score=ajs,
                body_stability=stability,
                immobile_seconds=immobile_seconds,
                seizure_score=seizure_score
            )

            movement_distress = movement_distress_detector.compute(
                posture_distress_score=distress_score,
                motion_intensity=mi,
                motion_energy=me
            )

            mobility_level = mobility_detector.compute(
                active_joint_score=ajs,
                motion_energy=me,
                immobile_seconds=immobile_seconds
            )

            fall_risk = fall_risk_detector.compute(
                motion_intensity=mi,
                body_stability=stability
            )

            seizure_risk = seizure_risk_detector.compute(
                seizure_score=seizure_score,
                rhythmicity=rh_score
            )  

            pose_state = {
                "movement_distress": movement_distress,
                "mobility_level": mobility_level,
                "fall_risk": fall_risk,
                "seizure_risk": seizure_risk
            }
            # -------------------------
            # Draw Keypoints
            # -------------------------

            for (x, y), conf in zip(
                keypoints,
                scores
            ):

                if conf < 0.5:
                    continue

                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    4,
                    (0, 255, 0),
                    -1
                )

            # -------------------------
            # Overlay Metrics
            # -------------------------

            # cv2.putText(
            #     frame,
            #     f"Motion Intensity: {mi:.2f}",
            #     (20, 30),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Active Joint Score: {ajs:.2f}",
            #     (20, 60),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Motion Energy: {me:.2f}",
            #     (20, 90),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Body Stability: {stability:.3f}",
            #     (20, 120),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Immobile: {immobile_seconds:.1f}s",
            #     (20, 150),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Rhythmicity: {rh_score:.2f}",
            #     (20, 180),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Seizure Score: {seizure_score:.2f}",
            #     (20, 210),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 255),
            #     2
            # )

            # cv2.putText(
            #     frame,
            #     f"Distress Score: {distress_score:.2f}",
            #     (20, 240),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 0, 255),
            #     2
            # )

            cv2.putText(frame, f"Move Distress: {movement_distress:.2f}", (20, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            cv2.putText(frame, f"Mobility: {mobility_level:.2f}", (20, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            cv2.putText(frame, f"Fall Risk: {fall_risk:.2f}", (20, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,128,255), 2)

            cv2.putText(frame, f"Seizure Risk: {seizure_risk:.2f}", (20, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            # -------------------------
            # Terminal Output
            # -------------------------

            # print(
            #     f"MI={mi:.2f} | "
            #     f"AJS={ajs:.2f} | "
            #     f"ME={me:.2f} | "
            #     f"STAB={stability:.3f} | "
            #     f"IMM={immobile_seconds:.1f}s | "
            #     f"RH={rh_score:.2f} | "
            #     f"SEIZ={seizure_score:.2f} | "
            #     f"DIST={distress_score:.2f}"
            # )

            print(pose_state)
        
        frame = cv2.resize(frame, (1280, 720))

        cv2.imshow(
            "ICU Posture Analysis",
            frame
        )

        key = cv2.waitKey(1)

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()