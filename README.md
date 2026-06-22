# Posture Analysis Module for ICU Patient Monitoring

## Overview

The Posture Analysis Module is a vision-based patient movement analytics system designed for ICU monitoring. The module uses a fine-tuned RTMPose model trained on the SLP (Sleep Pose) dataset to estimate patient body keypoints and derive clinically relevant movement indicators.

Rather than simply detecting posture, the system analyzes motion patterns over time and converts pose information into meaningful behavioral and distress-related features that can be integrated into a larger ICU monitoring framework.

---

## Objectives

The module aims to:

* Detect and track patient body keypoints in real time.
* Measure overall movement intensity.
* Quantify active body participation during movement.
* Detect prolonged immobility.
* Identify restless behavior.
* Analyze rhythmic movement patterns.
* Detect seizure-like movement activity.
* Generate interpretable movement states for downstream clinical decision-making.

---

## System Architecture

```text
Video Stream
      │
      ▼
RTMPose (Fine-tuned on SLP Dataset)
      │
      ▼
Pose Keypoints (14 SLP Joints)
      │
      ▼
Pose Preprocessing
      │
      ▼
Velocity Estimation
      │
      ▼
Feature Extraction
 ├── Motion Intensity
 ├── Active Joint Score
 ├── Motion Energy
 ├── Movement Frequency
 ├── Body Stability
 ├── Immobility Duration
 ├── Rhythmicity Score
 └── Seizure Score
      │
      ▼
Movement State Classification
      │
      ▼
Visualization + CSV Logging
```

---

## Project Structure

```text
Posture Analysis/
│
├── models/
│   └── rtmpose_slp.pth
│
├── pose/
│   ├── pose_estimator.py
│   └── pose_utils.py
│
├── movement/
│   ├── velocity.py
│   ├── motion_intensity.py
│   ├── active_joint_score.py
│   ├── motion_energy.py
│   ├── body_stability.py
│   ├── immobility.py
│   ├── movement_frequency.py
│   ├── rhythmicity.py
│   ├── seizure_score.py
│   ├── feature_extractor.py
│   └── movement_state_classifier.py
│
├── visualization/
│   └── overlay.py
│
├── outputs/
│
├── logs/
│
├── configs/
│   └── config.yaml
│
├── main.py
│
└── requirements.txt
```

---

## SLP Dataset Keypoints

The model predicts 14 body joints defined by the SLP dataset:

| ID | Joint          |
| -- | -------------- |
| 0  | Head           |
| 1  | Neck           |
| 2  | Right Shoulder |
| 3  | Left Shoulder  |
| 4  | Right Elbow    |
| 5  | Left Elbow     |
| 6  | Right Wrist    |
| 7  | Left Wrist     |
| 8  | Thorax         |
| 9  | Pelvis         |
| 10 | Right Hip      |
| 11 | Left Hip       |
| 12 | Right Knee     |
| 13 | Left Knee      |

---

## Feature Extraction

### 1. Motion Intensity

Measures the overall magnitude of body movement.

Formula:

```text
Motion Intensity = Mean Joint Velocity / Scale Factor
```

Range:

```text
0 → No movement
1 → Very high movement
```

---

### 2. Active Joint Score

Measures how many body joints are actively moving.

Formula:

```text
Active Joint Score =
Number of Active Joints / Total Valid Joints
```

Range:

```text
0 → No active joints
1 → All joints active
```

---

### 3. Motion Energy

Measures movement strength.

Formula:

```text
Motion Energy = Σ(Velocity²)
```

High values indicate vigorous or potentially abnormal movement.

---

### 4. Body Stability

Measures torso stability over time.

Formula:

```text
Body Stability =
1 − Normalized Torso Variance
```

Range:

```text
1 → Stable body posture
0 → Highly unstable posture
```

---

### 5. Movement Frequency

Measures how often movement events occur.

Formula:

```text
Movement Frequency =
Movement Peaks / Time
```

Useful for identifying repetitive patient activity.

---

### 6. Immobility Duration

Tracks the duration since the last meaningful movement.

Applications:

* Sleep monitoring
* Pressure ulcer risk assessment
* Long-term inactivity monitoring

---

### 7. Rhythmicity Score

Measures periodicity of movement using FFT analysis.

Applications:

* Tremor detection
* Repetitive movement analysis
* Seizure pattern recognition

---

### 8. Seizure-Like Movement Score

Combines:

* Motion Energy
* Active Joint Score
* Rhythmicity Score

to estimate seizure-like movement behavior.

---

## Movement State Classification

The system converts continuous features into interpretable movement states.

### STILL

Patient exhibits negligible movement.

### SLEEPING

Patient remains still for an extended duration.

### MINOR_MOVEMENT

Small localized body movements.

### NORMAL_MOVEMENT

Normal repositioning or posture adjustment.

### RESTLESS

Frequent and widespread body movement.

### SEIZURE_LIKE

Sustained rhythmic high-energy movement pattern.

---

## Outputs

### Real-Time Visualization

The system overlays:

* Detected keypoints
* Skeleton connections
* Feature values
* Current movement state

onto the video stream.

---

### CSV Logging

Each processed frame is recorded with:

```text
Timestamp
Motion Intensity
Active Joint Score
Motion Energy
Body Stability
Movement Frequency
Immobility Duration
Rhythmicity
Seizure Score
Movement State
```

Logs can be used for:

* Clinical review
* Research analysis
* Model validation
* Multimodal fusion

---

## Running the Project

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run the posture analysis pipeline:

```bash
python3 main.py
```

---

## Clinical Relevance

This module forms the Pose & Action Analysis component of the larger ICU Patient Distress Monitoring System.

The generated movement features can be fused with:

* Facial expression analysis
* Respiratory monitoring
* Audio distress detection
* Vital sign streams

to create a comprehensive patient distress assessment framework.

---

## Future Improvements

* Multi-camera pose fusion
* Occlusion-aware tracking
* Blanket-covered pose estimation refinement
* Transformer-based temporal modeling
* Sleep stage estimation
* Tube-removal risk prediction
* Bed-exit detection
* Patient-specific baseline adaptation
* Multimodal fusion with audio analytics

---

## Authors

Developed by MOHD ARHAM [1024240051] as part of the ICU Patient Distress Monitoring Project.

Department of Computer Science and Engineering 
Thapar Institute of Engineering and Technology
