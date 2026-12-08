# Real-Time AI Workout & Form Tracker (On-Device Android)

An end-to-end computer vision and temporal deep learning system that performs real-time exercise classification, kinematic repetition counting, and live form evaluation directly on an Android smartphone with zero cloud latency.

## System Architecture

1. **Pose Extraction:** MediaPipe Pose Landmarker extracts 33 body keypoints per frame via CameraX at 30 FPS.
2. **Spatial Normalization:** Keypoints are centered at the hip midpoint and scaled by shoulder width to ensure invariance to camera distance and user height.
3. **Temporal Classification:** A rolling 30-frame buffer feeds a causal **Multi-Task GRU** exported to **PyTorch Lite (`.ptl`)**, classifying four exercises in real time:
   - Barbell Biceps Curl
   - Hammer Curl
   - Push-up
   - Shoulder Press
4. **Kinematic Engine & HUD:** `KinematicsEngine.kt` tracks joint-angle inflection points for repetition counting and evaluates angular velocity and alignment to display live form status (`Good Form`, `Neutral`, or specific form warnings) on a custom `OverlayView` HUD.

## Model Benchmarks (30-Frame Sequences)

| Model Architecture | Pose Backbone | Accuracy | Inference Latency | Streaming Suitability |
| :--- | :--- | :---: | :---: | :--- |
| **BiLSTM + Attention** | MediaPipe Pose | **94.94%** | — | Offline / Full-window only |
| **1D-TCN** | MediaPipe Pose | — | **0.61 ms** | Causal streaming |
| **Multi-Task GRU (Deployed)** | MediaPipe Pose | Causal | Real-time (30 FPS) | **Deployed on Android (`.ptl`)** |

*Note: MediaPipe Pose consistently outperformed YOLOv8-Pose across all three temporal architectures on normalized keypoint sequences.*

## Repository Structure

```text
ai-workout-form-tracker/
├── android_app/                # Kotlin Android Studio project (CameraX + MediaPipe + PyTorch Lite)
└── training_and_benchmarks/    # Python model training, YOLOv8 vs. MediaPipe benchmarks, and .ptl export scripts
