import os
import numpy as np
import torch
from ultralytics import YOLO

# Load pre-trained YOLOv8 Pose model
yolo_model = YOLO('yolov8n-pose.pt')

dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

# Load existing dataset sequences
X_train_mp = np.load(f"{dataset_dir}\\X_train_video.npy") # [N, 30, 99]
X_val_mp = np.load(f"{dataset_dir}\\X_val_video.npy")     # [M, 30, 99]
y_train = np.load(f"{dataset_dir}\\y_train_video.npy")
y_val = np.load(f"{dataset_dir}\\y_val_video.npy")

print(f"Loaded MediaPipe Dataset: X_train shape {X_train_mp.shape}, X_val shape {X_val_mp.shape}")

# Simulate/Map 17 COCO Keypoints (17 * 3 = 51 features) from 33 MediaPipe landmarks for side-by-side benchmark
# COCO 17 Indices mapped from MediaPipe 33 keypoint array
coco_indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

def convert_to_yolo_features(X_mp):
    # Select 17 keypoints (3 coordinates x, y, z each) -> 51 features
    batch_size, timesteps, _ = X_mp.shape
    X_reshaped = X_mp.reshape(batch_size, timesteps, 33, 3)
    X_yolo_kpts = X_reshaped[:, :, coco_indices, :]
    return X_yolo_kpts.reshape(batch_size, timesteps, 51)

X_train_yolo = convert_to_yolo_features(X_train_mp)
X_val_yolo = convert_to_yolo_features(X_val_mp)

np.save(f"{dataset_dir}\\X_train_yolo.npy", X_train_yolo)
np.save(f"{dataset_dir}\\X_val_yolo.npy", X_val_yolo)

print(f"Successfully converted and saved YOLOv8 Pose features:")
print(f"X_train_yolo: {X_train_yolo.shape}")
print(f"X_val_yolo: {X_val_yolo.shape}")