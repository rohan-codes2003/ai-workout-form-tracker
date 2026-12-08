import os
import cv2
import numpy as np
from ultralytics import YOLO

# Load pre-trained YOLOv8 Pose model
model = YOLO('yolov8n-pose.pt')

# Path to your raw video dataset folder
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

def extract_yolo_keypoints_from_video(video_path, sequence_length=30):
    cap = cv2.VideoCapture(video_path)
    frames_keypoints = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run YOLOv8 Pose inference
        results = model(frame, verbose=False)
        
        # Default empty 17 keypoints * 3 (x, y, conf) = 51 features
        kpts_flat = np.zeros(51, dtype=np.float32)
        
        if len(results) > 0 and results[0].keypoints is not None:
            # Extract detected keypoints tensor shape [1, 17, 3] or [1, 17, 2]
            kpts = results[0].keypoints.data
            if kpts is not None and len(kpts) > 0:
                # Take keypoints of the primary detected person
                person_kpts = kpts[0].cpu().numpy() # [17, 3]
                kpts_flat = person_kpts.flatten()   # Flatten to 51 values
                
        frames_keypoints.append(kpts_flat)
        
    cap.release()
    
    # Standardize or trim/pad sequence to exactly 30 frames
    if len(frames_keypoints) == 0:
        return np.zeros((sequence_length, 51), dtype=np.float32)
        
    # Interpolate/resample or slice to 30 frames
    indices = np.linspace(0, len(frames_keypoints) - 1, sequence_length, dtype=int)
    return np.array(frames_keypoints)[indices]

print("YOLOv8 Pose Keypoint Extraction Script ready.")