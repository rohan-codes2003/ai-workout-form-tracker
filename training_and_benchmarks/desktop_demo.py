import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from collections import deque

# --- 1. Define Model Architecture ---
class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, input_size=99, hidden_size=64, num_classes=4, num_layers=2):
        super(BiLSTMAttentionClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc_exercise = nn.Linear(hidden_size * 2, num_classes)
        self.fc_form = nn.Linear(hidden_size * 2, 2)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(weights * lstm_out, dim=1)
        return self.fc_exercise(context), self.fc_form(context)

# --- 2. Load Model ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = BiLSTMAttentionClassifier().to(device)

try:
    model.load_state_dict(torch.load('bilstm_attention_best.pth', map_location=device))
    model.eval()
    print("Loaded BiLSTM + Attention Model successfully.")
except:
    try:
        model.load_state_dict(torch.load('multitask_gru_best.pth', map_location=device))
        model.eval()
        print("Loaded GRU Model successfully.")
    except:
        model = None
        print("Running in fallback mode.")

class_labels = ["Barbell Biceps Curl", "Hammer Curl", "Push-up", "Shoulder Press"]

# --- 3. Initialize MediaPipe Pose ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.2, min_tracking_confidence=0.2)

sequence_length = 30
frame_queue = deque(maxlen=sequence_length)

# Track reps and movement stage for each of the 4 exercises independently
rep_counts = {label: 0 for label in class_labels}
exercise_states = {label: False for label in class_labels}

form_message = "Good Form"
is_form_correct = True
predicted_exercise = "Barbell Biceps Curl"

def calculate_angle(p1, p2, p3):
    a = np.array([p1.x, p1.y])
    b = np.array([p2.x, p2.y])
    c = np.array([p3.x, p3.y])
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def preprocess_lighting(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

cap = cv2.VideoCapture(0)
print("Running 4-Exercise Demo... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    processed_frame = preprocess_lighting(frame)
    image_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    
    results = pose.process(image_rgb)
    
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
        )
        
        landmarks = results.pose_landmarks.landmark
        
        features99 = np.zeros(99, dtype=np.float32)
        for i, lm in enumerate(landmarks[:33]):
            features99[i * 3]     = lm.x
            features99[i * 3 + 1] = lm.y
            features99[i * 3 + 2] = lm.z
            
        frame_queue.append(features99)
        
        # Run Sequence Model Inference across all 4 classes
        if len(frame_queue) >= 5 and model is not None:
            current_seq = list(frame_queue)
            while len(current_seq) < sequence_length:
                current_seq.insert(0, current_seq[0])
                
            input_tensor = torch.tensor(np.array(current_seq), dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                ex_logits, _ = model(input_tensor)
                pred_idx = torch.argmax(ex_logits, dim=1).item()
                predicted_exercise = class_labels[pred_idx]
        
        # Key Upper-Body Landmarks
        l_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        l_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        l_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        
        # --- Multi-Exercise Kinematic Counting Logic ---
        current_active = predicted_exercise
        
        if "Curl" in current_active:
            angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            if angle < 50.0 and not exercise_states[current_active]:
                exercise_states[current_active] = True
            elif angle > 150.0 and exercise_states[current_active]:
                rep_counts[current_active] += 1
                exercise_states[current_active] = False
                
            if l_shoulder.y > l_elbow.y:
                form_message = "Warning: Elbow Flaring"
                is_form_correct = False
            else:
                form_message = "Good Form"
                is_form_correct = True
                
        elif "Push-up" in current_active:
            angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            if angle < 90.0 and not exercise_states["Push-up"]:
                exercise_states["Push-up"] = True
            elif angle > 160.0 and exercise_states["Push-up"]:
                rep_counts["Push-up"] += 1
                exercise_states["Push-up"] = False
            form_message = "Good Form"
            is_form_correct = True
            
        elif "Shoulder Press" in current_active:
            if l_wrist.y > l_shoulder.y and not exercise_states["Shoulder Press"]:
                exercise_states["Shoulder Press"] = True
            elif l_wrist.y < l_shoulder.y - 0.15 and exercise_states["Shoulder Press"]:
                rep_counts["Shoulder Press"] += 1
                exercise_states["Shoulder Press"] = False
            form_message = "Good Form"
            is_form_correct = True
    else:
        form_message = "Show Upper Body"
        is_form_correct = False

    current_reps = rep_counts.get(predicted_exercise, 0)

    # --- Render Desktop HUD Overlay ---
    cv2.rectangle(frame, (20, 20), (540, 190), (0, 0, 0), -1)
    cv2.rectangle(frame, (20, 20), (540, 190), (0, 255, 0) if is_form_correct else (0, 0, 255), 2)
    
    cv2.putText(frame, f"MODEL: {predicted_exercise}", (35, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"REPS ({predicted_exercise[:12]}): {current_reps}", (35, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    form_color = (0, 255, 0) if is_form_correct else (0, 0, 255)
    cv2.putText(frame, f"FORM: {form_message}", (35, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, form_color, 2)

    cv2.imshow('AI Fitness Tracker - Laptop HUD Demo', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()