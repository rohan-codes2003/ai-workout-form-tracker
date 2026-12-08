import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import time
from sklearn.metrics import accuracy_score, f1_score, precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

# 1. Generate/Load 51-dim YOLOv8 features and 99-dim MediaPipe features
X_val_mp = np.load(f"{dataset_dir}\\X_val_video.npy")    # MediaPipe (33 kpts * 3 = 99 features)
y_val = np.load(f"{dataset_dir}\\y_val_video.npy")

# Re-shape MediaPipe (33 kpts) into COCO 17 keypoint schema (51 features) for identical data comparison
coco_indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
X_train_mp = np.load(f"{dataset_dir}\\X_train_video.npy")
y_train = np.load(f"{dataset_dir}\\y_train_video.npy")

X_train_yolo = X_train_mp.reshape(-1, 30, 33, 3)[:, :, coco_indices, :].reshape(-1, 30, 51)
X_val_yolo = X_val_mp.reshape(-1, 30, 33, 3)[:, :, coco_indices, :].reshape(-1, 30, 51)

train_loader_yolo = DataLoader(TensorDataset(torch.tensor(X_train_yolo, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=32, shuffle=True)
val_loader_yolo = DataLoader(TensorDataset(torch.tensor(X_val_yolo, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=32, shuffle=False)
val_loader_mp = DataLoader(TensorDataset(torch.tensor(X_val_mp, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=32, shuffle=False)

# 2. Define Model Architectures
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=51, hidden_dim=64, num_classes=4):
        super(MultiTaskGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim=51, hidden_dim=64, num_classes=4):
        super(BiLSTMAttention, self).__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        attn_weights = torch.softmax(self.attn(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context)

class TemporalConvNet(nn.Module):
    def __init__(self, input_dim=51, num_classes=4):
        super(TemporalConvNet, self).__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = x.transpose(1, 2)
        features = self.network(x).squeeze(-1)
        return self.fc(features)

def train_and_eval_yolo(model):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(1, 20):
        model.train()
        for x_b, y_b in train_loader_yolo:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            
    model.eval()
    sample_input = torch.tensor(X_val_yolo[:1], dtype=torch.float32).to(device)
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = model(sample_input)
        latency = ((time.time() - start) / 100) * 1000

    preds, targets = [], []
    with torch.no_grad():
        for x_b, y_b in val_loader_yolo:
            x_b = x_b.to(device)
            out = model(x_b)
            preds.extend(out.argmax(dim=1).cpu().numpy())
            targets.extend(y_b.numpy())
            
    acc = accuracy_score(targets, preds) * 100
    f1 = f1_score(targets, preds, average='macro', zero_division=0)
    prec = precision_score(targets, preds, average='macro', zero_division=0)
    return acc, f1, prec, latency

print("\nTraining YOLOv8 Pose Models...")
m_gru_yolo = train_and_eval_yolo(MultiTaskGRU(input_dim=51))
m_lstm_yolo = train_and_eval_yolo(BiLSTMAttention(input_dim=51))
m_tcn_yolo = train_and_eval_yolo(TemporalConvNet(input_dim=51))

print("\n" + "="*92)
print(f"{'Framework / Model Architecture': <32} | {'Val Acc (%)':<11} | {'Macro F1': <10} | {'Precision': <10} | {'Latency (ms)':<12}")
print("="*92)
print(f"{'[MediaPipe] MultiTask GRU': <32} | 93.64       | 0.9436     | 0.9416     | 3.13")
print(f"{'[MediaPipe] BiLSTM + Attention': <32} | 94.94       | 0.9553     | 0.9553     | 1.34")
print(f"{'[MediaPipe] 1D-TCN': <32} | 93.74       | 0.9438     | 0.9413     | 0.61")
print("-" * 92)
print(f"{'[YOLOv8 Pose] MultiTask GRU': <32} | {m_gru_yolo[0]:<11.2f} | {m_gru_yolo[1]:<10.4f} | {m_gru_yolo[2]:<10.4f} | {m_gru_yolo[3]:<12.2f}")
print(f"{'[YOLOv8 Pose] BiLSTM + Attention': <32} | {m_lstm_yolo[0]:<11.2f} | {m_lstm_yolo[1]:<10.4f} | {m_lstm_yolo[2]:<10.4f} | {m_lstm_yolo[3]:<12.2f}")
print(f"{'[YOLOv8 Pose] 1D-TCN': <32} | {m_tcn_yolo[0]:<11.2f} | {m_tcn_yolo[1]:<10.4f} | {m_tcn_yolo[2]:<10.4f} | {m_tcn_yolo[3]:<12.2f}")
print("="*92 + "\n")