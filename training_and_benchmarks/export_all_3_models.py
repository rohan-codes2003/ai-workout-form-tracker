import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

device = torch.device("cpu")
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

# 1. Load Data and reshape MediaPipe to 51 COCO keypoint features
X_train_mp = np.load(f"{dataset_dir}\\X_train_video.npy")
y_train = np.load(f"{dataset_dir}\\y_train_video.npy")

coco_indices = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
X_train_yolo = X_train_mp.reshape(-1, 30, 33, 3)[:, :, coco_indices, :].reshape(-1, 30, 51)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_yolo, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
    batch_size=32, shuffle=True
)

# 2. Define Architectures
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

# 3. Train & Export Routine
def train_and_export(model, export_name, epochs=15):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"Training {export_name}...")
    model.train()
    for epoch in range(epochs):
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            
    model.eval()
    dummy_input = torch.randn(1, 30, 51).to(device)
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model._save_for_lite_interpreter(export_name)
    print(f"-> Successfully saved '{export_name}' for Android assets!\n")

print("\n--- Training and Exporting 3 Models to Mobile Lite (.ptl) ---\n")
train_and_export(MultiTaskGRU(), "multitask_gru_yolov8_mobile.ptl")
train_and_export(BiLSTMAttention(), "bilstm_attention_yolov8_mobile.ptl")
train_and_export(TemporalConvNet(), "tcn_yolov8_mobile.ptl")
print("All 3 models exported cleanly!")