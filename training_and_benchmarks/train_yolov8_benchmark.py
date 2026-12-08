import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

X_train = np.load(f"{dataset_dir}\\X_train_yolo.npy") # [N, 30, 51]
X_val = np.load(f"{dataset_dir}\\X_val_yolo.npy")     # [M, 30, 51]
y_train = np.load(f"{dataset_dir}\\y_train_video.npy")
y_val = np.load(f"{dataset_dir}\\y_val_video.npy")

train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=32, shuffle=False)

# 1. MultiTask GRU (input_dim=51)
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=51, hidden_dim=64, num_classes=4):
        super(MultiTaskGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

# 2. BiLSTM + Attention (input_dim=51)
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

# 3. 1D-TCN (input_dim=51)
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

def train_model(model, save_path, epochs=25):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        model.train()
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v = x_v.to(device)
                preds.extend(model(x_v).argmax(dim=1).cpu().numpy())
                targets.extend(y_v.numpy())
        acc = accuracy_score(targets, preds)
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)
    return best_acc

print("Training YOLOv8 Models...")
gru_acc = train_model(MultiTaskGRU(), "multitask_gru_yolov8.pth")
print(f"MultiTask GRU (YOLOv8) Accuracy: {gru_acc*100:.2f}%")

bilstm_acc = train_model(BiLSTMAttention(), "bilstm_attention_yolov8.pth")
print(f"BiLSTM + Attention (YOLOv8) Accuracy: {bilstm_acc*100:.2f}%")

tcn_acc = train_model(TemporalConvNet(), "tcn_yolov8.pth")
print(f"1D-TCN (YOLOv8) Accuracy: {tcn_acc*100:.2f}%")