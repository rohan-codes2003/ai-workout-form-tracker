import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import time
from sklearn.metrics import accuracy_score, f1_score, precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Validation Data
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"
X_val = np.load(f"{dataset_dir}\\X_val_video.npy")
y_val = np.load(f"{dataset_dir}\\y_val_video.npy")

val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Architectures
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=99, hidden_dim=64, num_classes=4):
        super(MultiTaskGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim=99, hidden_dim=64, num_classes=4):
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
    def __init__(self, input_dim=99, num_classes=4):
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

def evaluate(model, weight_path):
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    preds, targets = [], []
    sample_input = torch.tensor(X_val[:1], dtype=torch.float32).to(device)
    
    with torch.no_grad():
        start = time.time()
        for _ in range(100):
            _ = model(sample_input)
        latency = ((time.time() - start) / 100) * 1000

        for x_b, y_b in val_loader:
            x_b = x_b.to(device)
            out = model(x_b)
            preds.extend(out.argmax(dim=1).cpu().numpy())
            targets.extend(y_b.numpy())

    acc = accuracy_score(targets, preds) * 100
    f1 = f1_score(targets, preds, average='macro', zero_division=0)
    prec = precision_score(targets, preds, average='macro', zero_division=0)
    return acc, f1, prec, latency

print("\n" + "="*85)
print(f"{'Model Architecture':<26} | {'Val Acc (%)':<11} | {'Macro F1':<10} | {'Precision':<10} | {'Latency (ms)':<12}")
print("="*85)

m_gru = evaluate(MultiTaskGRU().to(device), "multitask_gru_best.pth")
print(f"{'MultiTask GRU (Proposed)':<26} | {m_gru[0]:<11.2f} | {m_gru[1]:<10.4f} | {m_gru[2]:<10.4f} | {m_gru[3]:<12.2f}")

m_lstm = evaluate(BiLSTMAttention().to(device), "bilstm_attention_best.pth")
print(f"{'BiLSTM + Attention':<26} | {m_lstm[0]:<11.2f} | {m_lstm[1]:<10.4f} | {m_lstm[2]:<10.4f} | {m_lstm[3]:<12.2f}")

m_tcn = evaluate(TemporalConvNet().to(device), "tcn_best.pth")
print(f"{'1D-TCN':<26} | {m_tcn[0]:<11.2f} | {m_tcn[1]:<10.4f} | {m_tcn[2]:<10.4f} | {m_tcn[3]:<12.2f}")

print("="*85 + "\n")