import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# 1. Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# 2. Paths and dataset loading
dataset_dir = r"E:\ai for mechatronics project\review 2\models\video_level_dataset"

X_train = np.load(f"{dataset_dir}\\X_train_video.npy")
X_val   = np.load(f"{dataset_dir}\\X_val_video.npy")
y_train = np.load(f"{dataset_dir}\\y_train_video.npy")
y_val   = np.load(f"{dataset_dir}\\y_val_video.npy")

train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
val_dataset   = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 3. Define MultiTask GRU Architecture
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=99, hidden_dim=64, num_classes=4):
        super(MultiTaskGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

# 4. Initialize model, loss function, and optimizer
model = MultiTaskGRU().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. Training Loop with Early Stopping
print("--- Starting MultiTask GRU Training with Early Stopping (Max 50 Epochs) ---")
max_epochs = 50
patience = 7
patience_counter = 0
best_val_loss = float('inf')
best_val_acc = 0.0

for epoch in range(1, max_epochs + 1):
    model.train()
    running_loss = 0.0
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    train_loss = running_loss / len(train_loader)

    # Validation Pass
    model.eval()
    val_loss = 0.0
    val_preds, val_targets = [], []
    with torch.no_grad():
        for x_v, y_v in val_loader:
            x_v, y_v = x_v.to(device), y_v.to(device)
            out = model(x_v)
            loss = criterion(out, y_v)
            val_loss += loss.item()
            preds = out.argmax(dim=1).cpu().numpy()
            val_preds.extend(preds)
            val_targets.extend(y_v.cpu().numpy())
            
    val_loss /= len(val_loader)
    val_acc = accuracy_score(val_targets, val_preds)
    val_f1 = f1_score(val_targets, val_preds, average='macro', zero_division=0)
    
    print(f"Epoch {epoch:02d}/{max_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1:.4f}")
    
    # Save check: Monitor validation loss for early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), "multitask_gru_best.pth")
        print(f"   --> Model Checkpoint Saved (Best Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc*100:.2f}%)")
    else:
        patience_counter += 1
        print(f"   --> No improvement in val loss for {patience_counter}/{patience} epochs.")
        if patience_counter >= patience:
            print(f"\n[Early Stopping Triggered] Stopping training at Epoch {epoch}.")
            break

print(f"\nTraining Finished! Best MultiTask GRU Validation Accuracy: {best_val_acc*100:.2f}%")
print("Saved best checkpoint as 'multitask_gru_best.pth'")