import torch
import torch.nn as nn

# MultiTask GRU matching saved state dict structure
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=99, hidden_dim=64, num_classes=4):
        super(MultiTaskGRU, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

device = torch.device("cpu")
model = MultiTaskGRU().to(device)

# Load retrained state dict strictly
state_dict = torch.load("multitask_gru_best.pth", map_location=device)
model.load_state_dict(state_dict, strict=True)
model.eval()

# Trace sample batch [1, 30, 99]
dummy_input = torch.randn(1, 30, 99).to(device)
traced_model = torch.jit.trace(model, dummy_input)

# Export directly using PyTorch Lite Interpreter API
traced_model._save_for_lite_interpreter("multitask_gru_mobile.ptl")

print("\n" + "="*70)
print("Successfully exported 'multitask_gru_mobile.ptl' for LiteModuleLoader!")
print("="*70 + "\n")