"""
ClarICU: PyTorch LSTM Sequence Model for ICU Sepsis Prediction
"""
import torch
import torch.nn as nn

class SepsisLSTM(nn.Module):
    def __init__(self, input_dim=92, hidden_dim=64, num_layers=2, dropout=0.2):
        super(SepsisLSTM, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        lstm_out, _ = self.lstm(x)
        # Use the representation of the last time-step
        last_step = lstm_out[:, -1, :]
        logits = self.fc(last_step).squeeze(-1)
        return logits
