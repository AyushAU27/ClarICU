"""
ClarICU: Temporal Fusion Transformer (TFT) Architecture for ICU Deterioration Prediction
Implemented in PyTorch with Variable Selection Network (VSN), Gated Residual Network (GRN),
and Multi-Head Temporal Self-Attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedLinearUnit(nn.Module):
    def __init__(self, d_model):
        super(GatedLinearUnit, self).__init__()
        self.fc = nn.Linear(d_model, d_model * 2)

    def forward(self, x):
        val, gate = self.fc(x).chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        super(GatedResidualNetwork, self).__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)
        self.glu = GatedLinearUnit(d_out)
        self.norm = nn.LayerNorm(d_out)
        
        if d_in != d_out:
            self.skip = nn.Linear(d_in, d_out)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        h = self.elu(self.fc1(x))
        h = self.dropout(self.fc2(h))
        h = self.glu(h)
        return self.norm(residual + h)


class TemporalFusionTransformer(nn.Module):
    def __init__(self, input_dim=92, d_model=64, num_heads=4, num_layers=1, dropout=0.15):
        super(TemporalFusionTransformer, self).__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Initial projection of multivariate features to embedding space
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Variable selection / Feature Transformation via GRN
        self.vsn_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        
        # Temporal Encoder: Multi-Head Self-Attention over sequence hours
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)
        
        # Post-attention GRN
        self.post_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        
        # Output classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        # Project inputs
        h = self.input_proj(x) # [batch_size, seq_len, d_model]
        
        # Variable selection gating
        h = self.vsn_grn(h) # [batch_size, seq_len, d_model]
        
        # Temporal self-attention
        attn_out, attn_weights = self.attention(h, h, h)
        h = self.attn_norm(h + attn_out)
        
        # Post-attention gating
        h = self.post_grn(h)
        
        # Take the final temporal state (representing current hour after history aggregation)
        last_step = h[:, -1, :] # [batch_size, d_model]
        logits = self.classifier(last_step).squeeze(-1) # [batch_size]
        return logits
