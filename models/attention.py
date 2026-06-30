from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, sequence):
        weights = torch.softmax(self.score(sequence), dim=1)
        context = torch.sum(weights * sequence, dim=1)
        return context, weights


class AttentionBiLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 6,
        num_classes: int = 4,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, return_attention: bool = False):
        sequence, _ = self.bilstm(x)
        context, weights = self.attention(sequence)
        logits = self.classifier(context)
        if return_attention:
            return logits, weights
        return logits
