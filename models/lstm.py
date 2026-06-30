from __future__ import annotations

import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 6,
        num_classes: int = 4,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.classifier(h[-1])
