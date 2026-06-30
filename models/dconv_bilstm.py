from __future__ import annotations

import torch
import torch.nn as nn


class DConvBiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 6,
        num_classes: int = 4,
        conv_channels: int = 64,
        hidden_size: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dconv = nn.Sequential(
            nn.Conv1d(input_size, conv_channels, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.bilstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.dconv(x)
        x = x.transpose(1, 2)
        _, (h, _) = self.bilstm(x)
        return self.classifier(torch.cat([h[-2], h[-1]], dim=1))
