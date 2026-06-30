from __future__ import annotations

import torch
import torch.nn as nn

from .attention import TemporalAttention


class AMDConvBiLSTM(nn.Module):
    """AM-DconvBiLSTM classification network.

    Pipeline: Input -> Dilated Conv -> BN -> ReLU -> MaxPool -> BiLSTM
    -> Attention -> FC -> logits. CrossEntropyLoss applies Softmax internally.
    """

    def __init__(
        self,
        input_size: int = 6,
        num_classes: int = 4,
        conv_channels: int = 64,
        hidden_size: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dilated_conv = nn.Sequential(
            nn.Conv1d(input_size, conv_channels, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels * 2, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(conv_channels * 2),
            nn.ReLU(),
            nn.Conv1d(conv_channels * 2, conv_channels * 2, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(conv_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.bilstm = nn.LSTM(
            input_size=conv_channels * 2,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = TemporalAttention(hidden_size * 2)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, return_attention: bool = False):
        x = x.transpose(1, 2)
        x = self.dilated_conv(x)
        x = x.transpose(1, 2)
        sequence, _ = self.bilstm(x)
        context, weights = self.attention(sequence)
        logits = self.fc(context)
        if return_attention:
            return logits, weights
        return logits
