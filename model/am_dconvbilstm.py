import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, x):
        weights = torch.softmax(self.score(x), dim=1)
        return torch.sum(weights * x, dim=1), weights


class AMDConvBiLSTMRegressor(nn.Module):
    """CNN + BiLSTM + attention regressor for hip angle prediction."""

    def __init__(
        self,
        input_size: int = 6,
        output_size: int = 2,
        conv_channels: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_size, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(conv_channels, conv_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels * 2),
            nn.ReLU(),
        )
        self.bilstm = nn.LSTM(
            input_size=conv_channels * 2,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(lstm_hidden * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )

    def forward(self, x, return_attention: bool = False):
        x = x.transpose(1, 2)
        x = self.features(x)
        x = x.transpose(1, 2)
        x, _ = self.bilstm(x)
        context, weights = self.attention(x)
        y = self.head(context)
        if return_attention:
            return y, weights
        return y
