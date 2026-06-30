import torch.nn as nn

class LSTMClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=6,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            4
        )

    def forward(self,x):

        _,(h,_) = self.lstm(x)

        return self.fc(h[-1])