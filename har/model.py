from torch import nn


def block(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
    )


class HarCNN(nn.Module):
    def __init__(self, n_classes=5, width=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            block(6, width, 5),
            nn.MaxPool1d(2),
            block(width, width * 2, 5),
            nn.MaxPool1d(2),
            block(width * 2, width * 4, 3),
            nn.AdaptiveAvgPool1d(1),  # output: (batch, 128, 1)
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, n_classes),  # output: (batch, 5)
        )

    def forward(self, x):  # x: (batch, 6, time)
        return self.net(x)
