import torch
import torch.nn as nn


class CNNRNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(CNNRNNModel, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Flatten()
        )
        self.rnn = nn.LSTM(64, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.unsqueeze(0)  # Add batch dimension
        _, (h_n, _) = self.rnn(x)
        out = self.fc(h_n[-1])
        return out


if __name__ == "__main__":
    model = CNNRNNModel(input_size=features, hidden_size=50, num_classes=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
