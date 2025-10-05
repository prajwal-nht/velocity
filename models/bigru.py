import torch
import torch.nn as nn


class BiGRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(BiGRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # *2 because of bidirectional

    def forward(self, x):
        _, h_n = self.gru(x)
        # Concatenate the hidden state from both directions
        h_n = torch.cat((h_n[0, :, :], h_n[1, :, :]), dim=1)
        out = self.fc(h_n)
        return out


# Define the BiGRU Model with improvements
class ImprovedBiGRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_layers=2, dropout_rate=0.5):
        super(ImprovedBiGRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                          batch_first=True, bidirectional=True, dropout=dropout_rate)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        _, h_n = self.gru(x)
        h_n = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        h_n = self.dropout(h_n)
        out = self.fc(h_n)
        return out
