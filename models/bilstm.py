import torch
import torch.nn as nn
from collections import Counter
import torch.nn.functional as F


class BiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(BiLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # *2 because of bidirectional

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        # Concatenate the hidden state from both directions
        h_n = torch.cat((h_n[0, :, :], h_n[1, :, :]), dim=1)
        out = self.fc(h_n)
        return out


class BiLSTMMultiModel(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes):
        super(BiLSTMMultiModel, self).__init__()
        self.layers = nn.ModuleList()
        self.num_layers = len(hidden_sizes)

        # Create each LSTM layer
        for i in range(self.num_layers):
            layer_input_size = input_size if i == 0 else hidden_sizes[i - 1] * 2
            layer = nn.LSTM(layer_input_size, hidden_sizes[i], batch_first=True, bidirectional=True)
            self.layers.append(layer)

        # Fully connected layer
        self.fc = nn.Linear(sum(hidden_sizes) * 2, num_classes)

    def forward(self, x):
        # Pass input through all LSTM layers
        for i in range(self.num_layers):
            _, (h_n, _) = self.layers[i](x)
            if i == 0:
                connected_h_n = h_n
            else:
                connected_h_n = torch.cat((connected_h_n, h_n), dim=2)

        # Concatenate the final hidden state from all layers and both directions
        h_n = torch.cat((connected_h_n[0, :, :], connected_h_n[1, :, :]), dim=1)

        # Pass through the fully connected layer
        out = self.fc(h_n)
        return out


class MajorityBiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MajorityBiLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_n = torch.cat((h_n[0, :, :], h_n[1, :, :]), dim=1)
        out = self.fc(h_n)

        # Apply softmax and get the most likely class for each output in the sequence
        probabilities = F.softmax(out, dim=1)
        _, predicted_classes = torch.max(probabilities, dim=1)

        # Perform majority vote for each sample in the batch
        batch_majority_vote = torch.zeros(predicted_classes.size(0), dtype=torch.long)
        for i in range(predicted_classes.size(0)):
            vote_counts = Counter(predicted_classes[i].tolist())
            majority_class, _ = vote_counts.most_common(1)[0]
            batch_majority_vote[i] = majority_class

        return batch_majority_vote
