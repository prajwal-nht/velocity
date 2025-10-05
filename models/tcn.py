import torch
import torch.nn as nn


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=0):
        super(CausalConv1d, self).__init__()
        self.padding = (kernel_size - 1) * dilation + padding
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=self.padding, dilation=dilation)

    def forward(self, x):
        x = self.conv1d(x)
        return x[:, :, :-self.padding] if self.padding > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = CausalConv1d(n_inputs, n_outputs, kernel_size, stride=stride, dilation=dilation, padding=padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = CausalConv1d(n_outputs, n_outputs, kernel_size, stride=stride, dilation=dilation, padding=padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.conv1d.weight.data.normal_(0, 0.01)
        self.conv2.conv1d.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.dropout1(self.relu1(self.conv1(x)))
        out = self.dropout2(self.relu2(self.conv2(out)))
        res = x if self.downsample is None else self.downsample(x)
        # Ensure that 'res' and 'out' have the same size
        # Trim 'out' to match the size of 'res' if necessary
        if out.size(2) != res.size(2):
            out = out[:, :, :res.size(2)]

        return self.relu(out + res)


class TCN(nn.Module):
    def __init__(self, input_size, output_size, num_channels, kernel_size=2, dropout=0.2):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        x = x.transpose(1, 2)  # Swap batch and channel dimensions
        y = self.network(x)

        # Apply linear layer to each time step
        y = self.linear(y.transpose(1, 2))

        # No need to reshape y, it should already be [batch_size, sequence_length, output_size]
        return y

# class TCN(nn.Module):
#     def __init__(self, input_size, output_size, window_size, num_channels, kernel_size=2, dropout=0.2):
#         super(TCN, self).__init__()
#         layers = []
#         num_levels = len(num_channels)
#         for i in range(num_levels):
#             dilation_size = 2 ** i
#             in_channels = input_size if i == 0 else num_channels[i - 1]
#             out_channels = num_channels[i]
#             layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
#                                      padding=(kernel_size - 1) * dilation_size, dropout=dropout)]
#
#         self.network = nn.Sequential(*layers)
#         self.linear = nn.Linear(num_channels[-1], window_size, output_size)
#
#     def forward(self, x):
#         x = x.transpose(1, 2)  # Swap batch and channel dimensions
#         y = self.network(x)
#         return self.linear(y)

# if __name__ == "__main__":
#     # Example usage
#     model = TCN(input_size=34*4+10, output_size=4, num_channels=[25, 50, 100])
#     criterion = nn.CrossEntropyLoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
