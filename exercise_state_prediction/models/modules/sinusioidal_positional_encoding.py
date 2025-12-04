import math
import torch
import torch.nn as nn

class SinusoidalPositionalEncoding(nn.Module):
    """
    Standard Transformer-style sinusoidal positional encoding for 1D sequences.

    Expects input shape (N, C, T).
    Adds a (1, C, T) positional tensor on the time dimension.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Create (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Register as buffer: not a parameter, but moves with the module
        self.register_buffer('pe', pe)  # (max_len, d_model)

    def forward(self, x):
        """
        x: (N, C, T)
        """
        N, C, T = x.shape
        if T > self.pe.size(0):
            raise ValueError(f"Sequence length {T} > max_len {self.pe.size(0)}")
        # (T, C) -> (1, C, T)
        pe_t = self.pe[:T].transpose(0, 1).unsqueeze(0)   # (1, C, T)
        return x + pe_t