import torch
import torch.nn as nn
import torch.nn.functional as F

from exercise_state_prediction.models.modules.sinusioidal_positional_encoding import SinusoidalPositionalEncoding


class TemporalSelfAttention(nn.Module):
    """
    Temporal self-attention over (N, C, T) with frame-confidence awareness.

    - Q, K, V come from the same base h via different learned projections (MultiheadAttention).
    - frame_conf only gates K/V, so low-conf frames contribute less as context
      but can still query neighbors.
    - Optional diagonal bias so low-conf frames are encouraged to look outward.
    """
    def __init__(self, d_model, n_heads: int, dropout: float, dim_ff: int, max_len: int,
                 use_conf_gate=False, diag_bias=False):
        super().__init__()
        self.use_conf_gate = use_conf_gate
        self.diag_bias = diag_bias

        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,    # (N,T,C)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, frame_conf=None, key_padding_mask=None):
        """
        x: (N, C, T)  float
        frame_conf: (N, T) in [0,1], optional
        key_padding_mask: (N, T) bool; True for padded positions, optional
        returns:
          y: (N, C, T)
          attn_weights: (N, num_heads, T, T)
        """
        N, C, T = x.shape
        # 1) add positional encoding (on (N,C,T))
        x_pe = self.pos_enc(x)  # (N,C,T)
        # 2) switch to (N,T,C) for MHA
        x_in = x_pe.transpose(1, 2)
        h = self.norm1(x_in)         # LayerNorm over channels

        # Base for Q, K, V
        q_base = h                   # (N,T,C)
        kv_base = h

        # Confidence gate on K,V only
        if self.use_conf_gate and frame_conf is not None:
            # conf in [0,1], shape (N,T)
            alpha = frame_conf.clamp(0.0, 1.0).unsqueeze(-1)   # (N,T,1)
            kv_base = kv_base * alpha                          # low-conf frames contribute less

        # Optional diagonal bias: encourage low-conf frames to rely on neighbors
        attn_mask = None
        if self.diag_bias and frame_conf is not None:
            # build a (N,T,T) bias, then fold into mha via additive mask
            # MultiheadAttention only takes (T,T) or (N*num_heads,T,T) masks,
            # so a simple trick: create a per-batch (T,T) mask by aggregating.
            # Here we'll do a simple global bias for all batches with the mean conf:
            mean_conf = frame_conf.mean(dim=0)           # (T,)
            # penalty stronger when conf is low:
            penalty = (1.0 - mean_conf) * 2.0            # tune 2.0 as you like
            # attn_mask: (T,T); subtract penalty on diagonal
            mask = torch.zeros(T, T, device=x.device)
            mask.fill_diagonal_(-penalty.to(x.device))
            attn_mask = mask

        attn_out, attn_weights = self.mha(
            query=q_base,    # Q = q_base @ W_q
            key=kv_base,     # K = kv_base @ W_k
            value=kv_base,   # V = kv_base @ W_v
            key_padding_mask=key_padding_mask,   # (N,T) bool or None
            attn_mask=attn_mask,                 # (T,T) or None
        )  # attn_out: (N,T,C)

        x_sa = x_in + self.dropout(attn_out)   # residual
        x_ff = x_sa + self.dropout(self.ff(self.norm2(x_sa)))
        y = x_ff.transpose(1, 2).contiguous()   # back to (N,C,T)
        return y, attn_weights