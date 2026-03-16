# models/patchtst.py
"""
Minimal PatchTST implementation.

Reference: Nie et al. (2023) "A Time Series is Worth 64 Words:
Long-term Forecasting with Transformers"

Architecture:
  1. Slice each input channel into overlapping patches
  2. Linear patch embedding → positional encoding
  3. Transformer encoder (multi-head self-attention)
  4. Flatten + linear head → pred_len output

Channel-independence: each feature is processed independently
and their outputs are averaged for the final Close prediction.
"""

import math
import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config


class PatchEmbedding(nn.Module):
    def __init__(self, patch_len: int, stride: int, d_model: int, dropout: float):
        super().__init__()
        self.patch_len = patch_len
        self.stride    = stride
        self.proj      = nn.Linear(patch_len, d_model)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, seq_len, 1) — squeeze to (B, seq_len) before unfold
        x = x.squeeze(-1)                          # (B, seq_len)
        patches = x.unfold(dimension=1,
                            size=self.patch_len,
                            step=self.stride)      # (B, n_patches, patch_len)
        out = self.proj(patches)                   # (B, n_patches, d_model)
        return self.dropout(out)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class PatchTST(nn.Module):
    """
    Channel-independent PatchTST.

    Args:
        n_features : number of input features (channels)
        seq_len    : look-back window length
        pred_len   : forecast horizon
        patch_len  : length of each patch
        stride     : stride between patches
        d_model    : transformer embedding dimension
        n_heads    : number of attention heads
        n_layers   : number of transformer encoder layers
        dropout    : dropout rate
    """

    def __init__(self,
                 n_features: int,
                 seq_len:    int   = config.SEQ_LEN,
                 pred_len:   int   = config.PRED_LEN,
                 patch_len:  int   = config.PATCH_LEN,
                 stride:     int   = config.STRIDE,
                 d_model:    int   = config.D_MODEL,
                 n_heads:    int   = config.N_HEADS,
                 n_layers:   int   = config.N_LAYERS,
                 dropout:    float = config.DROPOUT):
        super().__init__()
        self.n_features = n_features
        self.pred_len   = pred_len

        n_patches = (seq_len - patch_len) // stride + 1

        # One patch embedder shared across channels
        self.patch_embed = PatchEmbedding(patch_len, stride, d_model, dropout)
        self.pos_enc     = PositionalEncoding(d_model, max_len=n_patches + 1,
                                              dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
            norm_first=True                        # pre-norm (more stable)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Head: flatten all patches of all channels → pred_len
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(n_features * n_patches * d_model, pred_len)
        )

    def forward(self, x):
        # x: (B, seq_len, n_features)
        B, T, C = x.shape
        channel_outs = []

        for c in range(C):
            xc  = x[:, :, c].unsqueeze(-1)   # (B, T, 1)
            emb = self.patch_embed(xc)        # (B, n_patches, d_model)
            emb = self.pos_enc(emb)           # (B, n_patches, d_model)
            enc = self.encoder(emb)           # (B, n_patches, d_model)
            channel_outs.append(enc)

        # Concatenate along last dim then flatten
        out = torch.cat(channel_outs, dim=2)  # (B, n_patches, C * d_model)
        out = out.reshape(B, -1)              # (B, n_patches * C * d_model)

        return self.head(out)                 # (B, pred_len)


if __name__ == "__main__":
    # Quick shape check
    n_feat  = len(config.ALL_FEATURES)
    model   = PatchTST(n_features=n_feat)
    dummy   = torch.randn(4, config.SEQ_LEN, n_feat)
    out     = model(dummy)
    print(f"Input : {dummy.shape}")
    print(f"Output: {out.shape}  (expected: [4, {config.PRED_LEN}])")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_params:,}")