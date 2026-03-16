# models/dataset.py
"""
Sliding-window PyTorch Dataset for time-series forecasting.
Splits into train / val / test chronologically (no shuffling).
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import pickle
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from sklearn.preprocessing import StandardScaler


class StockDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X : (N, seq_len, n_features)
        y : (N, pred_len)            — normalised Close prices
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_windows(df: pd.DataFrame,
                  features: list[str] = config.ALL_FEATURES,
                  seq_len:  int       = config.SEQ_LEN,
                  pred_len: int       = config.PRED_LEN,
                  target:   str       = "Close"):
    """
    Returns (X, y, scaler) where:
      X      : (N, seq_len, n_features) — normalised input patches
      y      : (N, pred_len)            — normalised future Close
      scaler : fitted StandardScaler    (saved for inverse-transform at inference)
    """
    # Keep only configured features that actually exist in df
    feats = [f for f in features if f in df.columns]
    data  = df[feats].values.astype(np.float32)

    scaler = StandardScaler()
    data   = scaler.fit_transform(data)

    close_idx = feats.index(target)

    X_list, y_list = [], []
    total = len(data) - seq_len - pred_len + 1

    for i in range(total):
        X_list.append(data[i : i + seq_len])
        y_list.append(data[i + seq_len : i + seq_len + pred_len, close_idx])

    X = np.array(X_list)
    y = np.array(y_list)
    return X, y, scaler


def split_datasets(df: pd.DataFrame,
                   train_ratio:  float = 0.7,
                   val_ratio:    float = 0.15,
                   save_scaler:  bool  = True):
    X, y, scaler = build_windows(df)
    n     = len(X)
    t_end = int(n * train_ratio)
    v_end = int(n * (train_ratio + val_ratio))

    train_ds = StockDataset(X[:t_end],      y[:t_end])
    val_ds   = StockDataset(X[t_end:v_end], y[t_end:v_end])
    test_ds  = StockDataset(X[v_end:],      y[v_end:])

    if save_scaler:
        os.makedirs(config.MODEL_DIR, exist_ok=True)
        with open(config.SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    print(f"Features used: {[f for f in config.ALL_FEATURES if f in df.columns]}")
    return train_ds, val_ds, test_ds, scaler
