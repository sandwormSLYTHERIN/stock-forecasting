# models/train.py
"""
Trains PatchTST and evaluates against ARIMA and Linear Regression baselines.
Prints MAPE comparison: price-only vs price+sentiment.
"""

import os, sys, pickle, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from data.data_loader import load_features
from models.dataset import split_datasets, build_windows, StockDataset
from models.patchtst import PatchTST


# ── Helpers ───────────────────────────────────────────────────────────────────

def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def inverse_close(arr: np.ndarray, scaler, feature_names: list[str]) -> np.ndarray:
    close_idx = feature_names.index("Close")
    dummy     = np.zeros((arr.size, len(feature_names)))
    dummy[:, close_idx] = arr.ravel()
    inv = scaler.inverse_transform(dummy)
    return inv[:, close_idx].reshape(arr.shape)


# ── ARIMA baseline ────────────────────────────────────────────────────────────

def arima_baseline(train_close: np.ndarray,
                   test_close:  np.ndarray,
                   pred_len:    int = config.PRED_LEN) -> np.ndarray:
    history = list(train_close)
    preds   = []
    for i in range(0, len(test_close) - pred_len + 1, pred_len):
        try:
            model = ARIMA(history[-252:], order=(2, 1, 2))
            fit   = model.fit()
            fc    = fit.forecast(steps=pred_len)
        except Exception:
            fc = np.array([history[-1]] * pred_len)
        preds.extend(fc.tolist())
        history.extend(test_close[i : i + pred_len].tolist())

    n = (len(test_close) - pred_len + 1) * pred_len
    return np.array(preds[:n])


# ── Linear Regression baseline ───────────────────────────────────────────────

def lr_baseline(X_train, y_train, X_test, y_test, scaler, feature_names):
    lr = LinearRegression()
    lr.fit(X_train.reshape(len(X_train), -1), y_train[:, 0])
    y_pred = lr.predict(X_test.reshape(len(X_test), -1))
    y_pred_full = np.stack([y_pred] * y_test.shape[1], axis=1)

    y_true_inv = inverse_close(y_test,      scaler, feature_names)
    y_pred_inv = inverse_close(y_pred_full, scaler, feature_names)
    return mape(y_true_inv.ravel(), y_pred_inv.ravel()), lr


# ── PatchTST training ─────────────────────────────────────────────────────────

def train_patchtst(train_ds, val_ds, n_features: int,
                   epochs:    int = config.EPOCHS,
                   save_path: str = config.MODEL_PATH) -> PatchTST:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model     = PatchTST(n_features=n_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss()

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE)

    best_val_loss = float("inf")
    patience, patience_count = 5, 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                val_loss += criterion(model(X), y).item()

        scheduler.step()
        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs}  "
                  f"train_loss={avg_train:.4f}  val_loss={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss  = avg_val
            patience_count = 0
            os.makedirs(config.MODEL_DIR, exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model


# ── Evaluate PatchTST ─────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_patchtst(model, test_ds, scaler, feature_names, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)

    y_true_list, y_pred_list = [], []
    for X, y in loader:
        X = X.to(device)
        y_true_list.append(y.numpy())
        y_pred_list.append(model(X).cpu().numpy())

    y_true = np.vstack(y_true_list)
    y_pred = np.vstack(y_pred_list)

    y_true_inv = inverse_close(y_true, scaler, feature_names)
    y_pred_inv = inverse_close(y_pred, scaler, feature_names)
    return mape(y_true_inv.ravel(), y_pred_inv.ravel()), y_true_inv, y_pred_inv


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Multimodal Stock Forecasting — Training Pipeline")
    print("=" * 60)

    # ── Full feature set (price + sentiment) ──────────────────────────────────
    df        = load_features()
    feat_cols = [f for f in config.ALL_FEATURES if f in df.columns]
    print(f"\nFeatures ({len(feat_cols)}): {feat_cols}")

    train_ds, val_ds, test_ds, scaler = split_datasets(df)
    X_all, y_all, _ = build_windows(df)

    n_train = len(train_ds)
    n_val   = len(val_ds)
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_test,  y_test  = X_all[n_train + n_val:], y_all[n_train + n_val:]

    # ── Price-only dataset (ablation) ─────────────────────────────────────────
    price_feats = [f for f in config.PRICE_FEATURES if f in df.columns]
    df_price    = df[price_feats]
    train_p, val_p, test_p, scaler_p = split_datasets(df_price,
                                                   save_scaler=False)

    # ── Baselines ─────────────────────────────────────────────────────────────
    close_series   = df["Close"].values
    n_test         = len(test_ds)
    train_close    = close_series[:-(n_test + len(val_ds))]
    test_close_raw = close_series[-(n_test + config.PRED_LEN):]

    print("\n── Baselines ──────────────────────────────────────────")
    arima_preds    = arima_baseline(train_close, test_close_raw)
    n_arima        = min(len(arima_preds), len(test_close_raw) - config.PRED_LEN)
    arima_mape_val = mape(test_close_raw[:n_arima], arima_preds[:n_arima])
    print(f"ARIMA(2,1,2)       MAPE: {arima_mape_val:.2f}%")

    lr_mape_price, _ = lr_baseline(X_train, y_train, X_test, y_test,
                                   scaler, feat_cols)
    print(f"Linear Regression  MAPE: {lr_mape_price:.2f}%  (price+sentiment features)")

    # ── Train PatchTST price-only (saved separately — not the API model) ──────
    print("\n── Training PatchTST (price-only) ─────────────────────")
    price_model_path = f"{config.MODEL_DIR}/patchtst_price.pt"
    model_price = train_patchtst(train_p, val_p, n_features=len(price_feats),
                                 save_path=price_model_path)
    mape_price, _, _ = evaluate_patchtst(model_price, test_p, scaler_p, price_feats)

    # ── Train PatchTST full (price + sentiment) — this is the API model ───────
    print("\n── Training PatchTST (price + sentiment) ───────────────")
    model_full = train_patchtst(train_ds, val_ds, n_features=len(feat_cols),
                                save_path=config.MODEL_PATH)
    mape_full, y_true_inv, y_pred_inv = evaluate_patchtst(
        model_full, test_ds, scaler, feat_cols)

    # ── Results table ─────────────────────────────────────────────────────────
    results = {
        "ARIMA":                      round(arima_mape_val, 2),
        "Linear Regression":          round(lr_mape_price,  2),
        "PatchTST (price-only)":      round(mape_price,     2),
        "PatchTST (price+sentiment)": round(mape_full,      2),
        "sentiment_gain_pct":         round(mape_price - mape_full, 2),
    }

    print("\n" + "=" * 60)
    print("  MAPE Results")
    print("=" * 60)
    for k, v in results.items():
        print(f"  {k:<35}: {v:.2f}%")
    print(f"\n  Sentiment gain: {results['sentiment_gain_pct']:+.2f}% MAPE reduction")

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    with open(f"{config.MODEL_DIR}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Model saved   → {config.MODEL_PATH}  (full, 13 features — used by API)")
    print(f"✅ Model saved   → {price_model_path}  (price-only, 11 features — ablation)")
    print(f"✅ Results saved → {config.MODEL_DIR}/results.json")
    return results


def _maybe_enable_synthetic():
    if "--synthetic" in sys.argv:
        from data.data_loader import use_synthetic
        use_synthetic()
        print("🔧 Synthetic mode: reading data/synthetic_prices.csv\n")


if __name__ == "__main__":
    _maybe_enable_synthetic()
    main()