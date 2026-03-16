# app/api.py
"""
FastAPI backend.

Endpoints:
  GET  /                  health check
  GET  /metadata          model info + training results
  POST /predict           forecast next N days for a ticker
  GET  /history/{ticker}  recent price history for the dashboard
"""

import os, sys, pickle, json
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config
from data.data_loader import load_features, use_synthetic
from models.patchtst import PatchTST
from models.dataset import build_windows

use_synthetic()   # always read from synthetic_prices.csv

app    = FastAPI(title="Stock Forecast API", version="1.0.0")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model + scaler once at startup ───────────────────────────────────────
_model: Optional[PatchTST]    = None
_scaler                       = None
_feature_names: list[str]     = []


def _load_artifacts():
    global _model, _scaler, _feature_names
    if not os.path.exists(config.MODEL_PATH):
        return False
    if not os.path.exists(config.SCALER_PATH):
        return False

    with open(config.SCALER_PATH, "rb") as f:
        _scaler = pickle.load(f)

    n_features = _scaler.n_features_in_
    _model = PatchTST(n_features=n_features).to(device)
    _model.load_state_dict(torch.load(config.MODEL_PATH, map_location=device))
    _model.eval()
    return True


@app.on_event("startup")
def startup():
    ok = _load_artifacts()
    if ok:
        print(f"✅ Model loaded from {config.MODEL_PATH}")
    else:
        print("⚠  No trained model found. Run models/train.py first.")


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    ticker:   str = config.TICKER
    horizon:  int = config.PRED_LEN


class ForecastDay(BaseModel):
    day:        int
    predicted:  float
    lower:      float
    upper:      float


class PredictResponse(BaseModel):
    ticker:          str
    last_close:      float
    forecast:        list[ForecastDay]
    feature_weights: dict[str, float]
    mape_test:       Optional[float]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _inverse_close(arr: np.ndarray) -> np.ndarray:
    close_idx = _feature_names.index("Close")
    dummy     = np.zeros((arr.size, len(_feature_names)))
    dummy[:, close_idx] = arr.ravel()
    inv = _scaler.inverse_transform(dummy)
    return inv[:, close_idx].reshape(arr.shape)


@torch.no_grad()
def _input_gradient_importance(x_tensor: torch.Tensor) -> dict[str, float]:
    x = x_tensor.clone().requires_grad_(True)
    out = _model(x)
    out.sum().backward()
    importance = x.grad.abs().mean(dim=(0, 1)).numpy()
    importance = importance / (importance.sum() + 1e-9)
    return {f: round(float(importance[i]), 4)
            for i, f in enumerate(_feature_names)}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/metadata")
def metadata():
    results = {}
    results_path = f"{config.MODEL_DIR}/results.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
    return {
        "ticker":      config.TICKER,
        "seq_len":     config.SEQ_LEN,
        "pred_len":    config.PRED_LEN,
        "features":    config.ALL_FEATURES,
        "model_ready": _model is not None,
        "results":     results,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global _feature_names

    if _model is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run training first.")

    try:
        df = load_features(req.ticker)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    feat_cols      = [f for f in config.ALL_FEATURES if f in df.columns]
    _feature_names = feat_cols

    if len(df) < config.SEQ_LEN:
        raise HTTPException(status_code=400,
                            detail=f"Not enough data for {req.ticker}. "
                                   f"Need {config.SEQ_LEN} rows, got {len(df)}.")

    data   = df[feat_cols].values[-config.SEQ_LEN:].astype(np.float32)
    normed = _scaler.transform(data)
    x      = torch.tensor(normed[np.newaxis], dtype=torch.float32).to(device)

    with torch.enable_grad():
        importance = _input_gradient_importance(x.to("cpu").clone())

    with torch.no_grad():
        pred_normed = _model(x).cpu().numpy()[0]

    pred_prices = _inverse_close(pred_normed)
    last_close  = float(df["Close"].iloc[-1])
    std         = float(df["Close"].pct_change().dropna().tail(30).std() * last_close)

    forecast = [
        ForecastDay(
            day=i + 1,
            predicted=round(float(p), 2),
            lower=round(float(p) - 1.5 * std, 2),
            upper=round(float(p) + 1.5 * std, 2),
        )
        for i, p in enumerate(pred_prices)
    ]

    mape_test    = None
    results_path = f"{config.MODEL_DIR}/results.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            r = json.load(f)
        mape_test = r.get("PatchTST (price+sentiment)")

    return PredictResponse(
        ticker=req.ticker,
        last_close=last_close,
        forecast=forecast,
        feature_weights=importance,
        mape_test=mape_test,
    )


@app.get("/history/{ticker}")
def history(ticker: str, days: int = 120):
    try:
        df = load_features(ticker)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    df_tail = df.tail(days).reset_index()
    return {
        "ticker":    ticker,
        "dates":     df_tail["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "close":     df_tail["Close"].round(2).tolist(),
        "sentiment": df_tail.get("sentiment_score",
                                  pd.Series([0.0] * len(df_tail))).round(3).tolist(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host=config.API_HOST,
                port=config.API_PORT, reload=True)