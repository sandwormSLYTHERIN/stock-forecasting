# 📈 Multimodal Stock Forecasting

> **PatchTST + FinBERT · PyTorch · FastAPI · Streamlit**
>
> Forecast short-term stock prices by fusing price/volume time-series with FinBERT-derived news sentiment, served through a REST API and an interactive dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Quickstart](#quickstart)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Baselines & Evaluation](#baselines--evaluation)
- [API Reference](#api-reference)
- [Dashboard](#dashboard)
- [Configuration](#configuration)
- [Requirements](#requirements)

---

## Overview

This project builds a **multimodal stock price forecasting system** that combines:

- **5+ years of OHLCV price data** fetched via `yfinance`
- **FinBERT sentiment scores** derived from financial news headlines
- A **PatchTST transformer model** that treats each feature as an independent channel of patches
- Evaluation against **ARIMA** and **Linear Regression** baselines, measuring MAPE with and without sentiment signals
- A **FastAPI backend** exposing forecast endpoints with feature contribution breakdowns
- A **Streamlit dashboard** displaying forecast intervals, sentiment history, and feature importance

---

## Project Structure

```
stock_forecast/
├── data/
│   ├── data_loader.py       # yfinance download + technical features
│   ├── sentiment.py         # FinBERT scoring of headlines → daily scores
│   ├── headlines.csv        # (optional) your news headlines input
│   ├── price_data.csv       # auto-generated
│   ├── sentiment_data.csv   # auto-generated
│   └── features.csv         # merged feature dataset
├── models/
│   ├── patchtst.py          # PatchTST architecture (PyTorch)
│   ├── dataset.py           # sliding-window dataset + train/val/test split
│   ├── train.py             # training loop + baseline comparison
│   ├── patchtst.pt          # saved model weights (after training)
│   ├── scaler.pkl           # fitted StandardScaler
│   └── results.json         # MAPE scores for all models
├── app/
│   ├── api.py               # FastAPI backend
│   └── dashboard.py         # Streamlit dashboard
├── config.py                # all hyperparameters and paths
├── main.py                  # unified entry point
├── requirements.txt
└── README.md
```

---

## How It Works

```
1. yfinance          →  OHLCV + technical features (RSI, MA, returns, volatility)
2. FinBERT           →  headline sentiment_score + sentiment_magnitude per day
3. Feature fusion    →  13 features per trading day joined on date
4. PatchTST          →  60-day look-back window → 5-day price forecast
5. FastAPI           →  /predict endpoint with forecast intervals + feature weights
6. Streamlit         →  interactive dashboard with charts
```

### Sentiment pipeline

If you have news headlines, place them in `data/headlines.csv` with columns `Date, headline`. The `sentiment.py` script runs FinBERT over each headline, aggregates scores to a daily `sentiment_score` (= P(positive) − P(negative)) and `sentiment_magnitude` (= 1 − P(neutral)), then applies a 3-day rolling mean to smooth noise.

If no headlines file is found, a synthetic random-walk sentiment signal is used so the pipeline still runs end-to-end.

---

## Quickstart

```bash
# 1. Clone and install
git clone <repo_url>
cd stock_forecast
pip install -r requirements.txt

# 2. (Optional) Add your headlines
#    data/headlines.csv  with columns: Date, headline

# 3. Train the model (downloads data automatically)
python main.py train

# 4. Start the API
python main.py api
# → http://localhost:8000/docs

# 5. Launch the dashboard (new terminal)
python main.py dashboard
# → http://localhost:8501
```

Or run everything in sequence:

```bash
python main.py all
```

---

## Features

### Price & Technical (11 features)

| Feature | Description |
|---|---|
| `Close`, `Open`, `High`, `Low` | Raw OHLC prices |
| `Volume` | Daily trading volume |
| `return_1d` | 1-day log return |
| `return_5d` | 5-day log return |
| `volatility_10d` | 10-day rolling std of returns |
| `ma_10` | 10-day moving average |
| `ma_20` | 20-day moving average |
| `rsi_14` | 14-day Relative Strength Index |

### Sentiment (2 features)

| Feature | Description |
|---|---|
| `sentiment_score` | P(positive) − P(negative) ∈ [−1, +1] |
| `sentiment_magnitude` | 1 − P(neutral) ∈ [0, 1] — how opinionated the day's news was |

---

## Model Architecture

### PatchTST (channel-independent)

```
Input: (B, 60, 13)   ← batch × seq_len × features

For each feature channel independently:
  └─ Patch slicing  (patch_len=10, stride=5) → 11 patches
  └─ Linear patch embedding → (B, 11, 64)
  └─ Positional encoding
  └─ Transformer Encoder (2 layers, 4 heads, d_model=64)
  └─ Output: (B, 11, 64)

Concatenate all channel outputs → (B, 11 × 13 × 64)
Linear head → (B, 5)   ← 5-day forecast
```

Key design choices:
- **Channel-independence** — each feature is processed by its own patch sequence, preventing cross-feature attention from creating spurious correlations
- **Pre-norm** Transformer layers for training stability
- **Huber loss** for robustness against price spike outliers
- **Cosine annealing** LR schedule + early stopping (patience=5)

---

## Baselines & Evaluation

All models are evaluated on a held-out chronological test set using **MAPE (Mean Absolute Percentage Error)** computed on buyers only (non-zero prices).

| Model | Features | MAPE |
|---|---|---|
| ARIMA(2,1,2) | Close price only | — |
| Linear Regression | Price + sentiment | — |
| PatchTST | Price only | — |
| PatchTST | **Price + sentiment** | — |

*(MAPE values are populated in `models/results.json` after training)*

The sentiment gain column (`sentiment_gain_pct` in `results.json`) quantifies the MAPE reduction from adding FinBERT sentiment over price-only inputs.

---

## API Reference

Start the server: `python main.py api` → `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

### `GET /`
Health check.
```json
{"status": "ok", "model_loaded": true}
```

### `GET /metadata`
Returns model config and test MAPE results.

### `POST /predict`
```json
{
  "ticker":  "AAPL",
  "horizon": 5
}
```
Response:
```json
{
  "ticker": "AAPL",
  "last_close": 213.45,
  "forecast": [
    {"day": 1, "predicted": 214.20, "lower": 210.10, "upper": 218.30},
    ...
  ],
  "feature_weights": {
    "Close": 0.142,
    "sentiment_score": 0.089,
    ...
  },
  "mape_test": 2.34
}
```

`feature_weights` are computed via **input gradient importance** — the mean absolute gradient of the model output with respect to each input feature, normalised to sum to 1.

### `GET /history/{ticker}?days=120`
Returns recent price and sentiment history for the dashboard.

---

## Dashboard

Start with: `streamlit run app/dashboard.py`

Panels:
- **Price history + forecast** — 120-day historical Close with 5-day ahead forecast and ±1.5σ confidence interval
- **Sentiment bar chart** — daily sentiment scores (green = positive, red = negative)
- **Feature contribution chart** — top-10 input gradient importances for the latest prediction
- **Sidebar metrics** — model info, MAPE comparison across all models

---

## Configuration

All settings are in `config.py`:

```python
TICKER      = "AAPL"     # default stock ticker
SEQ_LEN     = 60         # look-back window (trading days)
PRED_LEN    = 5          # forecast horizon
PATCH_LEN   = 10         # patch size for PatchTST
D_MODEL     = 64         # transformer hidden dim
N_HEADS     = 4          # attention heads
N_LAYERS    = 2          # transformer depth
EPOCHS      = 30         # max training epochs
LR          = 1e-4       # learning rate
```

---

## Requirements

```
yfinance        # price data
torch           # PatchTST model
transformers    # FinBERT
scikit-learn    # baselines + scaler
statsmodels     # ARIMA
fastapi         # REST API
uvicorn         # ASGI server
streamlit       # dashboard
plotly          # charts
```

Install: `pip install -r requirements.txt`

> **Note:** FinBERT (`ProsusAI/finbert`) will be downloaded from Hugging Face on first run (~440 MB). An internet connection is required for the initial download and for yfinance data fetches.
