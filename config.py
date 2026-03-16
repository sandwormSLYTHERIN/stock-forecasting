# config.py — central config for the stock forecasting project

# ── Data ──────────────────────────────────────────────────────────────────────
TICKER         = "AAPL"          # default ticker to forecast
START_DATE     = "2019-01-01"    # 5+ years of history
END_DATE       = None            # None = today

# ── PatchTST model ────────────────────────────────────────────────────────────
SEQ_LEN        = 60      # look-back window (trading days)
PRED_LEN       = 5       # forecast horizon (trading days)
PATCH_LEN      = 10      # patch size
STRIDE         = 5       # patch stride
D_MODEL        = 64      # transformer embedding dim
N_HEADS        = 4       # attention heads
N_LAYERS       = 2       # transformer encoder layers
DROPOUT        = 0.1
BATCH_SIZE     = 32
EPOCHS         = 30
LR             = 1e-4

# ── Features ──────────────────────────────────────────────────────────────────
PRICE_FEATURES = ["Close", "Open", "High", "Low", "Volume",
                  "return_1d", "return_5d", "volatility_10d",
                  "ma_10", "ma_20", "rsi_14"]
SENTIMENT_FEATURES = ["sentiment_score", "sentiment_magnitude"]
ALL_FEATURES   = PRICE_FEATURES + SENTIMENT_FEATURES

# ── FinBERT ───────────────────────────────────────────────────────────────────
FINBERT_MODEL  = "ProsusAI/finbert"
SENTIMENT_WINDOW = 3   # days of headlines to aggregate per trading day

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR       = "data"
MODEL_DIR      = "models"
PRICE_CSV      = f"{DATA_DIR}/price_data.csv"
SENTIMENT_CSV  = f"{DATA_DIR}/sentiment_data.csv"
FEATURES_CSV   = f"{DATA_DIR}/features.csv"
MODEL_PATH     = f"{MODEL_DIR}/patchtst.pt"
SCALER_PATH    = f"{MODEL_DIR}/scaler.pkl"

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST       = "0.0.0.0"
API_PORT       = 8000

# ── Streamlit ─────────────────────────────────────────────────────────────────
API_URL        = "http://localhost:8000"
