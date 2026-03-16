# data/generate_synthetic.py
"""
Generates a fully synthetic dataset for testing the pipeline without
any internet connection or real API calls.

Produces:
  data/synthetic_prices.csv   — fake OHLCV (5 years, daily)
  data/headlines.csv          — fake financial headlines with dates

Run:
  python data/generate_synthetic.py
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import date

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config

# ── Config ────────────────────────────────────────────────────────────────────
SEED       = 42
START_DATE = config.START_DATE
TICKER     = config.TICKER

BULL_HEADLINES = [
    "{t} beats earnings expectations, raises guidance",
    "{t} reports record quarterly revenue",
    "Analysts upgrade {t} to strong buy",
    "{t} announces share buyback program worth $5B",
    "{t} expands into new markets, stock surges",
    "{t} partners with major tech firm on AI initiative",
    "Strong demand drives {t} profit margins higher",
    "{t} CEO signals optimism about next fiscal year",
    "{t} product launch exceeds analyst expectations",
    "Institutional investors increase {t} holdings",
]

BEAR_HEADLINES = [
    "{t} misses quarterly earnings, stock falls",
    "Analysts downgrade {t} amid market concerns",
    "{t} faces regulatory scrutiny over data practices",
    "{t} cuts full-year guidance on supply chain issues",
    "{t} announces layoffs amid restructuring efforts",
    "Rising costs pressure {t} profit margins",
    "{t} faces increased competition in core market",
    "Short sellers target {t} over accounting questions",
    "{t} CFO resigns, board launches internal review",
    "Weak consumer demand hits {t} revenue outlook",
]

NEUTRAL_HEADLINES = [
    "{t} to present at upcoming investor conference",
    "{t} files annual 10-K report with SEC",
    "{t} announces dividend payment date",
    "Market watchers await {t} earnings next week",
    "{t} appoints new independent board member",
    "{t} updates corporate sustainability report",
    "Analysts maintain hold rating on {t}",
    "{t} acquires small startup for undisclosed amount",
    "{t} opens new regional office in Asia-Pacific",
    "{t} reaffirms full-year guidance range",
]


def generate_price_data(start: str = START_DATE,
                        ticker: str = TICKER,
                        seed:   int = SEED) -> pd.DataFrame:
    """
    Simulates realistic OHLCV using geometric Brownian motion with:
    - Mild upward drift (bull market bias)
    - Clustered volatility (GARCH-like)
    - Volume correlated with price moves
    """
    rng        = np.random.default_rng(seed)
    dates      = pd.bdate_range(start=start, end=str(date.today()))
    n          = len(dates)

    # GBM parameters
    mu         = 0.0003     # daily drift (~7.5% annual)
    sigma_base = 0.012      # base daily volatility

    # Clustered volatility: GARCH(1,1)-like
    vol        = np.zeros(n)
    vol[0]     = sigma_base
    alpha, beta = 0.08, 0.88
    shock      = rng.standard_normal(n)
    for i in range(1, n):
        vol[i] = np.sqrt(alpha * (vol[i-1] * shock[i-1])**2 +
                         beta  * vol[i-1]**2 +
                         (1 - alpha - beta) * sigma_base**2)

    returns    = mu + vol * shock
    close      = np.zeros(n)
    close[0]   = 150.0
    for i in range(1, n):
        close[i] = close[i-1] * np.exp(returns[i])

    # OHLC from close
    intraday_range = vol * close * rng.uniform(0.8, 1.4, n)
    high  = close + intraday_range * rng.uniform(0.3, 0.7, n)
    low   = close - intraday_range * rng.uniform(0.3, 0.7, n)
    open_ = low   + (high - low)   * rng.uniform(0.2, 0.8, n)
    low   = np.minimum(low, np.minimum(open_, close))
    high  = np.maximum(high, np.maximum(open_, close))

    # Volume: higher on volatile days
    base_vol   = 50_000_000
    volume     = (base_vol * (1 + 5 * np.abs(returns) / sigma_base) *
                  rng.uniform(0.7, 1.3, n)).astype(int)

    df = pd.DataFrame({
        "Date":   dates,
        "Open":   open_.round(2),
        "High":   high.round(2),
        "Low":    low.round(2),
        "Close":  close.round(2),
        "Volume": volume,
    }).set_index("Date")

    os.makedirs(config.DATA_DIR, exist_ok=True)
    out = f"{config.DATA_DIR}/synthetic_prices.csv"
    df.to_csv(out)
    print(f"✅ Price data  → {out}  ({len(df)} trading days, "
          f"${df['Close'].iloc[0]:.0f} → ${df['Close'].iloc[-1]:.0f})")
    return df


def generate_headlines(price_df: pd.DataFrame,
                       ticker: str = TICKER,
                       n_per_day:  int = 3,
                       seed:       int = SEED) -> pd.DataFrame:
    """
    Generates 1–3 headlines per trading day.
    Sentiment bias is weakly correlated with the day's price return
    so FinBERT scores will carry a small predictive signal.
    """
    rng     = np.random.default_rng(seed + 1)
    records = []

    returns = price_df["Close"].pct_change().fillna(0)

    for date_idx, (dt, row) in enumerate(price_df.iterrows()):
        ret        = returns.iloc[date_idx]
        # Bias toward bull/bear/neutral based on return magnitude
        if ret > 0.015:
            pool = BULL_HEADLINES * 3 + NEUTRAL_HEADLINES
        elif ret < -0.015:
            pool = BEAR_HEADLINES * 3 + NEUTRAL_HEADLINES
        else:
            pool = BULL_HEADLINES + BEAR_HEADLINES + NEUTRAL_HEADLINES * 2

        k = rng.integers(1, n_per_day + 1)
        chosen = rng.choice(pool, size=k, replace=False)
        for h in chosen:
            records.append({
                "Date":     dt.strftime("%Y-%m-%d"),
                "headline": h.format(t=ticker),
            })

    df = pd.DataFrame(records)
    os.makedirs(config.DATA_DIR, exist_ok=True)
    out = f"{config.DATA_DIR}/headlines.csv"
    df.to_csv(out, index=False)
    print(f"✅ Headlines   → {out}  ({len(df)} headlines over "
          f"{df['Date'].nunique()} trading days)")
    return df


def patch_data_loader_for_synthetic():
    """
    Monkey-patches yfinance in data_loader so it reads
    synthetic_prices.csv instead of hitting the network.
    Call this before load_features() in tests / offline runs.
    """
    import data.data_loader as dl
    import pandas as pd

    def _offline_download(ticker, start=None, end=None, **kwargs):
        path = f"{config.DATA_DIR}/synthetic_prices.csv"
        df   = pd.read_csv(path, index_col="Date", parse_dates=True)
        return df[["Open", "High", "Low", "Close", "Volume"]]

    dl.yf.download = _offline_download   # type: ignore
    print("ℹ  yfinance patched to read synthetic_prices.csv")


if __name__ == "__main__":
    print("Generating synthetic dataset …\n")
    price_df = generate_price_data()
    headlines_df = generate_headlines(price_df)

    print(f"\nPrice stats:")
    print(f"  Days    : {len(price_df)}")
    print(f"  Close   : ${price_df['Close'].min():.2f} – ${price_df['Close'].max():.2f}")
    print(f"  Avg vol : {price_df['Volume'].mean():,.0f}")

    print(f"\nHeadline stats:")
    print(f"  Total   : {len(headlines_df)}")
    bull = headlines_df["headline"].str.contains(
        "beats|record|upgrade|buyback|surges|optimism|exceeds|increase", case=False
    ).sum()
    bear = headlines_df["headline"].str.contains(
        "misses|downgrade|scrutiny|cuts|layoffs|pressure|competition|short|resigns|weak",
        case=False
    ).sum()
    print(f"  Bull    : {bull}  Bear: {bear}  Neutral: {len(headlines_df)-bull-bear}")

    print("\n✅ Done. Run the pipeline with:")
    print("   python main.py train")
