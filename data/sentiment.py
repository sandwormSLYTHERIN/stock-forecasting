# data/sentiment.py
"""
Scores a CSV of news headlines with FinBERT and saves daily aggregated
sentiment scores to data/sentiment_data.csv.

Input CSV format expected at data/headlines.csv:
    Date, headline
    2024-01-02, Apple beats Q4 earnings expectations
    ...

If no headlines CSV is present, a synthetic one is generated for demo purposes.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import config

LABELS = ["positive", "negative", "neutral"]


def load_finbert():
    print(f"Loading FinBERT: {config.FINBERT_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
    model     = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def score_headlines(headlines: list[str],
                    tokenizer, model,
                    batch_size: int = 16) -> np.ndarray:
    """
    Returns array of shape (N, 3): [P(positive), P(negative), P(neutral)]
    for each headline.
    """
    all_probs = []
    for i in range(0, len(headlines), batch_size):
        batch  = headlines[i : i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
        logits = model(**inputs).logits
        probs  = torch.softmax(logits, dim=-1).numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def build_sentiment_csv(headlines_csv: str | None = None) -> pd.DataFrame:
    """
    Score headlines and aggregate to daily sentiment_score + sentiment_magnitude.

    sentiment_score     = P(positive) - P(negative)  ∈ [-1, +1]
    sentiment_magnitude = 1 - P(neutral)              ∈ [0, 1]
    """
    headlines_path = headlines_csv or os.path.join(config.DATA_DIR, "headlines.csv")

    if not os.path.exists(headlines_path):
        print("ℹ  No headlines.csv found — generating synthetic sentiment for demo.")
        return _synthetic_sentiment()

    df = pd.read_csv(headlines_path, parse_dates=["Date"])
    df["headline"] = df["headline"].fillna("").astype(str)

    tokenizer, model = load_finbert()
    probs = score_headlines(df["headline"].tolist(), tokenizer, model)

    df["p_pos"]     = probs[:, LABELS.index("positive")]
    df["p_neg"]     = probs[:, LABELS.index("negative")]
    df["p_neu"]     = probs[:, LABELS.index("neutral")]
    df["score"]     = df["p_pos"] - df["p_neg"]
    df["magnitude"] = 1 - df["p_neu"]

    # Aggregate to daily — take rolling mean over SENTIMENT_WINDOW days
    daily = (df.groupby("Date")[["score", "magnitude"]]
               .mean()
               .rename(columns={"score": "sentiment_score",
                                 "magnitude": "sentiment_magnitude"}))
    daily = daily.rolling(config.SENTIMENT_WINDOW, min_periods=1).mean()

    os.makedirs(config.DATA_DIR, exist_ok=True)
    daily.to_csv(config.SENTIMENT_CSV)
    print(f"✅ Sentiment saved → {config.SENTIMENT_CSV}  ({len(daily)} days)")
    return daily


def _synthetic_sentiment() -> pd.DataFrame:
    """Generate random-walk sentiment for demo when no headlines are available."""
    import yfinance as yf
    from datetime import date
    price = yf.download(config.TICKER,
                        start=config.START_DATE,
                        end=str(date.today()),
                        progress=False)
    rng   = np.random.default_rng(42)
    score = np.cumsum(rng.normal(0, 0.05, len(price)))
    score = np.clip(score / (np.abs(score).max() + 1e-9), -1, 1)
    mag   = np.abs(score)

    daily = pd.DataFrame({
        "sentiment_score":     score,
        "sentiment_magnitude": mag,
    }, index=price.index)
    daily.index.name = "Date"

    os.makedirs(config.DATA_DIR, exist_ok=True)
    daily.to_csv(config.SENTIMENT_CSV)
    print(f"✅ Synthetic sentiment saved → {config.SENTIMENT_CSV}")
    return daily


if __name__ == "__main__":
    build_sentiment_csv()
