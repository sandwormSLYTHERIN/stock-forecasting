# app/dashboard.py
"""
Streamlit dashboard for the multimodal stock forecasting system.

Run with:  streamlit run app/dashboard.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import config

API = config.API_URL

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Forecast",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Multimodal Stock Forecaster")
st.caption("PatchTST + FinBERT sentiment · FastAPI backend")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    ticker  = st.text_input("Ticker", value=config.TICKER).upper().strip()
    horizon = st.slider("Forecast horizon (days)", min_value=1,
                        max_value=10, value=config.PRED_LEN)
    run_btn = st.button("🔮 Run Forecast", type="primary")

    st.divider()
    st.subheader("Model info")
    try:
        meta = requests.get(f"{API}/metadata", timeout=5).json()
        st.metric("Seq length",  meta["seq_len"])
        st.metric("Pred length", meta["pred_len"])
        results = meta.get("results", {})
        if results:
            st.subheader("Test MAPE")
            for k, v in results.items():
                if "gain" not in k:
                    st.write(f"**{k}:** {v:.2f}%")
    except Exception:
        st.warning("API not reachable. Start the FastAPI server first:\n\n"
                   "`uvicorn app.api:app --reload`")

# ── Main panel ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

if run_btn:
    with st.spinner("Fetching data and running forecast…"):

        # Price history
        try:
            hist = requests.get(f"{API}/history/{ticker}?days=120",
                                timeout=15).json()
        except Exception as e:
            st.error(f"Could not fetch history: {e}")
            st.stop()

        # Forecast
        try:
            resp = requests.post(f"{API}/predict",
                                 json={"ticker": ticker, "horizon": horizon},
                                 timeout=30).json()
        except Exception as e:
            st.error(f"Forecast request failed: {e}")
            st.stop()

    # ── Price + forecast chart ─────────────────────────────────────────────
    with col1:
        st.subheader(f"{ticker} — Price History & Forecast")

        hist_dates  = pd.to_datetime(hist["dates"])
        hist_closes = hist["close"]

        fc_days   = [f"Day +{d['day']}" for d in resp["forecast"]]
        fc_pred   = [d["predicted"]     for d in resp["forecast"]]
        fc_lower  = [d["lower"]         for d in resp["forecast"]]
        fc_upper  = [d["upper"]         for d in resp["forecast"]]

        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=hist_dates, y=hist_closes,
            name="Historical Close",
            line=dict(color="#4C72B0", width=1.8),
        ))

        # Confidence band
        fig.add_trace(go.Scatter(
            x=fc_days + fc_days[::-1],
            y=fc_upper + fc_lower[::-1],
            fill="toself", fillcolor="rgba(255,127,14,0.15)",
            line=dict(color="rgba(255,127,14,0)"),
            name="Forecast interval",
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=fc_days, y=fc_pred,
            name="Forecast",
            line=dict(color="#FF7F0E", width=2.2, dash="dot"),
            mode="lines+markers",
            marker=dict(size=7),
        ))

        fig.update_layout(
            xaxis_title="Date / Forecast Day",
            yaxis_title="Price (USD)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=0, r=0, t=10, b=0),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Forecast table
        st.subheader("Forecast values")
        fc_df = pd.DataFrame(resp["forecast"])
        fc_df.columns = ["Day", "Predicted ($)", "Lower ($)", "Upper ($)"]
        st.dataframe(fc_df.set_index("Day"), use_container_width=True)

    # ── Sentiment + feature importance ────────────────────────────────────
    with col2:
        st.subheader("Sentiment (last 120d)")
        sent_df = pd.DataFrame({
            "Date":      pd.to_datetime(hist["dates"]),
            "Sentiment": hist["sentiment"],
        })
        fig_s = go.Figure(go.Bar(
            x=sent_df["Date"], y=sent_df["Sentiment"],
            marker_color=["#2ca02c" if v >= 0 else "#d62728"
                          for v in sent_df["Sentiment"]],
        ))
        fig_s.update_layout(
            yaxis_title="Score",
            height=220,
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_s, use_container_width=True)

        st.subheader("Feature contributions")
        weights = resp.get("feature_weights", {})
        if weights:
            w_df = (pd.DataFrame.from_dict(weights, orient="index", columns=["weight"])
                    .sort_values("weight", ascending=True)
                    .tail(10))
            fig_w = go.Figure(go.Bar(
                x=w_df["weight"], y=w_df.index,
                orientation="h",
                marker_color="#4C72B0",
            ))
            fig_w.update_layout(
                xaxis_title="Importance",
                height=280,
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_w, use_container_width=True)

        st.metric("Last close", f"${resp['last_close']:.2f}")
        if resp.get("mape_test"):
            st.metric("Test MAPE (price+sentiment)",
                      f"{resp['mape_test']:.2f}%")

else:
    with col1:
        st.info("Enter a ticker and click **Run Forecast** to begin.")
    with col2:
        st.empty()
