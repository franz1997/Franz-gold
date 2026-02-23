"""
XAUUSD Gold CFD – Least Squares + LSTM Neural Network Predictor
Streamlit dashboard  |  run:  streamlit run app.py
"""
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISPLAY_NAME, UPDATE_HOUR, UPDATE_MINUTE
from src.data import get_data
from src.features import build_feature_matrix
from src.least_squares import LeastSquaresModel
from src.neural_network import NeuralNetworkModel
from src.predictor import (
    historical_predictions,
    load_latest_prediction,
    load_metrics,
    predict,
    train,
)

logging.basicConfig(level=logging.INFO)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{DISPLAY_NAME} Predictor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-card{background:#1e2130;border-radius:12px;padding:20px 24px;text-align:center;}
    .metric-label{color:#9fa6b8;font-size:.85rem;font-weight:600;text-transform:uppercase;letter-spacing:.05em;}
    .metric-value{color:#f0c040;font-size:2rem;font-weight:700;margin-top:4px;}
    .metric-delta{font-size:.9rem;margin-top:4px;}
    .positive{color:#26c281;} .negative{color:#e84545;}
    </style>
    """,
    unsafe_allow_html=True,
)

GOLD  = "#f0c040"
BLUE  = "#4c8bf5"
GREEN = "#26c281"
RED   = "#e84545"
GREY  = "#6b7280"


# ── Helper: coloured metric card ─────────────────────────────────────────────
def metric_card(label: str, value: str, delta: str = "", delta_positive: bool = True):
    delta_cls = "positive" if delta_positive else "negative"
    delta_html = f'<div class="metric-delta {delta_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Controls")
    st.markdown("---")

    models_ok = LeastSquaresModel.exists() and NeuralNetworkModel.exists()

    if st.button("🔄  Update Data & Retrain", use_container_width=True, type="primary"):
        progress_bar  = st.progress(0)
        status_text   = st.empty()

        def _cb(step, total, msg):
            progress_bar.progress(step / total)
            status_text.text(msg)

        with st.spinner("Training in progress…"):
            try:
                train(progress_cb=_cb)
                st.success("Training complete!")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"Error during training: {exc}")

    if models_ok:
        if st.button("📊  Refresh Predictions", use_container_width=True):
            with st.spinner("Fetching latest data…"):
                try:
                    predict()
                    st.cache_data.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    st.markdown("---")
    st.markdown("### Auto-Update")
    st.info(
        f"The **scheduler** (`python scheduler.py`) re-trains models\n"
        f"and refreshes predictions every day at **{UPDATE_HOUR:02d}:{UPDATE_MINUTE:02d} UTC**."
    )

    st.markdown("---")
    st.markdown("### About")
    st.caption(
        "Predicts the next trading-day closing price of **XAUUSD (Gold CFD)** "
        "using:\n- Ordinary Least Squares regression\n- LSTM neural network with "
        "attention\n- Ensemble (average of both)"
    )


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def _load_price_data():
    return get_data()


@st.cache_data(ttl=3600)
def _load_hist_preds():
    return historical_predictions()


# ── Main ──────────────────────────────────────────────────────────────────────
st.title(f"🏆 {DISPLAY_NAME} – AI Price Predictor")
st.caption("Ordinary Least Squares  ·  LSTM Neural Network  ·  Daily Auto-Update")
st.markdown("---")

# ── No models yet ─────────────────────────────────────────────────────────────
if not (LeastSquaresModel.exists() and NeuralNetworkModel.exists()):
    st.warning(
        "No trained models found.  "
        "Click **Update Data & Retrain** in the sidebar to get started."
    )
    with st.expander("What will happen?"):
        st.markdown(
            """
            1. ~5 years of daily XAUUSD/Gold Futures data are downloaded from Yahoo Finance.
            2. 22 technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, …) are computed.
            3. A **Least Squares** linear model is fitted (numpy `linalg.lstsq`).
            4. An **LSTM** neural network with attention is trained (PyTorch).
            5. Predictions for the next trading day are cached to disk.
            """
        )
    st.stop()

# ── Prediction banner ─────────────────────────────────────────────────────────
pred_data    = load_latest_prediction()
metrics_data = load_metrics()

has_pred  = bool(pred_data and pred_data.get("predictions"))
last_close = pred_data.get("last_close", 0.0) if has_pred else 0.0

col1, col2, col3, col4 = st.columns(4)

with col1:
    metric_card("Last Close", f"${last_close:,.2f}", f"{pred_data.get('last_date','')}")

if has_pred:
    preds = pred_data["predictions"]

    def _delta(p):
        d   = p - last_close
        pct = d / last_close * 100 if last_close else 0
        sign = "▲" if d >= 0 else "▼"
        return f"{sign} ${abs(d):.2f}  ({pct:+.2f}%)", d >= 0

    with col2:
        if "least_squares" in preds:
            v, pos = _delta(preds["least_squares"])
            metric_card("LS Prediction", f"${preds['least_squares']:,.2f}", v, pos)

    with col3:
        if "neural_network" in preds:
            v, pos = _delta(preds["neural_network"])
            metric_card("LSTM Prediction", f"${preds['neural_network']:,.2f}", v, pos)

    with col4:
        if "ensemble" in preds:
            v, pos = _delta(preds["ensemble"])
            metric_card("Ensemble", f"${preds['ensemble']:,.2f}", v, pos)

st.markdown("")

# ── Price chart ──────────────────────────────────────────────────────────────
st.subheader("📈 Price History & Model Predictions (Test Period)")

try:
    df_price = _load_price_data()
    df_hist  = _load_hist_preds()

    # Show last 12 months of price + test-set predictions
    cutoff = df_price.index[-1] - pd.DateOffset(months=12)
    df_chart = df_price[df_price.index >= cutoff]
    df_pred_chart = df_hist[df_hist.index >= cutoff]

    fig = go.Figure()

    # Actual price
    fig.add_trace(go.Scatter(
        x=df_chart.index, y=df_chart["Close"],
        name="Actual Close",
        line=dict(color=GOLD, width=2),
    ))

    # LS predictions
    if "LS_pred" in df_pred_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_pred_chart.index, y=df_pred_chart["LS_pred"],
            name="LS Prediction",
            line=dict(color=BLUE, width=1.5, dash="dot"),
            opacity=0.85,
        ))

    # NN predictions
    if "NN_pred" in df_pred_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_pred_chart.index, y=df_pred_chart["NN_pred"],
            name="LSTM Prediction",
            line=dict(color=GREEN, width=1.5, dash="dash"),
            opacity=0.85,
        ))

    # Mark next-day prediction
    if has_pred and pred_data.get("next_date"):
        nd  = pred_data["next_date"]
        for name, color, key in [
            ("LS →next", BLUE,  "least_squares"),
            ("NN →next", GREEN, "neural_network"),
            ("Ensemble →next", RED, "ensemble"),
        ]:
            if key in preds:
                fig.add_trace(go.Scatter(
                    x=[nd], y=[preds[key]],
                    mode="markers+text",
                    marker=dict(color=color, size=12, symbol="star"),
                    text=[f"{name}"],
                    textposition="top center",
                    name=name,
                ))

    fig.update_layout(
        template="plotly_dark",
        height=480,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=40, b=0),
        yaxis_title="Price (USD)",
        xaxis_title="Date",
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as exc:
    st.error(f"Could not render price chart: {exc}")

st.markdown("---")

# ── Two-column: residuals + metrics ──────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    st.subheader("🎯 Actual vs Predicted (Test Set)")
    try:
        df_h = _load_hist_preds().dropna(subset=["Actual"])
        fig2 = go.Figure()

        if "LS_pred" in df_h.columns:
            fig2.add_trace(go.Scatter(
                x=df_h["Actual"], y=df_h["LS_pred"],
                mode="markers", name="Least Squares",
                marker=dict(color=BLUE, size=4, opacity=0.6),
            ))

        if "NN_pred" in df_h.columns:
            fig2.add_trace(go.Scatter(
                x=df_h["Actual"], y=df_h["NN_pred"],
                mode="markers", name="LSTM",
                marker=dict(color=GREEN, size=4, opacity=0.6),
            ))

        # Perfect prediction line
        mn, mx = df_h["Actual"].min(), df_h["Actual"].max()
        fig2.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx],
            mode="lines", name="Perfect Fit",
            line=dict(color=GREY, dash="dash", width=1),
        ))

        fig2.update_layout(
            template="plotly_dark", height=360,
            xaxis_title="Actual ($)", yaxis_title="Predicted ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)
    except Exception as exc:
        st.error(str(exc))

with right:
    st.subheader("📊 Model Performance Metrics")
    if metrics_data:
        for model_key, label in [("least_squares", "Least Squares"), ("neural_network", "LSTM")]:
            if model_key in metrics_data:
                m = metrics_data[model_key].get("test", {})
                st.markdown(f"**{label}** (Test Set)")
                c1, c2, c3 = st.columns(3)
                c1.metric("R²",   f"{m.get('r2', 0):.4f}")
                c2.metric("MAE",  f"${m.get('mae', 0):.2f}")
                c3.metric("RMSE", f"${m.get('rmse', 0):.2f}")
                st.markdown("")
    else:
        st.info("Metrics not available yet. Train the models first.")

    # Training timestamp
    if metrics_data.get("trained_at"):
        ts = metrics_data["trained_at"][:19].replace("T", " ")
        st.caption(f"Last trained: {ts}")

st.markdown("---")

# ── Residuals over time ───────────────────────────────────────────────────────
with st.expander("🔍 Residuals Over Time"):
    try:
        df_h = _load_hist_preds().dropna(subset=["Actual"])
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             subplot_titles=("Least Squares Residuals", "LSTM Residuals"))

        if "LS_pred" in df_h.columns:
            res_ls = df_h["Actual"] - df_h["LS_pred"]
            fig3.add_trace(go.Bar(x=df_h.index, y=res_ls, name="LS residual",
                                  marker_color=BLUE), row=1, col=1)
            fig3.add_hline(y=0, line=dict(color="white", dash="dash", width=1), row=1, col=1)

        if "NN_pred" in df_h.columns:
            res_nn = df_h["Actual"] - df_h["NN_pred"]
            fig3.add_trace(go.Bar(x=df_h.index, y=res_nn, name="LSTM residual",
                                  marker_color=GREEN), row=2, col=1)
            fig3.add_hline(y=0, line=dict(color="white", dash="dash", width=1), row=2, col=1)

        fig3.update_layout(template="plotly_dark", height=420,
                           showlegend=False, margin=dict(l=0, r=0, t=60, b=0))
        st.plotly_chart(fig3, use_container_width=True)
    except Exception as exc:
        st.error(str(exc))

# ── Raw prediction data ───────────────────────────────────────────────────────
with st.expander("📋 Raw Prediction Detail"):
    if has_pred:
        st.json(pred_data)
    else:
        st.info("No prediction data available.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    f"Data source: Yahoo Finance (`GC=F` Gold Futures)  |  "
    f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M')} UTC  |  "
    f"Auto-update: {UPDATE_HOUR:02d}:{UPDATE_MINUTE:02d} UTC daily"
)
