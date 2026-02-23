"""
High-level training and prediction pipeline.

Trains both models on the latest data and produces next-day predictions.
Results are cached as JSON so the Streamlit UI can read them instantly.
"""
import json
import logging
import os
from datetime import datetime, date

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAIN_RATIO, LOOKBACK, MODELS_DIR, DATA_DIR
from src.data import get_data
from src.features import build_feature_matrix
from src.least_squares import LeastSquaresModel
from src.neural_network import NeuralNetworkModel

logger = logging.getLogger(__name__)

PREDICTION_FILE = os.path.join(DATA_DIR, "latest_prediction.json")
METRICS_FILE    = os.path.join(DATA_DIR, "metrics.json")


# ── helpers ──────────────────────────────────────────────────────────────────

def _next_business_day(d: date) -> date:
    """Return the next weekday after *d*."""
    d2 = d + pd.tseries.offsets.BDay(1)
    return d2.date()


# ── train ────────────────────────────────────────────────────────────────────

def train(progress_cb=None) -> dict:
    """
    Download data, engineer features, train both models.

    Parameters
    ----------
    progress_cb : callable(step: int, total: int, msg: str) | None
        Optional callback for reporting training progress.

    Returns
    -------
    dict with model metrics for LS and NN.
    """
    def _cb(step, total, msg):
        if progress_cb:
            progress_cb(step, total, msg)
        logger.info("[%d/%d] %s", step, total, msg)

    _cb(1, 6, "Fetching latest market data…")
    df = get_data()

    _cb(2, 6, "Engineering features…")
    df_feat, feat_cols = build_feature_matrix(df)

    X      = df_feat[feat_cols].values          # (N, F)
    close  = df_feat["Close"].values            # (N,)
    y_next = close[1:]                           # (N-1,)  next-day close

    # Train / test split (chronological)
    split  = int(TRAIN_RATIO * (len(X) - 1))

    X_tr, X_te = X[:split],        X[split:-1]
    y_tr, y_te = y_next[:split],   y_next[split:]

    results = {"trained_at": datetime.now().isoformat(), "feat_cols": feat_cols}

    # ── Least Squares ─────────────────────────────────────────────────────
    _cb(3, 6, "Training Least Squares model…")
    ls = LeastSquaresModel(degree=1)
    ls.fit(X_tr, y_tr)
    ls.save()
    ls_metrics_tr = ls.metrics(X_tr, y_tr)
    ls_metrics_te = ls.metrics(X_te, y_te)
    results["least_squares"] = {
        "train": ls_metrics_tr,
        "test":  ls_metrics_te,
    }
    _cb(3, 6, f"LS  R²(test)={ls_metrics_te['r2']:.4f}  MAE={ls_metrics_te['mae']:.2f}")

    # ── Neural Network ────────────────────────────────────────────────────
    _cb(4, 6, "Training LSTM neural network (this may take a minute)…")
    nn = NeuralNetworkModel(input_size=len(feat_cols), lookback=LOOKBACK)
    nn.fit(X, y_next)
    nn.save()
    nn_metrics_te = nn.metrics(X[split:], y_next[split:])
    results["neural_network"] = {
        "test": nn_metrics_te,
    }
    _cb(4, 6, f"NN  R²(test)={nn_metrics_te['r2']:.4f}  MAE={nn_metrics_te['mae']:.2f}")

    # Save metrics
    with open(METRICS_FILE, "w") as fh:
        json.dump(results, fh, indent=2)

    # ── Prediction ────────────────────────────────────────────────────────
    _cb(5, 6, "Computing next-day prediction…")
    pred = predict()

    _cb(6, 6, "Done.")
    return results


# ── predict ──────────────────────────────────────────────────────────────────

def predict() -> dict:
    """
    Load trained models and predict the next trading day's closing price.

    Returns a dict saved to PREDICTION_FILE.
    """
    df = get_data()
    df_feat, feat_cols = build_feature_matrix(df)

    X     = df_feat[feat_cols].values
    close = df_feat["Close"].values

    last_close = float(close[-1])
    last_date  = df_feat.index[-1].date()
    next_date  = _next_business_day(last_date)

    preds = {}

    if LeastSquaresModel.exists():
        ls       = LeastSquaresModel.load()
        ls_pred  = float(ls.predict(X[-1:])[0])
        preds["least_squares"] = ls_pred

    if NeuralNetworkModel.exists():
        nn       = NeuralNetworkModel.load()
        nn_pred  = nn.predict_next(X)
        preds["neural_network"] = nn_pred

    if len(preds) >= 2:
        preds["ensemble"] = float(np.mean(list(preds.values())))

    result = {
        "generated_at":  datetime.now().isoformat(),
        "last_date":     last_date.isoformat(),
        "next_date":     next_date.isoformat(),
        "last_close":    last_close,
        "predictions":   preds,
    }
    with open(PREDICTION_FILE, "w") as fh:
        json.dump(result, fh, indent=2)

    logger.info("Predictions for %s: %s", next_date, preds)
    return result


# ── historical predictions for charting ──────────────────────────────────────

def historical_predictions() -> pd.DataFrame:
    """
    Return a DataFrame with columns:
        Date, Actual, LS_pred, NN_pred
    covering the test period.
    """
    df = get_data()
    df_feat, feat_cols = build_feature_matrix(df)

    X      = df_feat[feat_cols].values
    close  = df_feat["Close"].values
    dates  = df_feat.index

    split  = int(TRAIN_RATIO * (len(X) - 1))
    y_next = close[1:]

    rows = []

    if LeastSquaresModel.exists():
        ls     = LeastSquaresModel.load()
        ls_all = ls.predict(X[:-1])      # predict for all aligned rows
    else:
        ls_all = np.full(len(X) - 1, np.nan)

    if NeuralNetworkModel.exists():
        nn     = NeuralNetworkModel.load()
        nn_all = nn.predict_all(X, y_next)
        # nn_all is shorter by LOOKBACK-1 rows
        nn_offset = LOOKBACK - 1
    else:
        nn_all    = np.full(len(X) - 1, np.nan)
        nn_offset = 0

    for i in range(split, len(y_next)):
        nn_idx = i - nn_offset
        rows.append({
            "Date":    dates[i + 1],   # date of the close we're predicting
            "Actual":  float(y_next[i]),
            "LS_pred": float(ls_all[i]) if i < len(ls_all) else np.nan,
            "NN_pred": float(nn_all[nn_idx]) if 0 <= nn_idx < len(nn_all) else np.nan,
        })

    return pd.DataFrame(rows).set_index("Date")


def load_metrics() -> dict:
    if os.path.exists(METRICS_FILE):
        with open(METRICS_FILE) as fh:
            return json.load(fh)
    return {}


def load_latest_prediction() -> dict:
    if os.path.exists(PREDICTION_FILE):
        with open(PREDICTION_FILE) as fh:
            return json.load(fh)
    return {}
