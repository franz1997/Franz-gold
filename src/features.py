"""
Feature engineering: technical indicators used as inputs to both the
least-squares model and the LSTM neural network.
"""
import numpy as np
import pandas as pd

# ── Column names that will be used as model features ────────────────────────
FEATURE_COLS = [
    "SMA_5", "SMA_10", "SMA_20", "SMA_50",
    "EMA_5", "EMA_10", "EMA_20",
    "RSI_14",
    "MACD", "MACD_signal", "MACD_hist",
    "BB_width", "BB_position",
    "Momentum_5", "Momentum_10", "Momentum_20",
    "Return_1", "Return_5",
    "HL_range", "ATR_14",
    "Price_52wk_hi", "Price_52wk_lo",
]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return *df* with extra columns for each technical indicator."""
    df = df.copy()
    c = df["Close"]

    # Moving averages
    for n in [5, 10, 20, 50]:
        df[f"SMA_{n}"] = c.rolling(n).mean()

    for n in [5, 10, 20]:
        df[f"EMA_{n}"] = c.ewm(span=n, adjust=False).mean()

    # RSI-14
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI_14"] = 100 - 100 / (1 + gain / (loss + 1e-10))

    # MACD (12/26/9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]

    # Bollinger Bands (20)
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    bb_up = sma20 + 2 * std20
    bb_lo = sma20 - 2 * std20
    df["BB_width"]    = (bb_up - bb_lo) / (sma20 + 1e-10)
    df["BB_position"] = (c - bb_lo)     / (bb_up - bb_lo + 1e-10)

    # Momentum
    for n in [5, 10, 20]:
        df[f"Momentum_{n}"] = c / c.shift(n) - 1

    # Returns
    df["Return_1"] = c.pct_change(1)
    df["Return_5"] = c.pct_change(5)

    # High-Low range normalised by close
    df["HL_range"] = (df["High"] - df["Low"]) / (c + 1e-10)

    # ATR-14
    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - c.shift(1)).abs(),
         (df["Low"]  - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean()

    # 52-week relative position
    df["Price_52wk_hi"] = c / (c.rolling(252).max() + 1e-10)
    df["Price_52wk_lo"] = c / (c.rolling(252).min() + 1e-10)

    return df


def build_feature_matrix(df: pd.DataFrame):
    """
    Returns
    -------
    df_clean : pd.DataFrame
        Rows with no NaN, columns = FEATURE_COLS + ['Close'].
    feat_cols : list[str]
        The subset of FEATURE_COLS actually present in *df_clean*.
    """
    df = add_indicators(df)
    available = [c for c in FEATURE_COLS if c in df.columns]
    df_clean  = df[available + ["Close"]].dropna()
    return df_clean, available
