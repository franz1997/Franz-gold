"""
Data fetching and caching for XAUUSD (Gold CFD proxy via GC=F).
"""
import os
import logging
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TICKER, TICKER_ALT, DATA_DIR, HISTORY_YEARS

logger = logging.getLogger(__name__)

DATA_FILE = os.path.join(DATA_DIR, "gold_daily.csv")
_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse MultiIndex columns that newer yfinance versions produce."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV data for *ticker* between *start* and *end*."""
    # Strategy 1: Ticker.history  (cleaner for single symbols)
    try:
        t = yf.Ticker(ticker)
        df = t.history(start=start, end=end)
        df = _flatten(df)
        if not df.empty and "Close" in df.columns:
            df.index = pd.to_datetime(df.index).tz_localize(None)
            available = [c for c in _COLS if c in df.columns]
            return df[available]
    except Exception as exc:
        logger.warning("Ticker.history failed for %s: %s", ticker, exc)

    # Strategy 2: yf.download
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df = _flatten(df)
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"No data returned for {ticker!r}")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    available = [c for c in _COLS if c in df.columns]
    return df[available]


def download_full_history() -> pd.DataFrame:
    """Download HISTORY_YEARS of daily OHLCV data."""
    start = (datetime.now() - timedelta(days=365 * HISTORY_YEARS)).strftime("%Y-%m-%d")
    end   = datetime.now().strftime("%Y-%m-%d")
    logger.info("Downloading full history for %s (%s → %s)…", TICKER, start, end)
    try:
        return _download(TICKER, start, end)
    except Exception:
        logger.warning("Primary ticker %s failed, trying %s…", TICKER, TICKER_ALT)
        return _download(TICKER_ALT, start, end)


def load_or_update() -> pd.DataFrame:
    """
    Return a DataFrame of daily OHLCV data.

    If a local cache exists and is up-to-date, return it directly.
    Otherwise download new bars and append to the cache.
    """
    today = datetime.now().date()

    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        last_date = df.index[-1].date()

        if last_date >= today - timedelta(days=1):
            logger.info("Cache is up-to-date (last bar: %s).", last_date)
            return df

        logger.info("Cache outdated (last: %s). Fetching new bars…", last_date)
        start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        end   = today.strftime("%Y-%m-%d")
        try:
            new = _download(TICKER, start, end)
            df  = pd.concat([df, new])
            df  = df[~df.index.duplicated(keep="last")]
            df.sort_index(inplace=True)
            df.to_csv(DATA_FILE)
            logger.info("Cache updated to %s.", df.index[-1].date())
        except Exception as exc:
            logger.warning("Could not fetch new bars: %s. Using cached data.", exc)
        return df

    # No cache → full download
    df = download_full_history()
    df.to_csv(DATA_FILE)
    logger.info("Fresh cache written (%d rows).", len(df))
    return df


def get_data() -> pd.DataFrame:
    """Public entry-point: return the latest OHLCV DataFrame."""
    return load_or_update()
