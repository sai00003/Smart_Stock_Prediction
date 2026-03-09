"""
indicators.py
-------------
Computes technical indicators from scratch using pandas/numpy.
No external TA library dependency — works offline.

Indicators computed:
  - RSI (14)
  - MACD (12, 26, 9)
  - Bollinger Bands (20, 2σ)
  - EMA (20, 50)
  - ATR (14) — for volatility
  - OBV  — On-Balance Volume
  - Williams %R (14)
  - Momentum (10)
"""

import numpy as np
import pandas as pd


# ─── EMA helper ──────────────────────────────
def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


# ─── RSI ─────────────────────────────────────
def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ─── MACD ────────────────────────────────────
def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = _ema(close, fast)
    ema_slow   = _ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


# ─── Bollinger Bands ─────────────────────────
def _bollinger(close: pd.Series, period=20, std_dev=2):
    sma    = close.rolling(period).mean()
    std    = close.rolling(period).std()
    upper  = sma + std_dev * std
    lower  = sma - std_dev * std
    return upper, sma, lower


# ─── ATR ─────────────────────────────────────
def _atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


# ─── OBV ─────────────────────────────────────
def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.where(close.diff() > 0, 1, np.where(close.diff() < 0, -1, 0))
    return (direction * volume).cumsum()


# ─── Williams %R ─────────────────────────────
def _williams_r(high, low, close, period=14):
    highest_high = high.rolling(period).max()
    lowest_low   = low.rolling(period).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low).replace(0, np.nan)


# ─── Momentum ────────────────────────────────
def _momentum(close: pd.Series, period=10) -> pd.Series:
    return close - close.shift(period)


# ─── Main function ───────────────────────────
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all technical indicators to the dataframe.
    Input df must have: Date, Open, High, Low, Close, Volume columns.
    Returns df with additional indicator columns.
    """
    df = df.copy()

    close  = df["Close"].astype(float)
    high   = df["High"].astype(float)
    low    = df["Low"].astype(float)
    volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0, index=df.index)

    # RSI
    df["RSI"] = _rsi(close, 14).round(4)

    # MACD
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = _macd(close)
    df["MACD"]        = df["MACD"].round(6)
    df["MACD_signal"] = df["MACD_signal"].round(6)
    df["MACD_hist"]   = df["MACD_hist"].round(6)

    # Bollinger Bands
    df["BB_upper"], df["BB_mid"], df["BB_lower"] = _bollinger(close, 20, 2)
    df["BB_upper"] = df["BB_upper"].round(4)
    df["BB_mid"]   = df["BB_mid"].round(4)
    df["BB_lower"] = df["BB_lower"].round(4)

    # BB Width (measure of volatility squeeze)
    df["BB_width"] = ((df["BB_upper"] - df["BB_lower"]) / df["BB_mid"]).round(6)

    # EMA
    df["EMA_20"] = _ema(close, 20).round(4)
    df["EMA_50"] = _ema(close, 50).round(4)

    # ATR
    df["ATR"] = _atr(high, low, close, 14).round(4)

    # OBV
    df["OBV"] = _obv(close, volume)

    # Williams %R
    df["Williams_R"] = _williams_r(high, low, close, 14).round(4)

    # Momentum
    df["Momentum"] = _momentum(close, 10).round(4)

    # Price Rate of Change (ROC)
    df["ROC"] = ((close - close.shift(10)) / close.shift(10) * 100).round(4)

    # Drop NaN rows caused by rolling windows (keep most of data)
    df = df.dropna().reset_index(drop=True)

    return df


def get_feature_columns() -> list:
    """Return the list of feature columns used for model training."""
    return [
        "Open", "High", "Low", "Close", "Volume",
        "RSI", "MACD", "MACD_signal", "MACD_hist",
        "EMA_20", "EMA_50",
        "BB_upper", "BB_lower", "BB_width",
        "ATR", "Williams_R", "Momentum", "ROC"
    ]
