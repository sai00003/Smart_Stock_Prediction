"""
data_loader.py
--------------
Loads stock data from local CSV datasets.
If yfinance is available (internet enabled), it will fetch live data too.
"""

import os
import pandas as pd
import numpy as np

# Path to bundled sample datasets
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

SAMPLE_STOCKS = {
    "AAPL": "stock_data.csv",
    "MSFT": "stock_data.csv",
    "TSLA": "stock_data.csv",
    "FB":   "stock_data.csv",
    "NSE-TATA": "NSE-Tata-Global-Beverages-Limited.csv",
}


def get_available_stocks():
    """Return list of stock symbols that can be loaded."""
    return list(SAMPLE_STOCKS.keys())


def _try_yfinance(symbol: str) -> pd.DataFrame | None:
    """Attempt to fetch live data via yfinance (needs internet)."""
    try:
        import yfinance as yf
        ticker = symbol.upper()
        df = yf.download(ticker, period="5y", auto_adjust=True)
        if df.empty:
            return None
        df = df.reset_index()
        df = df.rename(columns={"index": "Date"})
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df["Date"] = pd.to_datetime(df["Date"])
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df = df.dropna()
        return df.sort_values("Date").reset_index(drop=True)
    except Exception:
        return None


def _load_from_csv(symbol: str) -> pd.DataFrame | None:
    """Load from bundled CSV files."""
    filename = SAMPLE_STOCKS.get(symbol.upper())
    if filename is None:
        return None

    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        return None

    df = pd.read_csv(filepath)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Handle the multi-stock CSV (AAPL, MSFT, TSLA, FB)
    if "Stock" in df.columns:
        df = df[df["Stock"] == symbol.upper()]

    # Handle NSE format (has 'Last' column instead of direct 'Close')
    if "Last" in df.columns and "Close" not in df.columns:
        df = df.rename(columns={"Last": "Close"})
    if "Total Trade Quantity" in df.columns and "Volume" not in df.columns:
        df = df.rename(columns={"Total Trade Quantity": "Volume"})

    keep = [c for c in ["Date","Open","High","Low","Close","Volume"] if c in df.columns]
    df = df[keep].dropna(subset=["Close"])
    df = df.sort_values("Date").reset_index(drop=True)

    # If Volume is missing, synthesise a placeholder
    if "Volume" not in df.columns:
        df["Volume"] = 0

    return df


def load_stock_data(symbol: str) -> pd.DataFrame | None:
    """
    Load stock data for a given symbol.
    Tries yfinance first (live), falls back to local CSV.
    """
    # Try live fetch
    df = _try_yfinance(symbol)
    if df is not None and len(df) > 60:
        return df

    # Fallback to CSV
    df = _load_from_csv(symbol)
    if df is not None and len(df) > 60:
        return df

    return None


def generate_synthetic_data(symbol: str = "DEMO", n: int = 1000) -> pd.DataFrame:
    """
    Fallback: generate realistic-looking synthetic OHLCV data
    using a Geometric Brownian Motion model.
    """
    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    price = 100.0
    prices = [price]
    for _ in range(n - 1):
        ret = np.random.normal(0.0003, 0.015)
        price = price * (1 + ret)
        prices.append(price)
    prices = np.array(prices)

    noise = np.random.uniform(0.001, 0.03, size=n)
    highs  = prices * (1 + noise)
    lows   = prices * (1 - noise)
    opens  = np.roll(prices, 1)
    opens[0] = prices[0]
    vols   = np.random.randint(1_000_000, 5_000_000, size=n)

    return pd.DataFrame({
        "Date":   dates,
        "Open":   opens.round(2),
        "High":   highs.round(2),
        "Low":    lows.round(2),
        "Close":  prices.round(2),
        "Volume": vols
    })
