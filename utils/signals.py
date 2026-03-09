"""
signals.py
----------
Generates BUY / SELL / HOLD signals by combining:
  1. Technical indicator signals (RSI, MACD, EMA crossover, Bollinger Bands)
  2. Model prediction direction (ANN + LSTM)
  3. A weighted confidence score

This is far more robust than the original project's naive single-model signal.
"""

import numpy as np
import pandas as pd


def _rsi_signal(df: pd.DataFrame) -> tuple[str, float, str]:
    """RSI-based signal."""
    if "RSI" not in df.columns:
        return "HOLD", 50.0, "RSI unavailable"
    rsi = df["RSI"].iloc[-1]
    if rsi < 30:
        return "BUY",  min(90, 30 + (30 - rsi) * 2), f"RSI oversold ({rsi:.1f})"
    elif rsi > 70:
        return "SELL", min(90, 30 + (rsi - 70) * 2), f"RSI overbought ({rsi:.1f})"
    else:
        return "HOLD", 50.0, f"RSI neutral ({rsi:.1f})"


def _macd_signal(df: pd.DataFrame) -> tuple[str, float, str]:
    """MACD crossover signal."""
    if "MACD" not in df.columns or "MACD_signal" not in df.columns:
        return "HOLD", 50.0, "MACD unavailable"
    macd = df["MACD"].iloc[-1]
    sig  = df["MACD_signal"].iloc[-1]
    hist = df["MACD_hist"].iloc[-1] if "MACD_hist" in df.columns else 0
    if macd > sig and hist > 0:
        strength = min(90, 50 + abs(hist) * 1000)
        return "BUY",  strength, f"MACD bullish crossover (hist={hist:.4f})"
    elif macd < sig and hist < 0:
        strength = min(90, 50 + abs(hist) * 1000)
        return "SELL", strength, f"MACD bearish crossover (hist={hist:.4f})"
    else:
        return "HOLD", 50.0, "MACD no clear crossover"


def _ema_signal(df: pd.DataFrame) -> tuple[str, float, str]:
    """EMA 20/50 crossover signal."""
    if "EMA_20" not in df.columns or "EMA_50" not in df.columns:
        return "HOLD", 50.0, "EMA unavailable"
    close  = df["Close"].iloc[-1]
    ema20  = df["EMA_20"].iloc[-1]
    ema50  = df["EMA_50"].iloc[-1]
    prev20 = df["EMA_20"].iloc[-2] if len(df) > 1 else ema20
    prev50 = df["EMA_50"].iloc[-2] if len(df) > 1 else ema50

    if ema20 > ema50 and prev20 <= prev50:
        return "BUY",  80.0, f"Golden Cross (EMA20 {ema20:.2f} > EMA50 {ema50:.2f})"
    elif ema20 < ema50 and prev20 >= prev50:
        return "SELL", 80.0, f"Death Cross (EMA20 {ema20:.2f} < EMA50 {ema50:.2f})"
    elif close > ema20 > ema50:
        return "BUY",  65.0, f"Price above both EMAs (bullish trend)"
    elif close < ema20 < ema50:
        return "SELL", 65.0, f"Price below both EMAs (bearish trend)"
    else:
        return "HOLD", 50.0, f"EMA mixed signal"


def _bb_signal(df: pd.DataFrame) -> tuple[str, float, str]:
    """Bollinger Band mean-reversion signal."""
    if "BB_upper" not in df.columns or "BB_lower" not in df.columns:
        return "HOLD", 50.0, "BB unavailable"
    close = df["Close"].iloc[-1]
    upper = df["BB_upper"].iloc[-1]
    lower = df["BB_lower"].iloc[-1]
    mid   = df["BB_mid"].iloc[-1] if "BB_mid" in df.columns else (upper + lower) / 2

    if close < lower:
        return "BUY",  75.0, f"Price below lower Bollinger Band ({lower:.2f})"
    elif close > upper:
        return "SELL", 75.0, f"Price above upper Bollinger Band ({upper:.2f})"
    else:
        # Position within band
        pct_b = (close - lower) / (upper - lower) if (upper - lower) > 0 else 0.5
        if pct_b < 0.35:
            return "BUY",  58.0, f"Near lower band (%B={pct_b:.2f})"
        elif pct_b > 0.65:
            return "SELL", 58.0, f"Near upper band (%B={pct_b:.2f})"
        else:
            return "HOLD", 50.0, f"Price mid-band (%B={pct_b:.2f})"


def _model_signal(results: dict | None, name: str) -> tuple[str, float, str]:
    """Signal from model's last test prediction vs actual."""
    if results is None:
        return "HOLD", 50.0, f"{name} not trained"
    actual    = results["actual"]
    predicted = results["predicted"]
    if len(actual) < 2:
        return "HOLD", 50.0, f"{name} insufficient predictions"
    last_actual = actual[-1]
    last_pred   = predicted[-1]
    diff_pct    = ((last_pred - last_actual) / last_actual) * 100

    if diff_pct > 0.5:
        conf = min(90, 50 + abs(diff_pct) * 5)
        return "BUY",  conf, f"{name} predicts ↑ {diff_pct:.2f}% ({last_pred:.2f})"
    elif diff_pct < -0.5:
        conf = min(90, 50 + abs(diff_pct) * 5)
        return "SELL", conf, f"{name} predicts ↓ {abs(diff_pct):.2f}% ({last_pred:.2f})"
    else:
        return "HOLD", 50.0, f"{name} predicts minimal move ({diff_pct:.2f}%)"


def generate_signal(df: pd.DataFrame, ann_results=None, lstm_results=None) -> dict:
    """
    Aggregate all signals into a final BUY / SELL / HOLD decision
    with a confidence score (0-100).

    Weights:
      RSI          20%
      MACD         20%
      EMA          15%
      BB           15%
      ANN Model    15%
      LSTM Model   15%
    """
    weights = {
        "RSI":  0.20,
        "MACD": 0.20,
        "EMA":  0.15,
        "BB":   0.15,
        "ANN":  0.15,
        "LSTM": 0.15,
    }

    raw_signals = {
        "RSI":  _rsi_signal(df),
        "MACD": _macd_signal(df),
        "EMA":  _ema_signal(df),
        "BB":   _bb_signal(df),
        "ANN":  _model_signal(ann_results, "ANN"),
        "LSTM": _model_signal(lstm_results, "LSTM"),
    }

    # Convert to numeric: BUY=+1, SELL=-1, HOLD=0
    signal_map = {"BUY": 1, "HOLD": 0, "SELL": -1}
    score = 0.0
    for name, (sig, conf, reason) in raw_signals.items():
        score += weights[name] * signal_map[sig] * (conf / 100)

    # Determine final signal
    if score > 0.10:
        final_signal = "BUY"
    elif score < -0.10:
        final_signal = "SELL"
    else:
        final_signal = "HOLD"

    # Confidence: how many agree?
    votes = [v[0] for v in raw_signals.values()]
    agree = votes.count(final_signal)
    confidence = (agree / len(votes)) * 100

    # Build human-readable reasons
    reasons = []
    for name, (sig, conf, reason) in raw_signals.items():
        icon = "🟢" if sig == "BUY" else "🔴" if sig == "SELL" else "🟡"
        reasons.append(f"{icon} **{name}**: {reason}")

    return {
        "signal":     final_signal,
        "confidence": confidence,
        "score":      round(score, 4),
        "reasons":    reasons,
        "raw":        raw_signals
    }
