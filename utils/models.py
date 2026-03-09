"""
models.py
---------
ANN and LSTM model training + future forecasting.

Key improvements over the original project:
  - 18 features (was 3)
  - Proper time-series sequence creation for LSTM
  - Callbacks: EarlyStopping + ReduceLROnPlateau
  - Model architecture with BatchNorm + Dropout
  - Future price forecasting using the last known window
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, LSTM, Dropout, BatchNormalization, Input,
    Bidirectional, Conv1D, GlobalAveragePooling1D, Concatenate
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, LambdaCallback
)
from tensorflow.keras.optimizers import Adam

from utils.indicators import get_feature_columns

# ─── Constants ──────────────────────────────────────────────────────────────
SEQUENCE_LEN = 30          # look-back window for LSTM
RANDOM_SEED  = 42
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ─── Data Preparation ────────────────────────────────────────────────────────
def _prepare_data(df: pd.DataFrame, test_size: float = 0.2):
    """
    Scale features and create train/test split.
    Returns dict with all prepared arrays and scalers.
    """
    feature_cols = [c for c in get_feature_columns() if c in df.columns]
    target_col   = "Close"

    X_raw = df[feature_cols].values
    y_raw = df[[target_col]].values

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X_raw)
    y_scaled = scaler_y.fit_transform(y_raw)

    split = int(len(X_scaled) * (1 - test_size))

    X_train = X_scaled[:split]
    X_test  = X_scaled[split:]
    y_train = y_scaled[:split]
    y_test  = y_scaled[split:]

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "scaler_X": scaler_X, "scaler_y": scaler_y,
        "feature_cols": feature_cols,
        "X_raw": X_raw, "y_raw": y_raw,
        "split_idx": split
    }


def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    """Create (samples, seq_len, features) sequences for LSTM."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len: i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


# ─── Progress Callback ────────────────────────────────────────────────────────
def _progress_callback(epochs: int, progress_cb):
    """LambdaCallback that calls progress_cb(fraction) each epoch."""
    if progress_cb is None:
        return []
    return [LambdaCallback(
        on_epoch_end=lambda epoch, logs: progress_cb(int((epoch + 1) / epochs * 90))
    )]


# ─── ANN Model ────────────────────────────────────────────────────────────────
def _build_ann(n_features: int) -> Sequential:
    """
    Multi-layer Perceptron with:
      - BatchNormalization (training stability)
      - Dropout (regularization)
      - Decreasing layer sizes
    Keras 3 compatible: uses explicit Input layer instead of input_shape=
    """
    model = Sequential(name="ANN_Model")
    model.add(Input(shape=(n_features,)))
    model.add(Dense(256, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    model.add(Dense(128, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model


def train_ann(df: pd.DataFrame, test_size: float = 0.2,
              epochs: int = 50, progress_cb=None) -> dict:
    """Train ANN model and return predictions + metadata."""
    data = _prepare_data(df, test_size)

    model = _build_ann(data["X_train"].shape[1])

    callbacks = _progress_callback(epochs, progress_cb) + [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)
    ]

    history = model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_test"], data["y_test"]),
        epochs=epochs,
        batch_size=32,
        callbacks=callbacks,
        verbose=0
    )

    pred_scaled = model.predict(data["X_test"], verbose=0)
    actual      = data["scaler_y"].inverse_transform(data["y_test"]).flatten()
    predicted   = data["scaler_y"].inverse_transform(pred_scaled).flatten()

    if progress_cb:
        progress_cb(100)

    return {
        "model":       model,
        "actual":      actual,
        "predicted":   predicted,
        "history":     history.history,
        "scaler_X":    data["scaler_X"],
        "scaler_y":    data["scaler_y"],
        "feature_cols": data["feature_cols"],
        "X_raw":       data["X_raw"],
        "model_type":  "ANN",
        "seq_len":     None,
    }


# ─── LSTM Model ───────────────────────────────────────────────────────────────
def _build_lstm(seq_len: int, n_features: int) -> Sequential:
    """
    Bidirectional LSTM with:
      - Two stacked LSTM layers
      - Bidirectional wrapper on first layer
      - Dropout + BatchNorm
    Keras 3 compatible: uses explicit Input layer instead of input_shape=
    """
    model = Sequential(name="LSTM_Model")
    model.add(Input(shape=(seq_len, n_features)))
    model.add(Bidirectional(LSTM(128, return_sequences=True)))
    model.add(Dropout(0.3))
    model.add(LSTM(64, return_sequences=False))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])
    return model


def train_lstm(df: pd.DataFrame, test_size: float = 0.2,
               epochs: int = 50, progress_cb=None) -> dict:
    """Train LSTM model and return predictions + metadata."""
    data = _prepare_data(df, test_size)

    # Make sequences for full scaled data
    X_all = data["scaler_X"].transform(data["X_raw"])
    y_all = data["scaler_y"].transform(data["y_raw"])

    X_seq, y_seq = _make_sequences(X_all, y_all, SEQUENCE_LEN)

    # Split preserving time-order
    split = int(len(X_seq) * (1 - test_size))
    X_train_s, X_test_s = X_seq[:split], X_seq[split:]
    y_train_s, y_test_s = y_seq[:split], y_seq[split:]

    model = _build_lstm(SEQUENCE_LEN, X_seq.shape[2])

    callbacks = _progress_callback(epochs, progress_cb) + [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)
    ]

    history = model.fit(
        X_train_s, y_train_s,
        validation_data=(X_test_s, y_test_s),
        epochs=epochs,
        batch_size=32,
        callbacks=callbacks,
        verbose=0
    )

    pred_scaled = model.predict(X_test_s, verbose=0)
    actual      = data["scaler_y"].inverse_transform(y_test_s).flatten()
    predicted   = data["scaler_y"].inverse_transform(pred_scaled).flatten()

    if progress_cb:
        progress_cb(100)

    return {
        "model":       model,
        "actual":      actual,
        "predicted":   predicted,
        "history":     history.history,
        "scaler_X":    data["scaler_X"],
        "scaler_y":    data["scaler_y"],
        "feature_cols": data["feature_cols"],
        "X_raw":       data["X_raw"],
        "model_type":  "LSTM",
        "seq_len":     SEQUENCE_LEN,
    }


# ─── Future Forecasting ───────────────────────────────────────────────────────
def predict_future(results: dict, days: int = 14) -> np.ndarray:
    """
    Iteratively predict `days` future close prices.
    Uses last known feature window and rolls forward.
    """
    model      = results["model"]
    scaler_X   = results["scaler_X"]
    scaler_y   = results["scaler_y"]
    X_raw      = results["X_raw"]
    seq_len    = results["seq_len"]
    model_type = results["model_type"]

    X_scaled = scaler_X.transform(X_raw)
    future_prices = []

    if model_type == "LSTM":
        window = X_scaled[-seq_len:].copy()  # (seq_len, n_features)
        for _ in range(days):
            inp  = window.reshape(1, seq_len, X_scaled.shape[1])
            pred = model.predict(inp, verbose=0)[0][0]
            future_prices.append(pred)
            # Roll window forward: shift left, update Close feature (index 3)
            new_row = window[-1].copy()
            new_row[3] = pred  # update Close in scaled space
            window = np.vstack([window[1:], new_row])
    else:
        # ANN: use last row, iteratively update Close
        last_row = X_scaled[-1].copy()
        for _ in range(days):
            inp  = last_row.reshape(1, -1)
            pred = model.predict(inp, verbose=0)[0][0]
            future_prices.append(pred)
            last_row[3] = pred  # update Close (feature index 3)

    # Inverse transform predictions
    preds_arr = np.array(future_prices).reshape(-1, 1)
    prices    = scaler_y.inverse_transform(preds_arr).flatten()

    # Smooth slightly to remove any spikes
    smooth_prices = pd.Series(prices).rolling(3, min_periods=1).mean().values
    return smooth_prices