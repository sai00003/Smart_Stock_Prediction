"""
evaluation.py
-------------
Computes comprehensive model performance metrics.
"""

import numpy as np


def evaluate_model(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """
    Returns:
        rmse  : Root Mean Squared Error
        mae   : Mean Absolute Error
        mape  : Mean Absolute Percentage Error
        r2    : R² score
        mse   : Mean Squared Error
    """
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    n         = len(actual)

    mse  = np.mean((actual - predicted) ** 2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(actual - predicted))

    # MAPE — avoid division by zero
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

    # R²
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    r2     = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    return {
        "mse":  round(mse, 6),
        "rmse": round(rmse, 4),
        "mae":  round(mae, 4),
        "mape": round(mape, 2),
        "r2":   round(r2, 4)
    }


def compute_model_metrics(results: dict) -> dict:
    """
    Wrapper that extracts metrics from a results dict
    and formats them for display in the Streamlit UI.
    """
    m = evaluate_model(results["actual"], results["predicted"])
    return {
        "RMSE":     f"{m['rmse']:.4f}",
        "MAE":      f"{m['mae']:.4f}",
        "MAPE (%)": f"{m['mape']:.2f}%",
        "R² Score": f"{m['r2']:.4f}",
        # Raw floats for chart comparison
        "_rmse": m["rmse"],
        "_mae":  m["mae"],
        "_mape": m["mape"],
        "_r2":   m["r2"],
    }
