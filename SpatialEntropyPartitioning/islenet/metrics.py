"""Evaluation metrics (Section 4.1) and similarity-to-Scratch scores (Table 3)."""
from __future__ import annotations

import numpy as np


def regression_metrics(pred: np.ndarray, true: np.ndarray, last_obs: np.ndarray | None = None) -> dict:
    """MAE, MSE, RMSE, R^2 and Trend F1 on the original scale.

    pred, true: (S, n, H). last_obs: (S, n), the last observed target value,
    used for Trend F1 (is the series going up relative to the last observation?).
    """
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    err = pred - true
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    out = {
        "MAE": float(np.mean(np.abs(err))),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
    }
    if last_obs is not None:
        base = np.asarray(last_obs, dtype=np.float64)[..., None]
        up_t, up_p = true > base, pred > base
        tp = np.sum(up_t & up_p)
        prec = tp / max(1, np.sum(up_p))
        rec = tp / max(1, np.sum(up_t))
        out["TrendF1"] = float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0
    return out


def bounded_similarity(mae_method: float, mae_scratch: float) -> float:
    """max(0, 1 - |MAE_m - MAE_s| / MAE_s)."""
    return max(0.0, 1.0 - abs(mae_method - mae_scratch) / mae_scratch)


def ratio_score(mae_method: float, mae_scratch: float) -> float:
    """min(MAE_m, MAE_s) / max(MAE_m, MAE_s)."""
    return min(mae_method, mae_scratch) / max(mae_method, mae_scratch)
