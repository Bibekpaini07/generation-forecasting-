"""Evaluation metrics and reporting utilities for generation forecasting."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, sMAPE, and thresholded MAPE on MW values."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # sMAPE (bounded, safe around 0 MW)
    denom_smape = np.abs(yt) + np.abs(yp)
    valid_smape = denom_smape > 1e-6
    smape = float(np.mean(200.0 * np.abs(err[valid_smape]) / denom_smape[valid_smape])) if valid_smape.any() else float("nan")

    # MAPE only where actual generation >= 1.0 MW to avoid blow-up near shutdown hours
    valid_mape = yt >= 1.0
    mape_ge1 = float(np.mean(100.0 * np.abs(err[valid_mape]) / yt[valid_mape])) if valid_mape.any() else float("nan")

    return {
        "mae_mw": round(mae, 4),
        "rmse_mw": round(rmse, 4),
        "r2": round(r2, 4),
        "smape_pct": round(smape, 4),
        "mape_ge1mw_pct": round(mape_ge1, 4),
        "n_samples": int(len(yt)),
    }


def evaluate_overall_and_per_plant(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    plants: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Return overall metrics plus per-plant breakdown."""
    results: Dict[str, Dict[str, float]] = {
        "overall": compute_regression_metrics(y_true, y_pred)
    }
    for plant in sorted(np.unique(plants)):
        mask = plants == plant
        results[str(plant)] = compute_regression_metrics(y_true[mask], y_pred[mask])
    return results
