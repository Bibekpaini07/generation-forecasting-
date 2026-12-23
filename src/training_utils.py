"""Shared training utilities: seeding, callbacks, saving plots/metrics/predictions."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.data_pipeline import PreparedData
from src.metrics import evaluate_overall_and_per_plant


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_callbacks(
    run_dir: Path,
    patience: int,
    lr_patience: int,
    lr_factor: float,
    min_lr: float,
) -> list[keras.callbacks.Callback]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.keras"
    csv_path = run_dir / "training_log.csv"
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(csv_path)),
    ]


def save_training_curves(history: Dict[str, list[float]], out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.get("loss", []), label="Train Loss (Huber)")
    axes[0].plot(history.get("val_loss", []), label="Val Loss (Huber)")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Huber Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.get("mae", []), label="Train MAE (MW)")
    axes[1].plot(history.get("val_mae", []), label="Val MAE (MW)")
    axes[1].set_title(f"{title} — MAE (MW)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (MW)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_and_save_outputs(
    model: keras.Model,
    data: PreparedData,
    run_dir: Path,
    model_name: str,
    config_dict: dict,
    history: keras.callbacks.History,
) -> Dict[str, Dict[str, float]]:
    """Run test/val evaluation, save metrics JSON, predictions CSV, curves, and summary."""
    run_dir.mkdir(parents=True, exist_ok=True)

    val_pred = model.predict(data.val.X, verbose=0)
    test_pred = model.predict(data.test.X, verbose=0)

    # Physical clamp: hydropower generation cannot be negative
    val_pred_clipped = np.clip(val_pred, 0.0, None)
    test_pred_clipped = np.clip(test_pred, 0.0, None)

    val_metrics = evaluate_overall_and_per_plant(data.val.y, val_pred_clipped, data.val.plants)
    test_metrics = evaluate_overall_and_per_plant(data.test.y, test_pred_clipped, data.test.plants)

    report = {
        "model_name": model_name,
        "config": config_dict,
        "split_cutoffs": data.split_cutoffs,
        "n_features": len(data.feature_cols),
        "n_train_windows": int(len(data.train.X)),
        "n_val_windows": int(len(data.val.X)),
        "n_test_windows": int(len(data.test.X)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save test predictions (use real timestamps if datetime64, else integer step index)
    horizon = data.test.y.shape[1]
    is_datetime = np.issubdtype(data.test.timestamps.dtype, np.datetime64)
    time_axis = pd.to_datetime(data.test.timestamps) if is_datetime else data.test.timestamps
    pred_dict = {
        "timestamp": time_axis,
        "hydropower": data.test.plants,
    }
    for h in range(horizon):
        pred_dict[f"y_true_t+{h}"] = data.test.y[:, h]
        pred_dict[f"y_pred_t+{h}"] = test_pred_clipped[:, h]
    pd.DataFrame(pred_dict).to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8")

    # Save training curves
    save_training_curves(history.history, run_dir / "training_curves.png", model_name.upper())

    # Save sample forecast plot (first 168 hours of first plant for horizon step 0)
    df_p = pd.DataFrame(pred_dict)
    first_plant = sorted(df_p["hydropower"].unique())[0]
    sub = df_p[df_p["hydropower"] == first_plant].sort_values("timestamp").head(168)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sub["timestamp"], sub["y_true_t+0"], label="Actual (MW)", linewidth=1.6)
    ax.plot(sub["timestamp"], sub["y_pred_t+0"], label=f"{model_name.upper()} Pred (MW)", linewidth=1.3, alpha=0.9)
    ax.set_title(f"{model_name.upper()} Test Forecast Sample — {first_plant} (first 7 days)")
    ax.set_xlabel("Timestamp" if is_datetime else "Test Step (hours)")
    ax.set_ylabel("Generation Power (MW)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "test_forecast_sample.png", dpi=150)
    plt.close(fig)

    print(f"\n=== {model_name.upper()} Test Metrics (MW) ===")
    for group, m in test_metrics.items():
        print(
            f"  {group:24s} | MAE={m['mae_mw']:.4f} | RMSE={m['rmse_mw']:.4f} | "
            f"R2={m['r2']:.4f} | sMAPE={m['smape_pct']:.2f}% | MAPE(>=1MW)={m['mape_ge1mw_pct']:.2f}% | n={m['n_samples']}"
        )
    print(f"Saved artifacts to: {run_dir}")
    return test_metrics
