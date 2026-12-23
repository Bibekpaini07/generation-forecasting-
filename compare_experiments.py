"""Compare all 4 experiments: LSTM/Transformer x StandardScaler/MinMaxScaler."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUT_DIR

EXPERIMENTS = [
    ("LSTM (Standard)", OUTPUT_DIR / "lstm_standard"),
    ("LSTM (MinMax)", OUTPUT_DIR / "lstm_minmax"),
    ("Transformer (Standard)", OUTPUT_DIR / "transformer_standard"),
    ("Transformer (MinMax)", OUTPUT_DIR / "transformer_minmax"),
]


def main() -> None:
    overall_rows = []
    per_plant_rows = []
    pred_frames = {}

    for label, run_dir in EXPERIMENTS:
        metrics_path = run_dir / "metrics.json"
        preds_path = run_dir / "test_predictions.csv"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing {metrics_path}")

        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        test_m = report["test_metrics"]
        val_m = report["val_metrics"]

        ov = test_m["overall"]
        val_ov = val_m["overall"]
        overall_rows.append(
            {
                "experiment": label,
                "val_mae_mw": val_ov["mae_mw"],
                "val_rmse_mw": val_ov["rmse_mw"],
                "test_mae_mw": ov["mae_mw"],
                "test_rmse_mw": ov["rmse_mw"],
                "test_r2": ov["r2"],
                "test_smape_pct": ov["smape_pct"],
                "test_mape_ge1mw_pct": ov["mape_ge1mw_pct"],
                "n_test": ov["n_samples"],
            }
        )

        for seg, m in test_m.items():
            if seg == "overall":
                continue
            per_plant_rows.append(
                {
                    "experiment": label,
                    "plant": seg,
                    "mae_mw": m["mae_mw"],
                    "rmse_mw": m["rmse_mw"],
                    "r2": m["r2"],
                    "smape_pct": m["smape_pct"],
                    "mape_ge1mw_pct": m["mape_ge1mw_pct"],
                }
            )

        if preds_path.exists():
            df_p = pd.read_csv(preds_path)
            df_p["timestamp"] = pd.to_datetime(df_p["timestamp"])
            pred_frames[label] = df_p

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_df = pd.DataFrame(overall_rows).sort_values("test_mae_mw").reset_index(drop=True)
    plant_df = pd.DataFrame(per_plant_rows)

    overall_csv = OUTPUT_DIR / "experiment_comparison_overall.csv"
    plant_csv = OUTPUT_DIR / "experiment_comparison_per_plant.csv"
    overall_df.to_csv(overall_csv, index=False, encoding="utf-8")
    plant_df.to_csv(plant_csv, index=False, encoding="utf-8")

    print("=== Overall Test Comparison (sorted by Test MAE) ===")
    print(overall_df.to_string(index=False))
    print("\n=== Per-Plant Test MAE (MW) ===")
    print(plant_df.pivot(index="plant", columns="experiment", values="mae_mw").round(4).to_string())
    print("\n=== Per-Plant Test RMSE (MW) ===")
    print(plant_df.pivot(index="plant", columns="experiment", values="rmse_mw").round(4).to_string())
    print("\n=== Per-Plant Test R2 ===")
    print(plant_df.pivot(index="plant", columns="experiment", values="r2").round(4).to_string())

    # 1. Overall comparison bar chart (MAE, RMSE, R2)
    labels = [r["experiment"] for r in overall_rows]
    maes = [r["test_mae_mw"] for r in overall_rows]
    rmses = [r["test_rmse_mw"] for r in overall_rows]
    r2s = [r["test_r2"] for r in overall_rows]
    colors = ["#1f77b4", "#5fa2ce", "#ff7f0e", "#ffbb78"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, vals, title, ylabel in [
        (axes[0], maes, "Test MAE (MW) — lower is better", "MAE (MW)"),
        (axes[1], rmses, "Test RMSE (MW) — lower is better", "RMSE (MW)"),
        (axes[2], r2s, "Test R² — higher is better", "R²"),
    ]:
        bars = ax.bar(labels, vals, color=colors)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    overall_png = OUTPUT_DIR / "experiment_comparison.png"
    fig.savefig(overall_png, dpi=150)
    plt.close(fig)

    # 2. Forecast overlay plot (first 7 days of first plant across all 4 models)
    if len(pred_frames) == len(EXPERIMENTS):
        first_df = next(iter(pred_frames.values()))
        first_plant = sorted(first_df["hydropower"].unique())[0]
        fig, ax = plt.subplots(figsize=(13, 4.8))
        base = first_df[first_df["hydropower"] == first_plant].sort_values("timestamp").head(168)
        ax.plot(base["timestamp"], base["y_true_t+0"], label="Actual (MW)", color="black", linewidth=2.0)

        for (label, _), color in zip(EXPERIMENTS, colors):
            sub = pred_frames[label]
            sub = sub[sub["hydropower"] == first_plant].sort_values("timestamp").head(168)
            ax.plot(sub["timestamp"], sub["y_pred_t+0"], label=label, color=color, linewidth=1.3, alpha=0.9)

        ax.set_title(f"Test Forecast Overlay — {first_plant} (first 7 days)")
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Generation Power (MW)")
        ax.legend(ncol=3, fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        overlay_png = OUTPUT_DIR / "forecast_overlay_comparison.png"
        fig.savefig(overlay_png, dpi=150)
        plt.close(fig)
        print(f"\nSaved overlay plot: {overlay_png}")

    print(f"Saved overall CSV : {overall_csv}")
    print(f"Saved plant CSV   : {plant_csv}")
    print(f"Saved overall plot: {overall_png}")


if __name__ == "__main__":
    main()
