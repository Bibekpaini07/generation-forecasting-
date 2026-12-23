"""Compare saved LSTM and Transformer test metrics and predictions side by side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUT_DIR


def main() -> None:
    p = argparse.ArgumentParser(description="Compare trained LSTM and Transformer runs.")
    p.add_argument("--lstm-dir", type=Path, default=OUTPUT_DIR / "lstm")
    p.add_argument("--transformer-dir", type=Path, default=OUTPUT_DIR / "transformer")
    p.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = p.parse_args()

    lstm_metrics_path = args.lstm_dir / "metrics.json"
    tf_metrics_path = args.transformer_dir / "metrics.json"

    if not lstm_metrics_path.exists() or not tf_metrics_path.exists():
        missing = []
        if not lstm_metrics_path.exists():
            missing.append(str(lstm_metrics_path))
        if not tf_metrics_path.exists():
            missing.append(str(tf_metrics_path))
        raise FileNotFoundError(
            f"Missing metrics files: {', '.join(missing)}. Run train_lstm.py and train_transformer.py first."
        )

    lstm_m = json.loads(lstm_metrics_path.read_text(encoding="utf-8"))["test_metrics"]
    tf_m = json.loads(tf_metrics_path.read_text(encoding="utf-8"))["test_metrics"]

    rows = []
    for group in sorted(lstm_m.keys(), key=lambda g: (g != "overall", g)):
        lm = lstm_m[group]
        tm = tf_m.get(group, {})
        rows.append(
            {
                "segment": group,
                "LSTM_MAE_MW": lm.get("mae_mw"),
                "TF_MAE_MW": tm.get("mae_mw"),
                "LSTM_RMSE_MW": lm.get("rmse_mw"),
                "TF_RMSE_MW": tm.get("rmse_mw"),
                "LSTM_R2": lm.get("r2"),
                "TF_R2": tm.get("r2"),
                "LSTM_sMAPE_%": lm.get("smape_pct"),
                "TF_sMAPE_%": tm.get("smape_pct"),
            }
        )

    comp_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comp_csv = args.out_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False, encoding="utf-8")

    print("=== LSTM vs Transformer — Test Set Comparison ===")
    print(comp_df.to_string(index=False))

    # Plot MAE & RMSE grouped bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = comp_df["segment"].tolist()
    x = range(len(labels))
    w = 0.36

    axes[0].bar([i - w / 2 for i in x], comp_df["LSTM_MAE_MW"], width=w, label="LSTM")
    axes[0].bar([i + w / 2 for i in x], comp_df["TF_MAE_MW"], width=w, label="Transformer")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("MAE (MW)")
    axes[0].set_title("Test MAE Comparison (lower is better)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar([i - w / 2 for i in x], comp_df["LSTM_RMSE_MW"], width=w, label="LSTM")
    axes[1].bar([i + w / 2 for i in x], comp_df["TF_RMSE_MW"], width=w, label="Transformer")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("RMSE (MW)")
    axes[1].set_title("Test RMSE Comparison (lower is better)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    comp_png = args.out_dir / "model_comparison.png"
    fig.savefig(comp_png, dpi=150)
    plt.close(fig)

    print(f"\nSaved comparison CSV: {comp_csv}")
    print(f"Saved comparison plot: {comp_png}")


if __name__ == "__main__":
    main()
