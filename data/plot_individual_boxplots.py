"""Generate a separate Tukey box plot PNG for every numeric feature in final.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "final.csv"
OUTPUT_DIR = BASE_DIR / "feature_boxplots"


def get_unit_label(col: str) -> str:
    """Return an appropriate y-axis label with units for each feature."""
    if col == "temperature_c":
        return "Temperature (°C)"
    if col == "rainfall_mm" or col.startswith("Rain_roll_mean_"):
        return "Rainfall Rate (mm/h)"
    if col.startswith("Rain_cum_"):
        return "Cumulative Rainfall (mm)"
    if col == "river_flow_cms" or col.startswith("Flow_roll_mean_"):
        return "River Flow (m³/s)"
    if col == "generation_power_mw" or col.startswith("G_lag_") or col.startswith("G_roll_mean_"):
        return "Generation Power (MW)"
    if col in ("Hour_sin", "Hour_cos"):
        return "Encoded Value"
    return col


def compute_stats(series: pd.Series) -> Dict[str, object]:
    """Compute Tukey box plot statistics for a single numeric feature."""
    s = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    q1, med, q3 = np.quantile(s, [0.25, 0.50, 0.75])
    iqr = float(q3 - q1)
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    in_fence = s[(s >= lo_fence) & (s <= hi_fence)]
    w_lo = float(in_fence.min()) if len(in_fence) > 0 else float(q1)
    w_hi = float(in_fence.max()) if len(in_fence) > 0 else float(q3)
    n_out = int(((s < lo_fence) | (s > hi_fence)).sum())
    return {
        "values": s,
        "count": int(len(s)),
        "nans": int(series.isna().sum()),
        "min": float(s.min()),
        "w_lo": w_lo,
        "q1": float(q1),
        "med": float(med),
        "mean": float(s.mean()),
        "q3": float(q3),
        "w_hi": w_hi,
        "max": float(s.max()),
        "iqr": iqr,
        "n_outliers": n_out,
    }


def make_single_boxplot(col: str, st: Dict[str, object], out_path: Path) -> None:
    """Create and save an individual box plot with side summary statistics card."""
    fig = plt.figure(figsize=(8.0, 5.2), dpi=160)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])

    vals = st["values"]
    use_tick_labels = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9)
    bp_kwargs = dict(
        patch_artist=True,
        showmeans=True,
        widths=0.42,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#f59e0b",
            "markeredgecolor": "#78350f",
            "markersize": 6,
            "zorder": 4,
        },
        medianprops={"color": "#dc2626", "linewidth": 2.0, "zorder": 5},
        boxprops={"facecolor": "#bfdbfe", "edgecolor": "#1d4ed8", "linewidth": 1.5},
        whiskerprops={"color": "#334155", "linewidth": 1.4},
        capprops={"color": "#334155", "linewidth": 1.4},
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": "#475569",
            "markeredgecolor": "#1e293b",
            "markeredgewidth": 0.3,
            "alpha": 0.55,
        },
    )
    if use_tick_labels:
        bp_kwargs["tick_labels"] = [col]
    else:
        bp_kwargs["labels"] = [col]

    ax.boxplot([vals], **bp_kwargs)

    ymin_raw, ymax_raw = st["min"], st["max"]
    span = max(ymax_raw - ymin_raw, 1e-6)
    ymin = ymin_raw - 0.08 * span
    ymax = ymax_raw + 0.08 * span
    if ymin < 0 < ymax:
        ax.axhline(0.0, color="#94a3b8", linewidth=1.0, zorder=1)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(get_unit_label(col), fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=9.5)

    # Side statistics & legend card
    ax_info.axis("off")
    stats_lines = [
        ("Valid rows", f"{st['count']:,}"),
        ("Missing (NaN)", f"{st['nans']:,}"),
        ("Min", f"{st['min']:.4f}"),
        ("Lower whisker", f"{st['w_lo']:.4f}"),
        ("Q1 (25%)", f"{st['q1']:.4f}"),
        ("Median (50%)", f"{st['med']:.4f}"),
        ("Mean", f"{st['mean']:.4f}"),
        ("Q3 (75%)", f"{st['q3']:.4f}"),
        ("Upper whisker", f"{st['w_hi']:.4f}"),
        ("Max", f"{st['max']:.4f}"),
        ("IQR (Q3 - Q1)", f"{st['iqr']:.4f}"),
        ("Outliers (1.5×IQR)", f"{st['n_outliers']:,}"),
    ]

    ax_info.text(
        0.04,
        0.96,
        "Summary Statistics",
        transform=ax_info.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color="#0f172a",
        va="top",
    )

    y_pos = 0.895
    for label, val_str in stats_lines:
        ax_info.text(0.04, y_pos, label, transform=ax_info.transAxes, fontsize=9, color="#475569", va="top")
        ax_info.text(
            0.96,
            y_pos,
            val_str,
            transform=ax_info.transAxes,
            fontsize=9,
            fontweight="bold" if label in ("Median (50%)", "Outliers (1.5×IQR)") else "normal",
            color="#0f172a",
            ha="right",
            va="top",
            family="monospace",
        )
        y_pos -= 0.048

    legend_handles = [
        Patch(facecolor="#bfdbfe", edgecolor="#1d4ed8", linewidth=1.4, label="IQR (Q1–Q3)"),
        Line2D([0], [0], color="#dc2626", linewidth=2.0, label="Median"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#f59e0b", markeredgecolor="#78350f", markersize=5.5, label="Mean"),
        Line2D([0], [0], color="#334155", linewidth=1.3, label="1.5×IQR Whiskers"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markeredgecolor="#1e293b", markersize=4.5, alpha=0.7, label="Outliers"),
    ]
    ax_info.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.0),
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )

    fig.suptitle(f"Box Plot — {col}", fontsize=13, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.89, bottom=0.09)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    feature_cols = [c for c in df.columns if c != "timestamp"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated = []
    for col in feature_cols:
        st = compute_stats(df[col])
        out_path = OUTPUT_DIR / f"{col}.png"
        make_single_boxplot(col, st, out_path)
        generated.append(out_path)

    print(f"Generated {len(generated)} individual box plots in: {OUTPUT_DIR}")
    for p in generated:
        assert p.exists() and p.stat().st_size > 0, f"Failed to write {p}"
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
