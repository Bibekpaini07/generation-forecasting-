"""Create grouped Tukey box plots for all numeric features in final.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "final.csv"
OUTPUT_PNG = BASE_DIR / "final_boxplots.png"

PANEL_SPECS: List[dict] = [
    {
        "title": "Generation Power, Lags & Rolling Means (MW)",
        "ylabel": "Power (MW)",
        "ylim": (-165.0, 105.0),
        "ystep": 40.0,
        "cols": [
            ("generation_power_mw", "raw"),
            ("G_lag_1", "lag_1"),
            ("G_lag_2", "lag_2"),
            ("G_lag_24", "lag_24"),
            ("G_roll_mean_3", "roll_3"),
            ("G_roll_mean_6", "roll_6"),
            ("G_roll_mean_12", "roll_12"),
            ("G_roll_mean_24", "roll_24"),
        ],
    },
    {
        "title": "River Flow & Rolling Means (m³/s)",
        "ylabel": "Flow (m³/s)",
        "ylim": (0.0, 100.0),
        "ystep": 20.0,
        "cols": [
            ("river_flow_cms", "raw"),
            ("Flow_roll_mean_3", "roll_3"),
            ("Flow_roll_mean_6", "roll_6"),
            ("Flow_roll_mean_12", "roll_12"),
            ("Flow_roll_mean_24", "roll_24"),
        ],
    },
    {
        "title": "Hourly Rainfall & Rolling Means (mm/h)",
        "ylabel": "Rainfall (mm/h)",
        "ylim": (-0.5, 27.0),
        "ystep": 5.0,
        "cols": [
            ("rainfall_mm", "raw"),
            ("Rain_roll_mean_3", "roll_3"),
            ("Rain_roll_mean_6", "roll_6"),
            ("Rain_roll_mean_12", "roll_12"),
            ("Rain_roll_mean_24", "roll_24"),
        ],
    },
    {
        "title": "Cumulative Rainfall Windows (mm)",
        "ylabel": "Cumulative Rain (mm)",
        "ylim": (-5.0, 180.0),
        "ystep": 30.0,
        "cols": [
            ("Rain_cum_6", "cum_6h"),
            ("Rain_cum_12", "cum_12h"),
            ("Rain_cum_24", "cum_24h"),
            ("Rain_cum_48", "cum_48h"),
            ("Rain_cum_72", "cum_72h"),
        ],
    },
    {
        "title": "Air Temperature (°C)",
        "ylabel": "Temperature (°C)",
        "ylim": (-5.0, 40.0),
        "ystep": 10.0,
        "cols": [
            ("temperature_c", "temperature_c"),
        ],
    },
    {
        "title": "Cyclical Hour Encoding",
        "ylabel": "Encoded Value",
        "ylim": (-1.15, 1.15),
        "ystep": 0.5,
        "cols": [
            ("Hour_sin", "Hour_sin"),
            ("Hour_cos", "Hour_cos"),
        ],
    },
]


def compute_tukey_stats(series: pd.Series) -> Dict[str, object]:
    """Compute Tukey box plot statistics (Q1, median, Q3, 1.5*IQR whiskers, mean, outliers)."""
    s = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    q1, med, q3 = np.quantile(s, [0.25, 0.50, 0.75])
    iqr = float(q3 - q1)
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    in_fence = s[(s >= lo_fence) & (s <= hi_fence)]
    w_lo = float(in_fence.min()) if len(in_fence) > 0 else float(q1)
    w_hi = float(in_fence.max()) if len(in_fence) > 0 else float(q3)
    outliers = s[(s < lo_fence) | (s > hi_fence)]
    return {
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
        "outliers": outliers,
        "n_outliers": int(len(outliers)),
    }


def plot_with_matplotlib(df: pd.DataFrame, stats_map: Dict[str, dict], out_path: Path) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 2, figsize=(16, 13.5), dpi=160)
    use_tick_labels = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9)

    for ax, spec in zip(axes.flat, PANEL_SPECS):
        cols = [c for c, _ in spec["cols"]]
        labels = [lbl for _, lbl in spec["cols"]]
        data = [pd.to_numeric(df[c], errors="coerce").dropna().to_numpy() for c in cols]

        bp_kwargs = dict(
            patch_artist=True,
            showmeans=True,
            widths=0.52,
            meanprops={
                "marker": "D",
                "markerfacecolor": "#f59e0b",
                "markeredgecolor": "#78350f",
                "markersize": 4.5,
                "zorder": 4,
            },
            medianprops={"color": "#dc2626", "linewidth": 1.8, "zorder": 5},
            boxprops={"facecolor": "#bfdbfe", "edgecolor": "#1d4ed8", "linewidth": 1.3},
            whiskerprops={"color": "#334155", "linewidth": 1.2},
            capprops={"color": "#334155", "linewidth": 1.2},
            flierprops={
                "marker": "o",
                "markersize": 3.2,
                "markerfacecolor": "#475569",
                "markeredgecolor": "#1e293b",
                "markeredgewidth": 0.3,
                "alpha": 0.55,
            },
        )
        if use_tick_labels:
            bp_kwargs["tick_labels"] = labels
        else:
            bp_kwargs["labels"] = labels

        ax.boxplot(data, **bp_kwargs)

        ymin, ymax = spec["ylim"]
        if ymin < 0 < ymax:
            ax.axhline(0.0, color="#94a3b8", linewidth=0.9, zorder=1)

        ax.set_title(spec["title"], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_ylabel(spec["ylabel"], fontsize=9.5)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=9)
        ax.tick_params(axis="y", labelsize=9)

        # Annotate outlier count in a clean header band above ymax (by expanding top margin slightly)
        if any(stats_map[c]["n_outliers"] > 0 for c in cols):
            span = ymax - ymin
            ax.set_ylim(ymin, ymax + 0.08 * span)
            for idx, c in enumerate(cols, start=1):
                n_out = stats_map[c]["n_outliers"]
                if n_out > 0:
                    ax.text(
                        idx,
                        ymax + 0.025 * span,
                        f"out: {n_out:,}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color="#475569",
                    )

    legend_handles = [
        Patch(facecolor="#bfdbfe", edgecolor="#1d4ed8", linewidth=1.3, label="IQR (Q1–Q3)"),
        Line2D([0], [0], color="#dc2626", linewidth=1.8, label="Median"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#f59e0b", markeredgecolor="#78350f", markersize=5.5, label="Mean"),
        Line2D([0], [0], color="#334155", linewidth=1.2, label="1.5×IQR Whiskers"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#64748b", markersize=4.5, alpha=0.6, label="Outliers (count annotated)"),
    ]
    fig.suptitle(
        f"Box Plots of All Numeric Features in {INPUT_CSV.name} (n = {len(df):,} rows, 26 features)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=5,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path)
    plt.close(fig)


def plot_with_pillow(df: pd.DataFrame, stats_map: Dict[str, dict], out_path: Path) -> None:
    """Render a crisp 2x supersampled 3x2 Tukey box plot dashboard using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    w, h = 1600 * scale, 1320 * scale
    img = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    odraw = ImageDraw.Draw(overlay)

    def load_font(size: int, bold: bool = False):
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
        for fp in candidates:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size * scale)
        return ImageFont.load_default()

    f_suptitle = load_font(22, bold=True)
    f_subtitle = load_font(12)
    f_panel = load_font(14, bold=True)
    f_axis = load_font(11, bold=True)
    f_tick = load_font(10)
    f_small = load_font(9)
    f_legend = load_font(11)

    # Header
    suptitle = f"Box Plots of All Numeric Features in {INPUT_CSV.name}"
    sb = draw.textbbox((0, 0), suptitle, font=f_suptitle)
    draw.text(((w - (sb[2] - sb[0])) / 2, 16 * scale), suptitle, fill="#0f172a", font=f_suptitle)

    subnote = f"Rows: {len(df):,}  |  Numeric columns: 26  |  Whiskers: 1.5 x IQR Tukey bounds  |  Grouped by unit/scale"
    snb = draw.textbbox((0, 0), subnote, font=f_subtitle)
    draw.text(((w - (snb[2] - snb[0])) / 2, 46 * scale), subnote, fill="#475569", font=f_subtitle)

    # Legend bar
    ly = 72 * scale
    lw, lh = 760 * scale, 28 * scale
    lx = (w - lw) / 2
    draw.rectangle([(lx, ly), (lx + lw, ly + lh)], fill="#f8fafc", outline="#cbd5e1", width=1 * scale)

    # Legend item 1: IQR Box
    draw.rectangle([(lx + 18 * scale, ly + 7 * scale), (lx + 38 * scale, ly + 21 * scale)], fill="#bfdbfe", outline="#1d4ed8", width=2 * scale)
    draw.text((lx + 46 * scale, ly + 7 * scale), "IQR (Q1-Q3)", fill="#0f172a", font=f_legend)

    # Legend item 2: Median
    draw.line([(lx + 150 * scale, ly + 14 * scale), (lx + 178 * scale, ly + 14 * scale)], fill="#dc2626", width=3 * scale)
    draw.text((lx + 186 * scale, ly + 7 * scale), "Median", fill="#0f172a", font=f_legend)

    # Legend item 3: Mean diamond
    mx, my = lx + 272 * scale, ly + 14 * scale
    mr = 5 * scale
    draw.polygon([(mx, my - mr), (mx + mr, my), (mx, my + mr), (mx - mr, my)], fill="#f59e0b", outline="#78350f")
    draw.text((lx + 284 * scale, ly + 7 * scale), "Mean", fill="#0f172a", font=f_legend)

    # Legend item 4: Whisker
    wx = lx + 356 * scale
    draw.line([(wx, ly + 6 * scale), (wx, ly + 22 * scale)], fill="#334155", width=2 * scale)
    draw.line([(wx - 6 * scale, ly + 6 * scale), (wx + 6 * scale, ly + 6 * scale)], fill="#334155", width=2 * scale)
    draw.line([(wx - 6 * scale, ly + 22 * scale), (wx + 6 * scale, ly + 22 * scale)], fill="#334155", width=2 * scale)
    draw.text((lx + 372 * scale, ly + 7 * scale), "1.5xIQR Whiskers", fill="#0f172a", font=f_legend)

    # Legend item 5: Outliers
    ox, oy = lx + 518 * scale, ly + 14 * scale
    orr = 3.5 * scale
    draw.ellipse([(ox - orr, oy - orr), (ox + orr, oy + orr)], fill="#64748b", outline="#334155", width=1 * scale)
    draw.text((lx + 530 * scale, ly + 7 * scale), "Outliers (annotated count)", fill="#0f172a", font=f_legend)

    # Panel grid geometry (3 rows x 2 cols)
    top_y = 132 * scale
    bot_margin = 54 * scale
    left_margin = 92 * scale
    right_margin = 34 * scale
    col_gap = 92 * scale
    row_gap = 78 * scale

    n_rows, n_cols = 3, 2
    panel_w = (w - left_margin - right_margin - col_gap) / n_cols
    panel_h = (h - top_y - bot_margin - row_gap * (n_rows - 1)) / n_rows

    for p_idx, spec in enumerate(PANEL_SPECS):
        r_idx, c_idx = divmod(p_idx, n_cols)
        px0 = left_margin + c_idx * (panel_w + col_gap)
        py0 = top_y + r_idx * (panel_h + row_gap)
        px1 = px0 + panel_w
        py1 = py0 + panel_h

        # Panel title
        draw.text((px0, py0 - 24 * scale), spec["title"], fill="#0f172a", font=f_panel)

        ymin, ymax = spec["ylim"]
        ystep = spec["ystep"]

        def to_y(val: float) -> float:
            return py1 - ((val - ymin) / (ymax - ymin)) * panel_h

        # Horizontal gridlines & Y ticks
        first_tick = np.ceil(ymin / ystep) * ystep
        for yt in np.arange(first_tick, ymax + 1e-9, ystep):
            gy = to_y(float(yt))
            if py0 <= gy <= py1:
                is_zero = abs(yt) < 1e-9 and ymin < 0 < ymax
                draw.line(
                    [(px0, gy), (px1, gy)],
                    fill="#cbd5e1" if is_zero else "#e2e8f0",
                    width=(2 if is_zero else 1) * scale,
                )
                lbl = f"{yt:.1f}" if ystep < 1.0 else f"{yt:.0f}"
                bb = draw.textbbox((0, 0), lbl, font=f_tick)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                draw.text((px0 - 8 * scale - tw, gy - th / 2), lbl, fill="#334155", font=f_tick)

        # Y-axis label
        ylbl = spec["ylabel"]
        yb = draw.textbbox((0, 0), ylbl, font=f_axis)
        y_im = Image.new("RGBA", (yb[2] - yb[0] + 10, yb[3] - yb[1] + 10), (255, 255, 255, 0))
        ImageDraw.Draw(y_im).text((5, 5), ylbl, fill="#1e293b", font=f_axis)
        y_rot = y_im.rotate(90, expand=True)
        img.paste(y_rot, (int(px0 - 68 * scale), int(py0 + (panel_h - y_rot.height) / 2)), y_rot)

        # Panel border
        draw.rectangle([(px0, py0), (px1, py1)], outline="#475569", width=2 * scale)

        cols_spec = spec["cols"]
        n_boxes = len(cols_spec)
        slot_w = panel_w / max(n_boxes, 1)
        box_w = min(slot_w * 0.54, 72 * scale)
        cap_w = box_w * 0.48

        for b_idx, (col_name, short_lbl) in enumerate(cols_spec):
            st = stats_map[col_name]
            cx = px0 + (b_idx + 0.5) * slot_w

            # Vertical gridline guide behind box
            draw.line([(cx, py0), (cx, py1)], fill="#f1f5f9", width=1 * scale)

            y_wlo = to_y(st["w_lo"])
            y_whi = to_y(st["w_hi"])
            y_q1 = to_y(st["q1"])
            y_med = to_y(st["med"])
            y_mean = to_y(st["mean"])
            y_q3 = to_y(st["q3"])

            # Whisker stems & caps
            draw.line([(cx, y_whi), (cx, y_q3)], fill="#334155", width=2 * scale)
            draw.line([(cx, y_q1), (cx, y_wlo)], fill="#334155", width=2 * scale)
            draw.line([(cx - cap_w / 2, y_whi), (cx + cap_w / 2, y_whi)], fill="#334155", width=2 * scale)
            draw.line([(cx - cap_w / 2, y_wlo), (cx + cap_w / 2, y_wlo)], fill="#334155", width=2 * scale)

            # Outliers drawn on semi-transparent overlay (deduplicated per pixel y for crispness)
            if st["n_outliers"] > 0:
                out_px_ys = sorted({int(round(to_y(float(ov)))) for ov in st["outliers"]})
                rad = 2.6 * scale
                for py in out_px_ys:
                    if py0 + 2 <= py <= py1 - 2:
                        odraw.ellipse(
                            [(cx - rad, py - rad), (cx + rad, py + rad)],
                            fill=(100, 116, 139, 130),
                            outline=(51, 65, 85, 190),
                            width=1 * scale,
                        )

            # IQR Box (ensure at least 2px height when Q1 == Q3, e.g. rainfall_mm / Rain_roll_mean_*)
            box_top = min(y_q3, y_q1)
            box_bot = max(y_q3, y_q1)
            if box_bot - box_top < 2 * scale:
                box_top -= 1 * scale
                box_bot += 1 * scale
            draw.rectangle(
                [(cx - box_w / 2, box_top), (cx + box_w / 2, box_bot)],
                fill="#bfdbfe",
                outline="#1d4ed8",
                width=2 * scale,
            )

            # Median line
            draw.line(
                [(cx - box_w / 2, y_med), (cx + box_w / 2, y_med)],
                fill="#dc2626",
                width=3 * scale,
            )

            # Mean diamond
            dr = 4.5 * scale
            draw.polygon(
                [(cx, y_mean - dr), (cx + dr, y_mean), (cx, y_mean + dr), (cx - dr, y_mean)],
                fill="#f59e0b",
                outline="#78350f",
            )

            # Annotate outlier count or median concisely inside top of slot when helpful
            if st["n_outliers"] > 0:
                out_lbl = f"out:{st['n_outliers']:,}"
                ob = draw.textbbox((0, 0), out_lbl, font=f_small)
                ow = ob[2] - ob[0]
                draw.text((cx - ow / 2, py0 + 5 * scale), out_lbl, fill="#475569", font=f_small)

            # X tick mark + label
            draw.line([(cx, py1), (cx, py1 + 5 * scale)], fill="#475569", width=1 * scale)
            xb = draw.textbbox((0, 0), short_lbl, font=f_tick)
            xw = xb[2] - xb[0]
            draw.text((cx - xw / 2, py1 + 9 * scale), short_lbl, fill="#1e293b", font=f_tick)

    # Composite outlier layer cleanly onto main canvas
    img = Image.alpha_composite(img, overlay).convert("RGB")
    final_img = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG")


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    numeric_cols = [c for c in df.columns if c != "timestamp"]
    stats_map = {c: compute_tukey_stats(df[c]) for c in numeric_cols}

    # Verify every numeric column in final.csv is included in PANEL_SPECS
    plotted_cols = [c for spec in PANEL_SPECS for c, _ in spec["cols"]]
    assert set(plotted_cols) == set(numeric_cols), (
        f"Mismatch between plotted cols and numeric cols: {set(numeric_cols) ^ set(plotted_cols)}"
    )

    try:
        plot_with_matplotlib(df, stats_map, OUTPUT_PNG)
    except ImportError:
        plot_with_pillow(df, stats_map, OUTPUT_PNG)

    summary_rows = []
    for c in numeric_cols:
        st = stats_map[c]
        summary_rows.append(
            {
                "column": c,
                "nans": st["nans"],
                "min": round(st["min"], 3),
                "q1": round(st["q1"], 3),
                "median": round(st["med"], 3),
                "mean": round(st["mean"], 3),
                "q3": round(st["q3"], 3),
                "max": round(st["max"], 3),
                "outliers": st["n_outliers"],
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved box plots to: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
