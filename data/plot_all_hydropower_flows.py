"""Plot hourly interpolated vs daily observed river flow for all hydropower plants."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "merged_hydropower_timeseries_interpolated.csv"
OUT_PNG = BASE_DIR / "all_hydropower_flow_comparison.png"

PLANT_ORDER = [
    "Likhu IV",
    "Lower Solu 82 MW",
    "Khimti",
    "Solu Dudh Koshi 86 MW",
]
ZOOM_MONTH = "2026-07"


def _nice_bounds(y_vals: np.ndarray) -> tuple[float, float, float]:
    ymin_raw, ymax_raw = float(y_vals.min()), float(y_vals.max())
    span = max(ymax_raw - ymin_raw, 1.0)
    pad = span * 0.08
    if span <= 10:
        step = 2.0
    elif span <= 30:
        step = 5.0
    elif span <= 70:
        step = 15.0
    else:
        step = 20.0
    ymin = max(0.0, np.floor((ymin_raw - pad) / step) * step)
    ymax = np.ceil((ymax_raw + pad) / step) * step
    return ymin, ymax, step


def plot_with_matplotlib(df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(len(PLANT_ORDER), 2, figsize=(16, 13), dpi=150)
    for row_idx, plant in enumerate(PLANT_ORDER):
        sub = df[df["hydropower"] == plant].sort_values("timestamp")
        obs = sub[sub["flow_is_observed"]]
        sub_z = sub[sub["timestamp"].dt.strftime("%Y-%m") == ZOOM_MONTH]
        obs_z = sub_z[sub_z["flow_is_observed"]]

        river = sub["river"].iloc[0]
        station = sub["station"].iloc[0]

        for col_idx, (df_line, df_pts, title_suffix) in enumerate([
            (sub, obs, "Full Period (Jun 2025 – Aug 2026)"),
            (sub_z, obs_z, f"Zoomed ({ZOOM_MONTH})"),
        ]):
            ax = axes[row_idx, col_idx]
            ax.plot(df_line["timestamp"], df_line["river_flow_cms"], color="#1d4ed8", linewidth=1.3, label="Hourly interpolated")
            ax.scatter(
                df_pts["timestamp"],
                df_pts["river_flow_cms"],
                color="#dc2626",
                s=10 if col_idx == 0 else 24,
                zorder=5,
                label="Daily observed (00:00)",
            )
            ax.set_title(f"{plant} ({river}, {station}) — {title_suffix}", fontsize=10, fontweight="bold")
            ax.set_ylabel("Flow (m³/s)", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.35)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper left", fontsize=8)
            if col_idx == 0:
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
            else:
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.suptitle(
        "All Hydropower Plants — Hourly Time-Interpolated vs Daily Observed River Flow",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path)
    plt.close(fig)


def plot_with_pillow(df: pd.DataFrame, out_path: Path) -> None:
    """Render a crisp 4x2 multi-panel chart (full timeline + 1-month zoom per plant)."""
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    w, h = 1600 * scale, 1280 * scale
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)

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
    f_subtitle = load_font(13)
    f_panel = load_font(14, bold=True)
    f_axis = load_font(12, bold=True)
    f_tick = load_font(11)
    f_legend = load_font(12)

    # Overall title + legend header
    suptitle = "All Hydropower Plants: Hourly Time-Interpolated vs Daily Observed River Flow"
    sb = draw.textbbox((0, 0), suptitle, font=f_suptitle)
    draw.text(((w - (sb[2] - sb[0])) / 2, 18 * scale), suptitle, fill="#0f172a", font=f_suptitle)

    subnote = "Left: Full timeline (2025-06-26 to 2026-08-25)  |  Right: July 2026 zoom showing daily 00:00 observations and linear segments"
    snb = draw.textbbox((0, 0), subnote, font=f_subtitle)
    draw.text(((w - (snb[2] - snb[0])) / 2, 48 * scale), subnote, fill="#475569", font=f_subtitle)

    # Top centered legend strip
    leg_y = 76 * scale
    leg_w, leg_h = 460 * scale, 30 * scale
    leg_x = (w - leg_w) / 2
    draw.rectangle([(leg_x, leg_y), (leg_x + leg_w, leg_y + leg_h)], fill="#f8fafc", outline="#cbd5e1", width=1 * scale)
    draw.line([(leg_x + 18 * scale, leg_y + 15 * scale), (leg_x + 56 * scale, leg_y + 15 * scale)], fill="#1d4ed8", width=3 * scale)
    draw.text((leg_x + 66 * scale, leg_y + 7 * scale), "Hourly interpolated (time)", fill="#0f172a", font=f_legend)
    lr = 4.5 * scale
    cx, cy = leg_x + 258 * scale, leg_y + 15 * scale
    draw.ellipse([(cx - lr, cy - lr), (cx + lr, cy + lr)], fill="#dc2626", outline="white", width=1 * scale)
    draw.text((leg_x + 272 * scale, leg_y + 7 * scale), "Daily observed (00:00)", fill="#0f172a", font=f_legend)

    # Panel grid geometry (4 rows x 2 cols)
    top_y = 142 * scale
    bot_margin = 36 * scale
    left_margin = 84 * scale
    right_margin = 36 * scale
    col_gap = 78 * scale
    row_gap = 64 * scale

    n_rows, n_cols = len(PLANT_ORDER), 2
    panel_w = (w - left_margin - right_margin - col_gap) / n_cols
    panel_h = (h - top_y - bot_margin - row_gap * (n_rows - 1)) / n_rows

    for r_idx, plant in enumerate(PLANT_ORDER):
        sub_full = df[df["hydropower"] == plant].sort_values("timestamp")
        sub_zoom = sub_full[sub_full["timestamp"].dt.strftime("%Y-%m") == ZOOM_MONTH].sort_values("timestamp")
        river = sub_full["river"].iloc[0]
        station = sub_full["station"].iloc[0]

        for c_idx, (sub, is_zoom) in enumerate([(sub_full, False), (sub_zoom, True)]):
            px0 = left_margin + c_idx * (panel_w + col_gap)
            py0 = top_y + r_idx * (panel_h + row_gap)
            px1 = px0 + panel_w
            py1 = py0 + panel_h

            # Panel title
            title_txt = (
                f"{plant} ({river}, {station}) — Full Timeline"
                if not is_zoom
                else f"{plant} — July 2026 Zoom"
            )
            if plant == "Solu Dudh Koshi 86 MW" and not is_zoom:
                title_txt = f"{plant} ({river}) — Full [matches Lower Solu flow]"
            draw.text((px0, py0 - 22 * scale), title_txt, fill="#0f172a", font=f_panel)

            t_min_dt = sub["timestamp"].min()
            t_max_dt = sub["timestamp"].max()
            t_vals = (sub["timestamp"] - t_min_dt).dt.total_seconds().to_numpy()
            y_vals = sub["river_flow_cms"].to_numpy()
            t_span = float((t_max_dt - t_min_dt).total_seconds())
            ymin, ymax, ystep = _nice_bounds(y_vals)

            def to_xy(t_sec: float, y: float):
                x = px0 + (t_sec / t_span) * panel_w
                yy = py1 - ((y - ymin) / (ymax - ymin)) * panel_h
                return x, yy

            # Horizontal gridlines & Y ticks
            for yt in np.arange(ymin, ymax + 1e-9, ystep):
                _, gy = to_xy(0.0, float(yt))
                draw.line([(px0, gy), (px1, gy)], fill="#e2e8f0", width=1 * scale)
                lbl = f"{yt:.0f}"
                bb = draw.textbbox((0, 0), lbl, font=f_tick)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                draw.text((px0 - 8 * scale - tw, gy - th / 2), lbl, fill="#334155", font=f_tick)

            # Vertical gridlines & X ticks
            if not is_zoom:
                ticks = pd.date_range("2025-07-01", "2026-08-01", freq="2MS")
                fmt = "%b %y"
            else:
                ticks = pd.date_range(t_min_dt.floor("D"), t_max_dt.floor("D"), freq="5D")
                fmt = "%b %d"

            for td in ticks:
                ts_sec = (td - t_min_dt).total_seconds()
                if 0.0 <= ts_sec <= t_span:
                    gx, _ = to_xy(ts_sec, ymin)
                    draw.line([(gx, py0), (gx, py1)], fill="#e2e8f0", width=1 * scale)
                    draw.line([(gx, py1), (gx, py1 + 4 * scale)], fill="#475569", width=1 * scale)
                    lbl = td.strftime(fmt)
                    bb = draw.textbbox((0, 0), lbl, font=f_tick)
                    tw = bb[2] - bb[0]
                    draw.text((gx - tw / 2, py1 + 8 * scale), lbl, fill="#334155", font=f_tick)

            # Panel border
            draw.rectangle([(px0, py0), (px1, py1)], outline="#475569", width=1 * scale)

            # Y-axis label on left column panels
            if c_idx == 0:
                ylbl = "Flow (m3/s)"
                yb = draw.textbbox((0, 0), ylbl, font=f_axis)
                y_im = Image.new("RGBA", (yb[2] - yb[0] + 10, yb[3] - yb[1] + 10), (255, 255, 255, 0))
                ImageDraw.Draw(y_im).text((5, 5), ylbl, fill="#1e293b", font=f_axis)
                y_rot = y_im.rotate(90, expand=True)
                img.paste(y_rot, (int(12 * scale), int(py0 + (panel_h - y_rot.height) / 2)), y_rot)

            # Hourly interpolated line
            pts = [to_xy(float(t), float(y)) for t, y in zip(t_vals, y_vals)]
            draw.line(pts, fill="#1d4ed8", width=int((2 if is_zoom else 1.5) * scale), joint="curve")

            # Daily observed dots
            obs = sub[sub["flow_is_observed"]]
            dot_r = (4.2 if is_zoom else 2.2) * scale
            for t_dt, y in zip(obs["timestamp"], obs["river_flow_cms"]):
                dx, dy = to_xy((t_dt - t_min_dt).total_seconds(), float(y))
                draw.ellipse(
                    [(dx - dot_r, dy - dot_r), (dx + dot_r, dy + dot_r)],
                    fill="#dc2626",
                    outline="white",
                    width=max(1, int(0.6 * scale)),
                )

    final_img = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG")


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    try:
        plot_with_matplotlib(df, OUT_PNG)
    except ImportError:
        plot_with_pillow(df, OUT_PNG)
    print(f"Saved multi-plant river flow plot to: {OUT_PNG}")


if __name__ == "__main__":
    main()
