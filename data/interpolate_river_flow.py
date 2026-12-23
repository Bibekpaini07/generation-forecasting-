"""Time-based linear interpolation of daily river_flow_cms to hourly resolution."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "merged_hydropower_timeseries.csv"
OUTPUT_CSV = BASE_DIR / "merged_hydropower_timeseries_interpolated.csv"
PLOT_PATH = BASE_DIR / "flow_check.png"

PLOT_STATION = "Khimti"
PLOT_MONTH = "2026-07"


def interpolate_station_flow(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by (hydropower, timestamp), interpolate river_flow_cms in time per station,
    fill edge rows with nearest observed values, and add provenance flags."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    df["river_flow_cms"] = pd.to_numeric(df["river_flow_cms"], errors="coerce")

    # Sort deterministically by station then timestamp before any group operations.
    df = df.sort_values(["hydropower", "timestamp"], kind="mergesort").reset_index(drop=True)

    orig_flow = df["river_flow_cms"].copy()
    orig_obs_mask = orig_flow.notna()

    # Classify each row prior to filling so observed / interpolated / edge_filled are explicit.
    obs_ts = df["timestamp"].where(orig_obs_mask)
    first_obs_ts = obs_ts.groupby(df["hydropower"], sort=False).transform("min")
    last_obs_ts = obs_ts.groupby(df["hydropower"], sort=False).transform("max")

    df["flow_is_observed"] = orig_obs_mask.astype(bool)
    df["flow_fill_type"] = np.select(
        [
            orig_obs_mask,
            (~orig_obs_mask) & ((df["timestamp"] < first_obs_ts) | (df["timestamp"] > last_obs_ts)),
        ],
        ["observed", "edge_filled"],
        default="interpolated",
    )

    # Index by timestamp so interpolate(method="time") uses actual elapsed time (respecting gaps).
    df_indexed = df.set_index("timestamp")
    df["river_flow_cms"] = (
        df_indexed.groupby("hydropower", sort=False)["river_flow_cms"]
        .transform(lambda s: s.interpolate(method="time", limit_direction="both"))
        .to_numpy()
    )

    return df, orig_flow


def validate_interpolation(df: pd.DataFrame, orig_flow: pd.Series, raw_sorted: pd.DataFrame) -> None:
    """Run and print all required validation checks."""
    print("=== 1. Missing (NaN) river_flow_cms per station: BEFORE vs AFTER ===")
    before_nans = orig_flow.isna().groupby(df["hydropower"], sort=False).sum()
    after_nans = df["river_flow_cms"].isna().groupby(df["hydropower"], sort=False).sum()
    nan_summary = pd.DataFrame({"nans_before": before_nans, "nans_after": after_nans})
    print(nan_summary.to_string())
    assert int(after_nans.sum()) == 0, "Found remaining NaNs in river_flow_cms!"

    print("\n=== 2. Row counts by flow_fill_type per station ===")
    type_counts = (
        df.groupby(["hydropower", "flow_fill_type"], sort=False)
        .size()
        .unstack(fill_value=0)[["observed", "interpolated", "edge_filled"]]
    )
    type_counts["total"] = type_counts.sum(axis=1)
    print(type_counts.to_string())

    # Verify flow_is_observed consistency with flow_fill_type.
    assert (df["flow_is_observed"] == (df["flow_fill_type"] == "observed")).all()

    print("\n=== 3. Check original observed values are unchanged ===")
    obs_mask = df["flow_is_observed"]
    max_obs_diff = float((df.loc[obs_mask, "river_flow_cms"] - orig_flow.loc[obs_mask]).abs().max())
    exact_match = bool((df.loc[obs_mask, "river_flow_cms"] == orig_flow.loc[obs_mask]).all())
    print(f"Original observed rows checked: {int(obs_mask.sum())}")
    print(f"All original values exactly unchanged: {exact_match} (max |diff| = {max_obs_diff:.3e})")
    assert exact_match, "Original observed values were modified!"

    print("\n=== 4. Check interpolated values lie between neighbouring daily values (and respect time spacing) ===")
    tol = 1e-12
    total_interp_checked = 0
    max_linear_err = 0.0
    for station, grp in df.groupby("hydropower", sort=False):
        grp = grp.reset_index(drop=True)
        obs_idx = grp.index[grp["flow_is_observed"]].to_numpy()
        assert len(obs_idx) >= 2
        for k in range(len(obs_idx) - 1):
            i0, i1 = obs_idx[k], obs_idx[k + 1]
            v0 = grp.loc[i0, "river_flow_cms"]
            v1 = grp.loc[i1, "river_flow_cms"]
            t0 = grp.loc[i0, "timestamp"]
            t1 = grp.loc[i1, "timestamp"]
            lo, hi = min(v0, v1), max(v0, v1)
            seg = grp.iloc[i0 + 1 : i1]
            assert (seg["flow_fill_type"] == "interpolated").all()
            vals = seg["river_flow_cms"]
            assert ((vals >= lo - tol) & (vals <= hi + tol)).all(), (
                f"Out-of-bounds interpolated value in {station} between {t0} and {t1}"
            )
            # Also verify exact linear-in-time proportionality (catches irregular timestamp gaps).
            frac = (seg["timestamp"] - t0) / (t1 - t0)
            expected = v0 + (v1 - v0) * frac
            err = float((vals - expected).abs().max())
            max_linear_err = max(max_linear_err, err)
            total_interp_checked += len(seg)

        # Verify edge_filled rows equal the nearest observed value.
        first_v = grp.loc[obs_idx[0], "river_flow_cms"]
        last_v = grp.loc[obs_idx[-1], "river_flow_cms"]
        lead_edges = grp.iloc[: obs_idx[0]]
        trail_edges = grp.iloc[obs_idx[-1] + 1 :]
        assert (lead_edges["flow_fill_type"] == "edge_filled").all()
        assert (trail_edges["flow_fill_type"] == "edge_filled").all()
        assert (lead_edges["river_flow_cms"] == first_v).all()
        assert (trail_edges["river_flow_cms"] == last_v).all()

    print(f"Interpolated rows checked: {total_interp_checked}")
    print(f"All interpolated values lie within [min(left, right), max(left, right)]: True")
    print(f"Max deviation from exact elapsed-time linear interpolation: {max_linear_err:.3e}")

    # Verify all non-flow input columns remain strictly unchanged.
    untouched_cols = [
        c for c in raw_sorted.columns if c not in ("river_flow_cms", "flow_is_observed", "flow_fill_type")
    ]
    for col in untouched_cols:
        if col == "timestamp":
            assert (df[col] == pd.to_datetime(raw_sorted[col])).all(), f"Column {col} changed!"
        else:
            assert (df[col] == raw_sorted[col]).all(), f"Column {col} changed!"
    print("All non-flow columns verified unchanged: True")


def plot_with_matplotlib(sub: pd.DataFrame, out_path: Path, station: str, month: str) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    obs = sub[sub["flow_is_observed"]]
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
    ax.plot(sub["timestamp"], sub["river_flow_cms"], color="#1f77b4", linewidth=1.6, label="Hourly interpolated")
    ax.scatter(obs["timestamp"], obs["river_flow_cms"], color="#d62728", s=28, zorder=5, label="Daily observed (00:00)")
    ax.set_title(f"{station} — River Flow Time-Based Linear Interpolation ({month})")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("River Flow (m³/s)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_with_pillow(sub: pd.DataFrame, out_path: Path, station: str, month: str) -> None:
    """High-resolution supersampled PNG fallback when matplotlib is unavailable."""
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    w, h = 1400 * scale, 700 * scale
    ml, mr, mt, mb = 120 * scale, 50 * scale, 95 * scale, 110 * scale
    pw, ph = w - ml - mr, h - mt - mb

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

    f_title = load_font(20, bold=True)
    f_axis = load_font(15, bold=True)
    f_tick = load_font(12)
    f_legend = load_font(13)

    t_min_dt = sub["timestamp"].min()
    t_max_dt = sub["timestamp"].max()
    t_vals = (sub["timestamp"] - t_min_dt).dt.total_seconds().to_numpy()
    y_vals = sub["river_flow_cms"].to_numpy()
    t_min, t_max = 0.0, float((t_max_dt - t_min_dt).total_seconds())
    y_min_raw, y_max_raw = float(y_vals.min()), float(y_vals.max())
    pad = max((y_max_raw - y_min_raw) * 0.08, 0.5)
    y_min = max(0.0, np.floor((y_min_raw - pad) / 5.0) * 5.0)
    y_max = np.ceil((y_max_raw + pad) / 5.0) * 5.0

    def to_xy(t_sec: float, y: float):
        x_px = ml + (t_sec - t_min) / (t_max - t_min) * pw
        y_px = mt + ph - (y - y_min) / (y_max - y_min) * ph
        return x_px, y_px

    # Gridlines and Y ticks
    y_step = 10.0 if (y_max - y_min) > 40 else 5.0
    y_ticks = np.arange(y_min, y_max + 1e-9, y_step)
    for yt in y_ticks:
        _, py = to_xy(t_min, float(yt))
        draw.line([(ml, py), (ml + pw, py)], fill="#e2e8f0", width=1 * scale)
        label = f"{yt:.0f}"
        bbox = draw.textbbox((0, 0), label, font=f_tick)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((ml - 12 * scale - tw, py - th / 2), label, fill="#334155", font=f_tick)

    # X ticks every 5 days
    start_day = t_min_dt.floor("D")
    end_day = t_max_dt.floor("D")
    tick_days = pd.date_range(start_day, end_day, freq="5D")
    for td in tick_days:
        t_sec = (td - t_min_dt).total_seconds()
        if t_min <= t_sec <= t_max:
            px, _ = to_xy(t_sec, y_min)
            draw.line([(px, mt), (px, mt + ph)], fill="#e2e8f0", width=1 * scale)
            draw.line([(px, mt + ph), (px, mt + ph + 6 * scale)], fill="#475569", width=1 * scale)
            label = td.strftime("%b %d")
            bbox = draw.textbbox((0, 0), label, font=f_tick)
            tw = bbox[2] - bbox[0]
            draw.text((px - tw / 2, mt + ph + 12 * scale), label, fill="#334155", font=f_tick)

    # Plot border
    draw.rectangle([(ml, mt), (ml + pw, mt + ph)], outline="#475569", width=2 * scale)

    # Hourly interpolated line
    pts = [to_xy(float(t), float(y)) for t, y in zip(t_vals, y_vals)]
    draw.line(pts, fill="#1d4ed8", width=2 * scale, joint="curve")

    # Daily observed dots
    obs = sub[sub["flow_is_observed"]]
    r = 6 * scale
    for t_dt, y in zip(obs["timestamp"], obs["river_flow_cms"]):
        px, py = to_xy((t_dt - t_min_dt).total_seconds(), float(y))
        draw.ellipse([(px - r, py - r), (px + r, py + r)], fill="#dc2626", outline="white", width=1 * scale)

    # Title and axis labels
    title = f"{station} — Hourly Time-Interpolated vs Daily Observed River Flow ({month})"
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text((ml + (pw - (tb[2] - tb[0])) / 2, 28 * scale), title, fill="#0f172a", font=f_title)

    xlabel = "Date (July 2026)"
    xb = draw.textbbox((0, 0), xlabel, font=f_axis)
    draw.text((ml + (pw - (xb[2] - xb[0])) / 2, h - 42 * scale), xlabel, fill="#1e293b", font=f_axis)

    ylabel = "River Flow (m3/s)"
    yb = draw.textbbox((0, 0), ylabel, font=f_axis)
    y_img = Image.new("RGBA", (yb[2] - yb[0] + 10, yb[3] - yb[1] + 10), (255, 255, 255, 0))
    ImageDraw.Draw(y_img).text((5, 5), ylabel, fill="#1e293b", font=f_axis)
    y_rot = y_img.rotate(90, expand=True)
    img.paste(y_rot, (24 * scale, int(mt + (ph - y_rot.height) / 2)), y_rot)

    # Legend box in upper left
    lx, ly = ml + 22 * scale, mt + 18 * scale
    lw, lh = 290 * scale, 66 * scale
    draw.rectangle([(lx, ly), (lx + lw, ly + lh)], fill="white", outline="#cbd5e1", width=1 * scale)
    draw.line([(lx + 14 * scale, ly + 20 * scale), (lx + 46 * scale, ly + 20 * scale)], fill="#1d4ed8", width=3 * scale)
    draw.text((lx + 56 * scale, ly + 11 * scale), "Hourly interpolated (time)", fill="#0f172a", font=f_legend)
    lr = 5 * scale
    cx, cy = lx + 30 * scale, ly + 46 * scale
    draw.ellipse([(cx - lr, cy - lr), (cx + lr, cy + lr)], fill="#dc2626", outline="white", width=1 * scale)
    draw.text((lx + 56 * scale, ly + 37 * scale), "Daily observed (00:00)", fill="#0f172a", font=f_legend)

    final_img = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG")


def save_check_plot(df: pd.DataFrame, out_path: Path, station: str = PLOT_STATION, month: str = PLOT_MONTH) -> None:
    mask = (df["hydropower"] == station) & (df["timestamp"].dt.strftime("%Y-%m") == month)
    sub = df.loc[mask].sort_values("timestamp")
    assert len(sub) > 0, f"No rows found for station={station}, month={month}"
    try:
        plot_with_matplotlib(sub, out_path, station, month)
    except ImportError:
        plot_with_pillow(sub, out_path, station, month)


def main() -> None:
    raw = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    raw_sorted = raw.assign(_ts=pd.to_datetime(raw["timestamp"])).sort_values(
        ["hydropower", "_ts"], kind="mergesort"
    ).drop(columns=["_ts"]).reset_index(drop=True)

    df, orig_flow = interpolate_station_flow(raw)
    validate_interpolation(df, orig_flow, raw_sorted)

    df_out = df.copy()
    df_out["timestamp"] = df_out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nSaved interpolated CSV to: {OUTPUT_CSV} ({df_out.shape[0]} rows x {df_out.shape[1]} cols)")

    save_check_plot(df, PLOT_PATH)
    print(f"Saved check plot to: {PLOT_PATH} ({PLOT_STATION}, {PLOT_MONTH})")


if __name__ == "__main__":
    main()
