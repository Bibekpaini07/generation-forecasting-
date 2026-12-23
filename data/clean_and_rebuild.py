"""Clean merged_hydropower_timeseries_interpolated_features.csv and rebuild leak-free features."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "merged_hydropower_timeseries_interpolated_features.csv"
OUTPUT_CSV = BASE_DIR / "final_cleaned.csv"

RAW_COLS = ["generation_power_mw", "rainfall_mm", "river_flow_cms", "temperature_c"]
GEN_LAGS = (1, 2, 24)
ROLL_WINDOWS = (3, 6, 12, 24)
RAIN_CUM_WINDOWS = (6, 12, 24, 48, 72)
FFILL_LIMIT = 3


def compute_segment_features(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free past-only lag, rolling, cumulative, and cyclical features on a 1h segment."""
    g = grp.sort_values("timestamp_dt", kind="mergesort").copy()
    gen = g["generation_power_mw"]
    flow = g["river_flow_cms"]
    rain = g["rainfall_mm"]

    # Lags (strictly past observations t-k)
    for k in GEN_LAGS:
        g[f"G_lag_{k}"] = gen.shift(k)

    # Shift by 1 before every rolling operation so window uses only [t-k, ..., t-1]
    gen_past = gen.shift(1)
    flow_past = flow.shift(1)
    rain_past = rain.shift(1)

    for k in ROLL_WINDOWS:
        g[f"G_roll_mean_{k}"] = gen_past.rolling(window=k, min_periods=k).mean()
        g[f"Flow_roll_mean_{k}"] = flow_past.rolling(window=k, min_periods=k).mean()
        g[f"Rain_roll_mean_{k}"] = rain_past.rolling(window=k, min_periods=k).mean()

    for k in RAIN_CUM_WINDOWS:
        g[f"Rain_cum_{k}"] = rain_past.rolling(window=k, min_periods=k).sum()

    hour = g["timestamp_dt"].dt.hour.astype(float)
    g["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    g["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    return g


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    initial_rows = len(df)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {INPUT_CSV.name}: {df.shape[0]:,} rows x {df.shape[1]} cols")

    # 1. Inspect segments, duplicates, and gaps
    print("\n=== 1. Segment & Gap Check ===")
    for plant, grp in df.groupby("hydropower", sort=False):
        dups = int(grp["timestamp_dt"].duplicated().sum())
        diffs = grp["timestamp_dt"].sort_values().diff().dropna()
        gaps = int((diffs != pd.Timedelta(hours=1)).sum())
        print(
            f"  {plant:22s}: rows={len(grp):,}, dups={dups}, non_1h_gaps={gaps}, "
            f"range={grp['timestamp_dt'].min()} .. {grp['timestamp_dt'].max()}"
        )
        assert dups == 0, f"Duplicate timestamps in {plant}"
        assert gaps == 0, f"Non-1h gap found in {plant}"

    # 2. Pre-rebuild verification against existing engineered features
    existing_feat_cols = (
        [f"G_lag_{k}" for k in GEN_LAGS]
        + [f"G_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Flow_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Rain_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Rain_cum_{k}" for k in RAIN_CUM_WINDOWS]
        + ["Hour_sin", "Hour_cos"]
    )
    recomp_pre = pd.concat(
        [compute_segment_features(grp) for _, grp in df.groupby("hydropower", sort=False)],
        ignore_index=False,
    ).sort_index()

    print("\n=== 2. Pre-Rebuild Feature Consistency Check ===")
    max_pre_diff = 0.0
    total_na_mismatch = 0
    for c in existing_feat_cols:
        na_mis = int((df[c].isna() ^ recomp_pre[c].isna()).sum())
        both = df[c].notna() & recomp_pre[c].notna()
        diff = float((df.loc[both, c] - recomp_pre.loc[both, c]).abs().max())
        total_na_mismatch += na_mis
        max_pre_diff = max(max_pre_diff, diff)
    print(f"  Checked {len(existing_feat_cols)} features: total NaN mismatches={total_na_mismatch}, max |diff|={max_pre_diff:.3e}")
    assert total_na_mismatch == 0 and max_pre_diff < 1e-12

    # Record NaN counts before cleaning
    nans_before = df[RAW_COLS + existing_feat_cols].isna().sum()

    # 3. Record missing target & negative generation rows
    neg_target_mask = df["generation_power_mw"] < 0
    missing_target_mask = df["generation_power_mw"].isna()
    bad_target_mask = missing_target_mask | neg_target_mask

    print("\n=== 3. Target Removal Recording ===")
    print(f"  Originally missing generation_power_mw rows : {int(missing_target_mask.sum())}")
    print(f"  Negative generation_power_mw (< 0) rows     : {int(neg_target_mask.sum())}")
    print(f"  Total target rows flagged for removal       : {int(bad_target_mask.sum())}")

    # Set negative generation values to NaN so they never contaminate lags/rolling windows
    df_clean = df.copy()
    df_clean.loc[neg_target_mask, "generation_power_mw"] = np.nan

    # 4. Forward-fill raw columns within each segment up to 3 consecutive hours
    print(f"\n=== 4. Per-Segment Forward Fill (limit={FFILL_LIMIT}) ===")
    for col in RAW_COLS:
        before_na = int(df_clean[col].isna().sum())
        df_clean[col] = df_clean.groupby("hydropower", sort=False)[col].ffill(limit=FFILL_LIMIT)
        after_na = int(df_clean[col].isna().sum())
        print(f"  {col:22s}: NaNs {before_na} -> {after_na} (filled {before_na - after_na})")

    # 5. Recompute all lag, rolling, and cumulative features from filled raw columns
    df_rebuilt = pd.concat(
        [compute_segment_features(grp) for _, grp in df_clean.groupby("hydropower", sort=False)],
        ignore_index=False,
    ).sort_index()

    # 7. Check collinearity between Rain_cum_{6,12,24} and k * Rain_roll_mean_{6,12,24}
    print("\n=== 5. Collinearity Check (Rain_cum_k vs k * Rain_roll_mean_k) ===")
    cols_to_drop = []
    for k in (6, 12, 24):
        c_cum = f"Rain_cum_{k}"
        c_mean = f"Rain_roll_mean_{k}"
        same_na = bool((df_rebuilt[c_cum].isna() == df_rebuilt[c_mean].isna()).all())
        valid = df_rebuilt[c_cum].notna()
        max_d = float((df_rebuilt.loc[valid, c_cum] - k * df_rebuilt.loc[valid, c_mean]).abs().max())
        is_exact = same_na and max_d < 1e-12
        print(f"  {c_cum} == {k} * {c_mean}: {is_exact} (max |diff|={max_d:.3e})")
        if is_exact:
            cols_to_drop.append(c_cum)

    if cols_to_drop:
        print(f"  Dropping redundant columns: {cols_to_drop}")
        df_rebuilt = df_rebuilt.drop(columns=cols_to_drop)

    final_feat_cols = [c for c in existing_feat_cols if c not in cols_to_drop]

    # 6. Drop rows with missing/negative recorded target, then rows still missing any feature
    after_target_drop = df_rebuilt.loc[~bad_target_mask].copy()
    after_feat_drop = after_target_drop.dropna(subset=RAW_COLS + final_feat_cols).copy()

    # Verify zero remaining NaNs, zero negative generation, zero negative lags/rolling
    assert int(after_feat_drop[RAW_COLS + final_feat_cols].isna().sum().sum()) == 0
    assert (after_feat_drop["generation_power_mw"] >= 0).all()
    assert (after_feat_drop["G_lag_1"] >= 0).all()
    assert (after_feat_drop["G_lag_2"] >= 0).all()
    assert (after_feat_drop["G_lag_24"] >= 0).all()
    assert (after_feat_drop["G_roll_mean_3"] >= 0).all()
    assert (after_feat_drop["G_roll_mean_6"] >= 0).all()
    assert (after_feat_drop["G_roll_mean_12"] >= 0).all()
    assert (after_feat_drop["G_roll_mean_24"] >= 0).all()

    # Save cleaned CSV (drop helper timestamp_dt column)
    df_save = after_feat_drop.drop(columns=["timestamp_dt"]).reset_index(drop=True)
    df_save.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\n=== 6. Row Counts Before & After ===")
    print(f"  Initial rows                              : {initial_rows:,}")
    print(f"  After dropping missing/negative targets   : {len(after_target_drop):,} (-{initial_rows - len(after_target_drop):,})")
    print(f"  After dropping rows with any NaN feature  : {len(df_save):,} (-{len(after_target_drop) - len(df_save):,})")
    print(f"  Total removed                             : {initial_rows - len(df_save):,}")
    print("\n  Final rows per hydropower:")
    for plant, cnt in df_save.groupby("hydropower", sort=False).size().items():
        print(f"    {plant:22s}: {cnt:,}")

    print("\n=== 7. NaN Counts Before vs After ===")
    nans_after = df_save[RAW_COLS + final_feat_cols].isna().sum()
    summary = pd.DataFrame({
        "nans_before": nans_before.loc[RAW_COLS + final_feat_cols],
        "nans_after": nans_after,
    })
    print(summary.to_string())

    print(f"\nSaved cleaned CSV: {OUTPUT_CSV} ({df_save.shape[0]:,} rows x {df_save.shape[1]} cols)")
    print(f"Min generation_power_mw: {df_save['generation_power_mw'].min():.6f}, Max: {df_save['generation_power_mw'].max():.6f}")
    print(f"Min rainfall_mm: {df_save['rainfall_mm'].min():.3f}, Max: {df_save['rainfall_mm'].max():.3f} (outliers preserved)")


if __name__ == "__main__":
    main()
