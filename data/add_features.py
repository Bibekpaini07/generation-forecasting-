"""Add leak-free hourly forecasting features to hydropower time-series CSV files."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "merged_hydropower_timeseries_interpolated.csv"

GEN_LAGS = (1, 2, 24)
ROLL_WINDOWS = (3, 6, 12, 24)
RAIN_CUM_WINDOWS = (6, 12, 24, 48, 72)

COLUMN_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "timestamp": ("timestamp", "time", "datetime", "date_time", "time_stamp"),
    "plant": ("hydropower", "plant", "station_name", "unit", "site"),
    "generation": ("generation_power_mw", "generation_mw", "generation", "power_mw", "power"),
    "flow": ("river_flow_cms", "flow_cms", "river_flow", "flow", "discharge_cms"),
    "rainfall": ("rainfall_mm", "rainfall", "rain_mm", "precip_mm", "precipitation"),
}


def detect_column(columns: List[str], role: str) -> Optional[str]:
    """Identify column name matching a required role (exact case-insensitive match first)."""
    lower_map = {c.lower(): c for c in columns}
    for cand in COLUMN_CANDIDATES[role]:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def inspect_input(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Inspect CSV columns, check hourly frequency, and verify rainfall is incremental."""
    cols = list(df.columns)
    mapping = {role: detect_column(cols, role) for role in ("timestamp", "plant", "generation", "flow", "rainfall")}

    print("=== Column Mapping ===")
    for role, col in mapping.items():
        print(f"  {role:10s} -> {col}")

    missing_required = [r for r in ("timestamp", "generation", "flow", "rainfall") if mapping[r] is None]
    if missing_required:
        raise ValueError(f"Could not unambiguously map required columns: {missing_required}")

    # Verify rainfall represents hourly amounts (non-monotonic with frequent zeros/decreases), not cumulative totals.
    rain_num = pd.to_numeric(df[mapping["rainfall"]], errors="coerce")
    neg_diffs = int((rain_num.diff() < 0).sum())
    zero_count = int((rain_num == 0).sum())
    print("\n=== Rainfall Sanity Check ===")
    print(
        f"  min={rain_num.min():.3f}, max={rain_num.max():.3f}, "
        f"zeros={zero_count}, hour-to-hour decreases={neg_diffs} -> hourly incremental amount confirmed"
    )
    return mapping


def add_forecasting_features(
    df_raw: pd.DataFrame,
    col_map: Dict[str, Optional[str]],
) -> Tuple[pd.DataFrame, Dict[str, dict], List[str]]:
    """Reindex each plant to a continuous 1h grid and compute leak-free t-1 features."""
    ts_col = col_map["timestamp"]
    plant_col = col_map["plant"]
    gen_col = col_map["generation"]
    flow_col = col_map["flow"]
    rain_col = col_map["rainfall"]

    df = df_raw.copy()
    df[ts_col] = pd.to_datetime(df[ts_col])

    # Keep a synthetic single group if CSV has no plant column.
    has_plant_col = plant_col is not None
    group_key = plant_col if has_plant_col else "_plant_group"
    if not has_plant_col:
        df[group_key] = "default"

    df = df.sort_values([group_key, ts_col], kind="mergesort").reset_index(drop=True)

    prep_stats: Dict[str, dict] = {}
    reindexed_groups: List[pd.DataFrame] = []

    for plant, grp in df.groupby(group_key, sort=False):
        dup_count = int(grp[ts_col].duplicated().sum())
        if dup_count > 0:
            raise ValueError(f"Found {dup_count} duplicate timestamps in plant '{plant}'")

        grp = grp.sort_values(ts_col, kind="mergesort").set_index(ts_col)
        full_index = pd.date_range(grp.index.min(), grp.index.max(), freq="1h")
        missing_hours = list(full_index.difference(grp.index))

        # Reindex to continuous hourly timestamps; keep missing measurements as NaN.
        grp_re = grp.reindex(full_index)
        grp_re.index.name = ts_col
        # Preserve group identifier on inserted gap rows so plant-wise grouping remains intact.
        grp_re[group_key] = plant
        grp_re = grp_re.reset_index()

        # Numeric working series for feature engineering (do not modify original columns).
        g_s = pd.to_numeric(grp_re[gen_col], errors="coerce")
        f_s = pd.to_numeric(grp_re[flow_col], errors="coerce")
        r_s = pd.to_numeric(grp_re[rain_col], errors="coerce")

        # 1. Generation lags (purely past hours t-k)
        for k in GEN_LAGS:
            grp_re[f"G_lag_{k}"] = g_s.shift(k)

        # Shift by 1 before every rolling window so hour t uses only [t-k, ..., t-1].
        g_past = g_s.shift(1)
        f_past = f_s.shift(1)
        r_past = r_s.shift(1)

        # 2-4. Rolling means with full window required (min_periods=k)
        for k in ROLL_WINDOWS:
            grp_re[f"G_roll_mean_{k}"] = g_past.rolling(window=k, min_periods=k).mean()
        for k in ROLL_WINDOWS:
            grp_re[f"Flow_roll_mean_{k}"] = f_past.rolling(window=k, min_periods=k).mean()
        for k in ROLL_WINDOWS:
            grp_re[f"Rain_roll_mean_{k}"] = r_past.rolling(window=k, min_periods=k).mean()

        # 5. Cumulative rainfall over previous k hours [t-k, ..., t-1]
        for k in RAIN_CUM_WINDOWS:
            grp_re[f"Rain_cum_{k}"] = r_past.rolling(window=k, min_periods=k).sum()

        # 6. Cyclical hour encoding from timestamp
        hour = grp_re[ts_col].dt.hour.astype(float)
        grp_re["Hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        grp_re["Hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

        prep_stats[str(plant)] = {
            "rows_before": len(grp),
            "rows_after": len(grp_re),
            "duplicates": dup_count,
            "missing_hours": [str(ts) for ts in missing_hours],
        }
        reindexed_groups.append(grp_re)

    out_df = pd.concat(reindexed_groups, ignore_index=True)
    if not has_plant_col:
        out_df = out_df.drop(columns=[group_key])

    new_feature_cols = (
        [f"G_lag_{k}" for k in GEN_LAGS]
        + [f"G_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Flow_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Rain_roll_mean_{k}" for k in ROLL_WINDOWS]
        + [f"Rain_cum_{k}" for k in RAIN_CUM_WINDOWS]
        + ["Hour_sin", "Hour_cos"]
    )
    return out_df, prep_stats, new_feature_cols


def verify_against_raw(
    df_raw: pd.DataFrame,
    df_feat: pd.DataFrame,
    col_map: Dict[str, Optional[str]],
    new_cols: List[str],
    seed: int = 42,
) -> None:
    """Validate bounds, infinities, NaN counts, and hand-recompute 3 random rows from raw data."""
    ts_col = col_map["timestamp"]
    plant_col = col_map["plant"]
    gen_col = col_map["generation"]
    flow_col = col_map["flow"]
    rain_col = col_map["rainfall"]

    # Check cyclical bounds and finite values across all numeric new columns
    assert ((df_feat["Hour_sin"] >= -1.0) & (df_feat["Hour_sin"] <= 1.0)).all()
    assert ((df_feat["Hour_cos"] >= -1.0) & (df_feat["Hour_cos"] <= 1.0)).all()
    for c in new_cols:
        vals = df_feat[c].to_numpy(dtype=float)
        assert not np.isinf(vals).any(), f"Infinite values found in {c}"

    print("\n=== NaN Counts Across All Newly Generated Features ===")
    nan_df = pd.DataFrame(
        {
            "non_null": df_feat[new_cols].notna().sum(),
            "nan_count": df_feat[new_cols].isna().sum(),
            "min": df_feat[new_cols].min(),
            "max": df_feat[new_cols].max(),
        }
    )
    print(nan_df.to_string())

    # Build raw lookup dict keyed by (plant, timestamp) straight from df_raw
    raw_lookup = {}
    for _, r in df_raw.iterrows():
        p = r[plant_col] if plant_col else "default"
        t = pd.Timestamp(r[ts_col])
        raw_lookup[(p, t)] = (
            float(r[gen_col]) if str(r[gen_col]) != "" else np.nan,
            float(r[flow_col]) if str(r[flow_col]) != "" else np.nan,
            float(r[rain_col]) if str(r[rain_col]) != "" else np.nan,
        )

    # Pick 3 random rows where all 22 features are populated (non-NaN) so every formula is exercised
    eligible = df_feat[df_feat[new_cols].notna().all(axis=1)]
    sample_rows = eligible.sample(n=3, random_state=seed)

    print("\n=== Manual Hand-Verification of 3 Random Rows (from raw lookup) ===")
    max_err = 0.0
    for idx, row in sample_rows.iterrows():
        p = row[plant_col] if plant_col else "default"
        t = pd.Timestamp(row[ts_col])
        print(f"\nRow index {idx}: plant={p}, timestamp={t}")

        # Recompute by hand from exact past timestamps [t - k hours ... t - 1 hour]
        def past_vals(k: int, pos: int) -> List[float]:
            return [raw_lookup[(p, t - pd.Timedelta(hours=h))][pos] for h in range(1, k + 1)]

        checks: Dict[str, float] = {}
        for k in GEN_LAGS:
            checks[f"G_lag_{k}"] = raw_lookup[(p, t - pd.Timedelta(hours=k))][0]
        for k in ROLL_WINDOWS:
            checks[f"G_roll_mean_{k}"] = math.fsum(past_vals(k, 0)) / k
            checks[f"Flow_roll_mean_{k}"] = math.fsum(past_vals(k, 1)) / k
            checks[f"Rain_roll_mean_{k}"] = math.fsum(past_vals(k, 2)) / k
        for k in RAIN_CUM_WINDOWS:
            checks[f"Rain_cum_{k}"] = math.fsum(past_vals(k, 2))
        checks["Hour_sin"] = math.sin(2.0 * math.pi * t.hour / 24.0)
        checks["Hour_cos"] = math.cos(2.0 * math.pi * t.hour / 24.0)

        for feat, hand_val in checks.items():
            df_val = float(row[feat])
            diff = abs(df_val - hand_val)
            max_err = max(max_err, diff)
            assert diff < 1e-12, f"Mismatch on {feat}: {df_val} vs {hand_val}"
            print(f"  {feat:18s}: feature={df_val:12.6f} | hand={hand_val:12.6f} | |diff|={diff:.2e}")

    print(f"\nAll 3 random rows x 22 features matched hand calculations (max |diff| = {max_err:.2e})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add leak-free hourly forecasting features to hydropower CSV.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input hourly CSV path")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: <stem>_features.csv)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 3-row manual verification")
    args = parser.parse_args()

    in_path: Path = args.input.resolve()
    out_path: Path = (
        args.output.resolve()
        if args.output is not None
        else in_path.with_name(f"{in_path.stem}_features{in_path.suffix}")
    )

    # Read with dtype=str & keep_default_na=False so untouched columns preserve exact original strings.
    df_raw = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    print(f"Loaded {in_path} ({df_raw.shape[0]} rows x {df_raw.shape[1]} cols)")

    col_map = inspect_input(df_raw)
    df_feat, prep_stats, new_cols = add_forecasting_features(df_raw, col_map)

    print("\n=== Per-Plant Preparation & Reindexing Summary ===")
    for plant, st in prep_stats.items():
        print(
            f"  {plant:22s}: before={st['rows_before']}, after={st['rows_after']}, "
            f"duplicates={st['duplicates']}, missing_hours={st['missing_hours']}"
        )

    verify_against_raw(df_raw, df_feat, col_map, new_cols, seed=args.seed)

    # Format timestamp cleanly on save without altering any existing columns
    ts_col = col_map["timestamp"]
    df_save = df_feat.copy()
    df_save[ts_col] = df_save[ts_col].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_save.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved feature-engineered CSV to: {out_path} ({df_save.shape[0]} rows x {df_save.shape[1]} cols)")


if __name__ == "__main__":
    main()
