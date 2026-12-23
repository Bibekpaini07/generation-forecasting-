"""Single-dataset sequence pipeline reading directly from `data/final_dataset.csv`.

Treats all rows as a single unified plant dataset (no `timestamp`, no plant column):
  - Selects `*_std` columns when `cfg.scaler_type == "standard"`.
  - Selects `*_norm` columns when `cfg.scaler_type == "minmax"`.
  - Keeps `Hour_sin`, `Hour_cos`, and `flow_is_observed` unscaled.
  - Uses `target_generation_power_mw` in original MW units as the prediction target.
  - Splits chronologically into train / val / test (default 70% / 10% / 20%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    FINAL_DATASET_CSV,
    SCALED_FEATURE_COLS,
    UNSCALED_COLS,
    DataConfig,
)


@dataclass
class SequenceSplit:
    X: np.ndarray            # shape: (N, lookback, num_features)
    y: np.ndarray            # shape: (N, horizon) in ORIGINAL MW units
    plants: np.ndarray       # shape: (N,) all "all_plants" (unified single dataset)
    timestamps: np.ndarray   # shape: (N,) integer step index


@dataclass
class PreparedData:
    train: SequenceSplit
    val: SequenceSplit
    test: SequenceSplit
    feature_cols: List[str]
    plant_names: List[str]
    scaler: object | None
    scaled_cols: List[str]
    split_cutoffs: Dict[str, str]


def _build_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    lookback: int,
    horizon: int,
    start_idx: int = 0,
) -> SequenceSplit:
    feats = df[feature_cols].to_numpy(dtype=np.float32)
    targets = df["generation_power_mw"].to_numpy(dtype=np.float32)
    n = len(df)

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    idx_list: List[int] = []

    for t_idx in range(lookback, n - horizon + 1):
        X_list.append(feats[t_idx - lookback : t_idx])
        y_list.append(targets[t_idx : t_idx + horizon])
        idx_list.append(start_idx + t_idx)

    if not X_list:
        raise ValueError(f"No windows could be built with lookback={lookback}, horizon={horizon}.")

    return SequenceSplit(
        X=np.stack(X_list, axis=0),
        y=np.stack(y_list, axis=0),
        plants=np.full(len(X_list), "all_plants", dtype=object),
        timestamps=np.array(idx_list, dtype=np.int64),
    )


def prepare_datasets(cfg: DataConfig) -> PreparedData:
    """Load `data/final_dataset.csv` and build unified train/val/test sequences."""
    df = pd.read_csv(FINAL_DATASET_CSV)
    suffix = "std" if cfg.scaler_type.lower().strip() == "standard" else "norm"

    available_scaled = [c for c in SCALED_FEATURE_COLS if c in df.columns]
    available_unscaled = [c for c in UNSCALED_COLS if c in df.columns]
    scaled_cols = available_scaled
    feature_cols = scaled_cols + available_unscaled

    n = len(df)
    train_end = int(np.floor(n * cfg.train_fraction))
    val_end = int(np.floor(n * (cfg.train_fraction + cfg.val_fraction)))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    # Include `lookback` rows of history for val/test boundary continuity
    val_df = df.iloc[max(0, train_end - cfg.lookback) : val_end].reset_index(drop=True)
    test_df = df.iloc[max(0, val_end - cfg.lookback) :].reset_index(drop=True)

    train_split = _build_windows(train_df, feature_cols, cfg.lookback, cfg.horizon, start_idx=0)
    val_split = _build_windows(val_df, feature_cols, cfg.lookback, cfg.horizon, start_idx=max(0, train_end - cfg.lookback))
    test_split = _build_windows(test_df, feature_cols, cfg.lookback, cfg.horizon, start_idx=max(0, val_end - cfg.lookback))

    print(
        f"  Loaded {FINAL_DATASET_CSV.name} ('{suffix}' features, unified single plant) "
        f"[train={len(train_split.X):,}, val={len(val_split.X):,}, test={len(test_split.X):,}]"
    )

    cutoffs = {
        "source": FINAL_DATASET_CSV.name,
        "mode": "unified_single_plant_no_timestamp",
        "train_rows": f"0..{train_end - 1}",
        "val_rows": f"{train_end}..{val_end - 1}",
        "test_rows": f"{val_end}..{n - 1}",
    }

    return PreparedData(
        train=train_split,
        val=val_split,
        test=test_split,
        feature_cols=feature_cols,
        plant_names=["all_plants"],
        scaler=None,
        scaled_cols=scaled_cols,
        split_cutoffs=cutoffs,
    )


def make_tf_dataset(
    split: SequenceSplit,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Wrap a SequenceSplit into a prefetched tf.data.Dataset."""
    ds = tf.data.Dataset.from_tensor_slices((split.X, split.y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(split.X), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_scaler_artifact(data: PreparedData, path) -> None:
    """Save feature metadata needed for reproducibility."""
    joblib.dump(
        {
            "scaled_cols": data.scaled_cols,
            "feature_cols": data.feature_cols,
            "plant_names": data.plant_names,
            "split_cutoffs": data.split_cutoffs,
        },
        path,
    )
