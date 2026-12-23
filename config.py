"""Central configuration for LSTM and Transformer hydropower generation forecasting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
INPUT_CSV = DATA_DIR / "final1.csv"
FINAL_DATASET_CSV = DATA_DIR / "final1.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

TARGET_COL = "generation_power_mw"
TIMESTAMP_COL = "timestamp"
PLANT_COL = "hydropower"

# Metadata columns dropped before modeling
DROP_META_COLS: Tuple[str, ...] = ("dhm_station", "river", "station", "flow_fill_type")

# Columns left unscaled (cyclical encodings + binary observed flag)
UNSCALED_COLS: Tuple[str, ...] = ("Hour_sin", "Hour_cos", "flow_is_observed")

# Features to scale (fit strictly on training rows only)
SCALED_FEATURE_COLS: Tuple[str, ...] = (
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "river_flow_cms",
    "generation_power_mw",
    "G_lag_1",
    "G_lag_2",
    "G_lag_24",
    "G_roll_mean_3",
    "G_roll_mean_6",
    "G_roll_mean_12",
    "G_roll_mean_24",
    "Flow_roll_mean_3",
    "Flow_roll_mean_6",
    "Flow_roll_mean_12",
    "Flow_roll_mean_24",
    "Rain_roll_mean_3",
    "Rain_roll_mean_6",
    "Rain_roll_mean_12",
    "Rain_roll_mean_24",
    "Rain_cum_48",
    "Rain_cum_72",
)


@dataclass
class DataConfig:
    input_csv: Path = INPUT_CSV
    lookback: int = 24          # past consecutive hours fed into model: [t-L, ..., t-1]
    horizon: int = 1            # future consecutive hours predicted: [t, ..., t+H-1]
    train_fraction: float = 0.70
    val_fraction: float = 0.10  # test gets remaining 0.20 (matching data/preprocess.py cutoff)
    scaler_type: str = "standard"  # "standard" or "minmax"
    batch_size: int = 64
    seed: int = 42


@dataclass
class LSTMConfig:
    units: Tuple[int, ...] = (128, 64)
    dropout: float = 0.2
    recurrent_dropout: float = 0.0
    dense_units: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    patience: int = 50
    lr_patience: int = 4
    lr_factor: float = 0.5
    min_lr: float = 1e-6


@dataclass
class TransformerConfig:
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    ff_dim: int = 128
    dropout: float = 0.1
    pooling: str = "last"       # "last" or "avg"
    dense_units: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    patience: int = 50
    lr_patience: int = 4
    lr_factor: float = 0.5
    min_lr: float = 1e-6


def get_feature_columns(plant_names: List[str]) -> List[str]:
    """Ordered input feature columns shared by LSTM and Transformer."""
    ohe_cols = [f"hydropower_{p}" for p in sorted(plant_names)]
    return list(SCALED_FEATURE_COLS) + list(UNSCALED_COLS) + ohe_cols
