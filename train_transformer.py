"""Train and evaluate the Pre-LN Transformer hydropower generation forecasting model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from config import OUTPUT_DIR, DataConfig, TransformerConfig
from src.data_pipeline import make_tf_dataset, prepare_datasets, save_scaler_artifact
from src.models import build_transformer_model
from src.training_utils import evaluate_and_save_outputs, make_callbacks, set_global_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Transformer forecasting model on hydropower data.")
    p.add_argument("--lookback", type=int, default=24, help="Past consecutive hours per input window")
    p.add_argument("--horizon", type=int, default=1, help="Future consecutive hours to forecast")
    p.add_argument("--scaler", choices=("standard", "minmax"), default="standard")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--ff-dim", type=int, default=128)
    p.add_argument("--pooling", choices=("last", "avg"), default="last")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "transformer")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    data_cfg = DataConfig(
        lookback=args.lookback,
        horizon=args.horizon,
        scaler_type=args.scaler,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    tf_cfg = TransformerConfig(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        pooling=args.pooling,
        learning_rate=args.lr,
        epochs=args.epochs,
        patience=args.patience,
    )

    print("=== Preparing Gap-Aware Sequence Datasets ===")
    data = prepare_datasets(data_cfg)
    print(f"  Features    : {len(data.feature_cols)} ({data_cfg.scaler_type} scaler fit on train only)")
    print(f"  Train shape : X={data.train.X.shape}, y={data.train.y.shape}")
    print(f"  Val shape   : X={data.val.X.shape}, y={data.val.y.shape}")
    print(f"  Test shape  : X={data.test.X.shape}, y={data.test.y.shape}")
    print(f"  Cutoffs     : {data.split_cutoffs}")

    run_dir: Path = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_scaler_artifact(data, run_dir / "scaler_artifact.joblib")

    train_ds = make_tf_dataset(data.train, batch_size=data_cfg.batch_size, shuffle=True, seed=data_cfg.seed)
    val_ds = make_tf_dataset(data.val, batch_size=data_cfg.batch_size, shuffle=False)

    input_shape = (data.train.X.shape[1], data.train.X.shape[2])
    model = build_transformer_model(input_shape=input_shape, horizon=data_cfg.horizon, cfg=tf_cfg)
    model.summary()

    callbacks = make_callbacks(
        run_dir=run_dir,
        patience=tf_cfg.patience,
        lr_patience=tf_cfg.lr_patience,
        lr_factor=tf_cfg.lr_factor,
        min_lr=tf_cfg.min_lr,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=tf_cfg.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    cfg_dict = {
        "data": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(data_cfg).items()},
        "model": asdict(tf_cfg),
    }
    evaluate_and_save_outputs(
        model=model,
        data=data,
        run_dir=run_dir,
        model_name="transformer",
        config_dict=cfg_dict,
        history=history,
    )


if __name__ == "__main__":
    main()
