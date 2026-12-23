"""Explain model predictions with SHAP (Kernel SHAP, grouped by feature and by timestep).

DeepExplainer fails on TensorFlow 2.22 / Keras 3 (missing gradient for shap_Erfc), so this
uses a model-agnostic Kernel SHAP that only calls model.predict.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from src.data_pipeline import prepare_datasets
from src.training_utils import set_global_seed
from src.models import PositionalEncoding  # noqa: F401  (needed to load the Transformer)
from src.shap_grouped import grouped_shap
from config import DataConfig, OUTPUT_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lstm", action="store_true")
    p.add_argument("--transformer", action="store_true")
    p.add_argument("--samples", type=int, default=200, help="test windows to explain")
    p.add_argument("--background", type=int, default=100, help="training windows pool")
    p.add_argument("--nsamples", type=int, default=300, help="coalitions per explained window")
    p.add_argument("--model", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    if args.lstm:
        args.model = OUTPUT_DIR / "lstm" / "best_model.keras"
    elif args.transformer:
        args.model = OUTPUT_DIR / "transformer" / "best_model.keras"
    if not args.model:
        p.error("--model or --lstm/--transformer required")

    from pathlib import Path
    args.model = Path(args.model)
    out_dir = Path(args.out_dir) if args.out_dir else args.model.parent / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(42)
    data = prepare_datasets(DataConfig())
    import inspect
    import src.models as model_defs
    custom_objects = {
        name: cls
        for name, cls in inspect.getmembers(model_defs, inspect.isclass)
        if cls.__module__ == model_defs.__name__ and issubclass(cls, tf.keras.layers.Layer)
    }
    print("Custom layers registered:", list(custom_objects))
    model = tf.keras.models.load_model(args.model, custom_objects=custom_objects, compile=False)

    # --- choose windows: spread across the whole test set, random background from train ---
    rng = np.random.default_rng(42)
    test_idx = np.linspace(0, len(data.test.X) - 1, args.samples).astype(int)
    X = data.test.X[test_idx]                                          # (n, T, F)
    bg_idx = rng.choice(len(data.train.X), min(args.background, len(data.train.X)), replace=False)
    background = data.train.X[bg_idx]
    n, T, F = X.shape

    names = list(data.feature_cols)
    assert len(names) == F, f"{len(names)} feature names but the model input has {F} features"
    print(f"Explaining {n} windows of shape ({T}, {F}) with {len(background)} background windows")

    # --- SHAP per feature (all timesteps grouped) ---
    print("Computing per-feature SHAP...")
    sv, base = grouped_shap(model, X, background, group="feature", nsamples=args.nsamples)

    # sanity check: base + sum(SHAP) should equal the model prediction
    pred = np.asarray(model.predict(X, verbose=0)).ravel()
    err = np.abs(base + sv.sum(axis=1) - pred)
    print(f"Local-accuracy check: mean |base + sum(SHAP) - prediction| = {err.mean():.6f} "
          f"(prediction std = {pred.std():.6f})")

    imp = np.abs(sv).mean(axis=0)
    tab = pd.DataFrame({"Feature": names, "MeanAbsSHAP": imp})
    tab["Share_pct"] = tab["MeanAbsSHAP"] / tab["MeanAbsSHAP"].sum() * 100
    tab["Rank"] = tab["MeanAbsSHAP"].rank(ascending=False).astype(int)
    tab = tab.sort_values("Rank")
    print(tab.round(5).to_string(index=False))
    tab.to_csv(out_dir / "shap_feature_importance.csv", index=False)
    np.save(out_dir / "shap_values_feature.npy", sv)

    feat_vals = X.mean(axis=1)                       # window-average value of each feature, for colouring

    def save(fn):
        plt.tight_layout()
        plt.savefig(out_dir / fn, dpi=150, bbox_inches="tight")
        plt.close()

    plt.figure()
    shap.summary_plot(sv, feat_vals, feature_names=names, plot_type="bar", show=False)
    save("shap_bar.png")

    plt.figure()
    shap.summary_plot(sv, feat_vals, feature_names=names, show=False)
    save("shap_beeswarm.png")

    for f in tab["Feature"].head(3):
        plt.figure()
        shap.dependence_plot(f, sv, feat_vals, feature_names=names, interaction_index=None, show=False)
        save(f"shap_dependence_{f}.png")

    exp0 = shap.Explanation(values=sv[0], base_values=base[0], data=feat_vals[0], feature_names=names)
    plt.figure()
    shap.plots.waterfall(exp0, show=False)
    save("shap_waterfall_sample0.png")

    # --- SHAP per timestep (which hours inside the window matter) ---
    print("Computing per-timestep SHAP...")
    sv_t, _ = grouped_shap(model, X, background, group="time", nsamples=min(args.nsamples, 200))
    imp_t = np.abs(sv_t).mean(axis=0)
    labels = [f"t-{T - 1 - k}" for k in range(T)]    # assumes the last step is the most recent input hour
    pd.DataFrame({"Step": labels, "MeanAbsSHAP": imp_t}).to_csv(out_dir / "shap_timestep_importance.csv", index=False)
    plt.figure(figsize=(9, 4))
    plt.bar(range(T), imp_t)
    plt.xticks(range(T), labels, rotation=90, fontsize=7)
    plt.ylabel("mean |SHAP|")
    plt.title("Importance of each timestep in the input window")
    save("shap_timestep_importance.png")

    print("\nSaved everything in", out_dir)


if __name__ == "__main__":
    main()