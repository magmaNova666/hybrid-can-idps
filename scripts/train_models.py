"""
Train and save classical ML baselines and PyTorch Deep Learning CAN IDS models.

Pipeline (leakage-free):
  1. Load sample or real Car-Hacking CSVs (with optional --max-rows-per-file).
  2. Compute causal features on chronological frames (resetting at file boundaries).
  3. Split chronologically (earliest 80% train, latest 20% unseen test) so future
     frames never leak into training or RuleProfile calibration.
  4. Build & save RuleProfile strictly from normal (flag=='R') training frames.
  5. De-duplicate training rows (Le & Alsmadi 2026) before fitting ML/DL models.
  6. Save models to `data/processed/models/`.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --real --max-rows-per-file 100000 --epochs 15
"""

import argparse
from pathlib import Path
import sys
import time

from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_loader import load_car_hacking_dir, load_car_hacking_sample
from src.evaluation.splitting import chronological_split
from src.ml.baseline import ClassicalCANClassifier
from src.ml.deep_model import DeepCANClassifier
from src.ml.features import CAUSAL_FEATURE_COLUMNS, extract_causal_features
from src.rule_engine.rules import build_profile

AVAILABLE_MODELS = [
    "decision_tree",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "deep_cnn",
]


def _dedup_mask(df):
    subset = ["can_id", "dlc"] + config.DATA_BYTE_COLUMNS
    return ~df.duplicated(subset=subset, keep="first")


def main():
    parser = argparse.ArgumentParser(description="Train CAN IDS ML & Deep Learning models")
    parser.add_argument("--real", action="store_true", help="Use real dataset from data/raw/car_hacking/")
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=100000,
        help="Max rows per CSV file when --real is set (0 = load all rows; default: 100000)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Chronological test fraction (default: 0.2)")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=AVAILABLE_MODELS,
        default=["random_forest", "hist_gradient_boosting", "deep_cnn"],
        help="Which models to train",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Max epochs for deep_cnn (default: 15)")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for deep_cnn (default: 512)")
    parser.add_argument(
        "--dedup-mode",
        choices=["none", "feature", "payload"],
        default="none",
        help="Training de-duplication mode (default: none for chronological split; 'payload' for strict static dedup)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Directory to save trained models and RuleProfile",
    )
    args = parser.parse_args()

    max_rows = None if args.max_rows_per_file <= 0 else args.max_rows_per_file
    if args.real:
        print(f"Loading real Car-Hacking CSVs (max_rows_per_file={max_rows})...")
        df = load_car_hacking_dir(max_rows_per_file=max_rows, include_source=True)
        df = df.sort_values(["source_file", "timestamp"]).reset_index(drop=True)
    else:
        print("Loading bundled synthetic sample...")
        df = load_car_hacking_sample()

    print(f"Loaded {len(df):,} frames. Label counts:")
    print(df["label"].value_counts().to_string())

    print("\nExtracting causal zero-skew features...")
    t0 = time.time()
    feat_df = extract_causal_features(df)
    print(f"Extracted {len(CAUSAL_FEATURE_COLUMNS)} features in {time.time() - t0:.2f}s.")

    # Attach index alignment for splitting
    df = df.copy()
    df["_orig_idx"] = range(len(df))
    group_col = "source_file" if "source_file" in df.columns else None
    train_df, test_df = chronological_split(df, test_size=args.test_size, group_col=group_col)

    # Save baseline RuleProfile from training normal frames only (zero leakage)
    # Build per-source-file if multiple captures exist so inter-arrival bounds aren't distorted across files.
    train_normal = train_df[train_df["flag"] == "R"].copy()
    if len(train_normal) == 0:
        raise SystemExit("No normal frames (flag == 'R') in training split.")
    if "source_file" in train_normal.columns:
        # Use normal frames from the first capture or merge cleanly; build_profile sorts by timestamp,
        # so shifting each source_file's timestamps onto sequential non-overlapping offsets preserves true rates!
        offset = 0.0
        shifted_parts = []
        for _, grp in train_normal.groupby("source_file", sort=False):
            g = grp.sort_values("timestamp").copy()
            t_min, t_max = float(g["timestamp"].min()), float(g["timestamp"].max())
            g["timestamp"] = g["timestamp"] - t_min + offset
            offset += max(1.0, (t_max - t_min) + 1.0)
            shifted_parts.append(g)
        import pandas as pd
        profile = build_profile(pd.concat(shifted_parts, ignore_index=True))
    else:
        profile = build_profile(train_normal.sort_values("timestamp"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    profile_path = profile.save(args.out_dir / "rule_profile.json")
    print(f"\nSaved leakage-free RuleProfile ({len(profile.known_ids)} IDs) -> {profile_path}")

    # Optional de-duplication on training split
    if args.dedup_mode == "none":
        train_fit_df = train_df
    elif args.dedup_mode == "payload":
        keep_mask = _dedup_mask(train_df)
        before = len(train_df)
        train_fit_df = train_df.loc[keep_mask]
        after = len(train_fit_df)
        pct = 100.0 * (before - after) / max(1, before)
        print(f"Train payload de-duplication: {before:,} -> {after:,} unique rows ({pct:.2f}% reduction)")
    else:
        train_feats_rounded = feat_df.loc[train_df["_orig_idx"].to_numpy()].round(4)
        keep_mask = ~train_feats_rounded.duplicated(keep="first").to_numpy()
        before = len(train_df)
        train_fit_df = train_df.loc[keep_mask]
        after = len(train_fit_df)
        pct = 100.0 * (before - after) / max(1, before)
        print(f"Train feature de-duplication: {before:,} -> {after:,} unique rows ({pct:.2f}% reduction)")

    X_train = feat_df.loc[train_fit_df["_orig_idx"].to_numpy()]
    y_train = train_fit_df["label"].to_numpy()
    X_test = feat_df.loc[test_df["_orig_idx"].to_numpy()]
    y_test = test_df["label"].to_numpy()

    for model_name in args.models:
        print("\n" + "=" * 60)
        print(f"Training: {model_name}")
        print("=" * 60)
        t_fit = time.time()
        if model_name == "deep_cnn":
            clf = DeepCANClassifier(epochs=args.epochs, batch_size=args.batch_size)
            clf.fit(X_train, y_train)
            save_path = clf.save(args.out_dir / "deep_cnn.pt")
        else:
            clf = ClassicalCANClassifier(model_type=model_name)
            clf.fit(X_train, y_train)
            save_path = clf.save(args.out_dir / f"{model_name}.joblib")

        elapsed = time.time() - t_fit
        y_pred = clf.predict(X_test)
        acc = float((y_pred == y_test).mean())
        f1_mac = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        print(f"Trained in {elapsed:.2f}s | Saved -> {save_path}")
        print(f"Unseen Chronological Test -> Accuracy: {acc:.4f} | F1-Macro: {f1_mac:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
