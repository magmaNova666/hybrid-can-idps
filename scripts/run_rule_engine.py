"""
Evaluate the rule-based CAN IDS engine on chronological CAN traffic.

IMPORTANT: Unlike the ML baseline (which de-duplicates static frames before
splitting to avoid train/test memorization), the rule engine MUST run on the
raw chronological stream so inter-arrival timing and sliding-window frame
frequencies reflect real bus behavior.

Usage:
    python scripts/run_rule_engine.py
    python scripts/run_rule_engine.py --real
    python scripts/run_rule_engine.py --real --profile data/processed/rule_profile.json
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_car_hacking_dir, load_car_hacking_sample
from src.rule_engine.rules import RuleProfile, build_profile, evaluate_batch


def main():
    parser = argparse.ArgumentParser(description="Evaluate the rule-based CAN IDS engine")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use real dataset from data/raw/car_hacking/ instead of synthetic sample",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional saved RuleProfile JSON path (if omitted, profiles earliest normal frames)",
    )
    parser.add_argument(
        "--profile-frac",
        type=float,
        default=0.5,
        help="Fraction of earliest normal frames used to learn profile when --profile is omitted",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Frequency deviation tolerance (fraction, default: 0.5 = +/-50%%)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=1.0,
        help="Sliding window length in seconds for causal frequency check (default: 1.0)",
    )
    parser.add_argument(
        "--no-slow-timing",
        action="store_true",
        help="Disable timing_too_slow alerts (recommended when evaluating mixed/gapped files)",
    )
    args = parser.parse_args()

    print("Loading real Car-Hacking dataset..." if args.real else "Loading synthetic sample...")
    df = load_car_hacking_dir() if args.real else load_car_hacking_sample()
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df):,} raw chronological frames")

    if args.profile is not None:
        profile = RuleProfile.load(args.profile)
        eval_df = df
        print(f"Loaded saved RuleProfile from {args.profile} ({len(profile.known_ids)} known IDs)")
    else:
        normal_mask = df["flag"] == "R"
        normal_indices = df.index[normal_mask].to_numpy()
        if len(normal_indices) == 0:
            raise SystemExit("No normal frames (flag == 'R') found -- cannot build profile.")

        split_pos = max(1, int(len(normal_indices) * args.profile_frac))
        train_normal_idx = normal_indices[:split_pos]
        profile_df = df.loc[train_normal_idx]

        # Evaluate on unseen frames (remaining normal + all attack frames)
        eval_df = df.drop(index=train_normal_idx).reset_index(drop=True)
        profile = build_profile(profile_df)
        print(
            f"Built RuleProfile from {len(profile_df):,} earliest normal frames "
            f"({len(profile.known_ids)} known IDs); evaluating on {len(eval_df):,} unseen frames."
        )

    results = evaluate_batch(
        eval_df,
        profile=profile,
        tolerance=args.tolerance,
        window_seconds=args.window,
        check_slow_timing=not args.no_slow_timing,
    )

    y_true = (eval_df["flag"] == "T").astype(int).to_numpy()
    y_pred = np.array([1 if r.is_anomalous else 0 for r in results], dtype=int)
    latencies_ns = np.array([r.latency_ns for r in results], dtype=np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_attack = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    print("\n--- Flags by Rule ---")
    rule_hits = Counter(r.rule_name for r in results if r.is_anomalous)
    for rule, count in rule_hits.most_common():
        print(f"  {rule}: {count:,}")

    print("\n--- Confusion Matrix ---")
    print(f"True Positives  (Attack caught):  {tp:,}")
    print(f"False Positives (False alarm):    {fp:,}")
    print(f"False Negatives (Attack missed):  {fn:,}")
    print(f"True Negatives  (Normal passed):  {tn:,}")

    print("\n--- Detection Metrics ---")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Precision (Attack): {precision:.4f}")
    print(f"Recall (Attack):    {recall:.4f}")
    print(f"F1 (Attack):        {f1_attack:.4f}")
    print(f"F1-Macro:           {f1_macro:.4f}")
    print(f"False Positive Rate:{fpr:.4f}")

    if len(latencies_ns) > 0:
        print("\n--- Per-Frame Latency (microseconds) ---")
        print(f"Mean: {np.mean(latencies_ns) / 1000.0:.2f} us")
        print(f"p50:  {np.percentile(latencies_ns, 50) / 1000.0:.2f} us")
        print(f"p95:  {np.percentile(latencies_ns, 95) / 1000.0:.2f} us")
        print(f"p99:  {np.percentile(latencies_ns, 99) / 1000.0:.2f} us")


if __name__ == "__main__":
    main()
