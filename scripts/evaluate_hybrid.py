"""
Evaluate and compare Rule-Only, ML-Only, DL-Only, and Hybrid CAN IDS systems
on unseen chronological CAN traffic (including latency & per-attack breakdown).

Usage:
    python scripts/evaluate_hybrid.py
    python scripts/evaluate_hybrid.py --real --max-rows-per-file 100000
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_loader import load_car_hacking_dir, load_car_hacking_sample
from src.evaluation.metrics import (
    compute_detection_metrics,
    metrics_to_dataframe,
    save_evaluation_artifacts,
)
from src.evaluation.splitting import chronological_split
from src.hybrid import HybridCANIDS
from src.ml.baseline import ClassicalCANClassifier
from src.ml.deep_model import DeepCANClassifier
from src.rule_engine.rules import RuleEngine, RuleProfile


def _evaluate_system(name: str, ids: HybridCANIDS, eval_df, exact_per_frame: bool = False) -> dict:
    results = ids.evaluate_dataframe(eval_df, exact_per_frame=exact_per_frame)
    y_true_labels = eval_df["label"].tolist()
    y_pred = [r.is_anomalous for r in results]
    stages = [r.stage for r in results]
    latencies = [r.latency_ns for r in results]
    metrics = compute_detection_metrics(
        y_true_labels=y_true_labels,
        y_pred_anomalous=y_pred,
        stages=stages,
        latencies_ns=latencies,
    )
    print(f"\n[{name}]")
    print(
        f"  F1-Macro={metrics['f1_macro']:.4f} | Recall={metrics['recall']:.4f} | "
        f"Precision={metrics['precision']:.4f} | FPR={metrics['fpr']:.4f} | "
        f"Mean Latency={metrics['latency_us'].get('mean', 0.0):.2f} us"
    )
    if metrics["stage_counts"]:
        print(f"  Stage counts: {metrics['stage_counts']}")
    if metrics["per_attack"]:
        for atk, info in metrics["per_attack"].items():
            print(f"    - {atk}: {info['detected']:,}/{info['count']:,} ({info['recall']*100:.1f}%) {info.get('by_stage', {})}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark Rule-Only vs ML-Only vs DL-Only vs Hybrid CAN IDS")
    parser.add_argument("--real", action="store_true", help="Use real Car-Hacking CSVs")
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=100000,
        help="Max rows per CSV when --real is set (must match train_models.py split; 0 = all)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Chronological test fraction (default: 0.2)")
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR, help="Trained models directory")
    parser.add_argument("--out-dir", type=Path, default=config.EVAL_DIR, help="Output directory for reports & plots")
    parser.add_argument("--ml-threshold", type=float, default=0.5, help="Stage-2 attack probability threshold")
    parser.add_argument("--tolerance", type=float, default=0.5, help="Rule engine frequency tolerance")
    parser.add_argument("--no-slow-timing", action="store_true", help="Disable timing_too_slow alerts")
    parser.add_argument("--exact-latency", action="store_true", help="Measure frame-by-frame latency on every row")
    args = parser.parse_args()

    profile_path = args.models_dir / "rule_profile.json"
    if not profile_path.exists():
        raise SystemExit(
            f"Missing {profile_path}. Run scripts/train_models.py first (with --real if evaluating real data)."
        )
    profile = RuleProfile.load(profile_path)

    max_rows = None if args.max_rows_per_file <= 0 else args.max_rows_per_file
    if args.real:
        df = load_car_hacking_dir(max_rows_per_file=max_rows, include_source=True)
        df = df.sort_values(["source_file", "timestamp"]).reset_index(drop=True)
    else:
        df = load_car_hacking_sample()

    group_col = "source_file" if "source_file" in df.columns else None
    _, test_df = chronological_split(df, test_size=args.test_size, group_col=group_col)
    if "source_file" in test_df.columns:
        # Keep chronological evaluation clean per source file
        eval_df = test_df.reset_index(drop=True)
    else:
        eval_df = test_df.sort_values("timestamp").reset_index(drop=True)

    print(f"Evaluating on {len(eval_df):,} unseen chronological test frames...")
    print(eval_df["label"].value_counts().to_string())

    def make_rule_engine():
        return RuleEngine(
            profile=profile,
            tolerance=args.tolerance,
            check_slow_timing=not args.no_slow_timing,
        )

    systems = {}
    systems["Rule-Only"] = _evaluate_system(
        "Rule-Only",
        HybridCANIDS(rule_engine=make_rule_engine(), mode="rule_only"),
        eval_df,
        exact_per_frame=args.exact_latency,
    )

    # Load any available classical models
    for cls_name, nice_name in [
        ("decision_tree", "DT"),
        ("random_forest", "RF"),
        ("extra_trees", "ET"),
        ("hist_gradient_boosting", "HGB"),
    ]:
        m_path = args.models_dir / f"{cls_name}.joblib"
        if m_path.exists():
            clf = ClassicalCANClassifier.load(m_path)
            systems[f"ML-Only ({nice_name})"] = _evaluate_system(
                f"ML-Only ({nice_name})",
                HybridCANIDS(ml_model=clf, ml_threshold=args.ml_threshold, mode="ml_only"),
                eval_df,
                exact_per_frame=args.exact_latency,
            )
            systems[f"Hybrid (Rule+{nice_name})"] = _evaluate_system(
                f"Hybrid (Rule+{nice_name})",
                HybridCANIDS(
                    rule_engine=make_rule_engine(),
                    ml_model=clf,
                    ml_threshold=args.ml_threshold,
                    mode="hybrid",
                ),
                eval_df,
                exact_per_frame=args.exact_latency,
            )

    # Load PyTorch Deep Learning model if trained
    dl_path = args.models_dir / "deep_cnn.pt"
    if dl_path.exists():
        dl_clf = DeepCANClassifier.load(dl_path, device="cpu")
        systems["DL-Only (HybridCANNet)"] = _evaluate_system(
            "DL-Only (HybridCANNet)",
            HybridCANIDS(ml_model=dl_clf, ml_threshold=args.ml_threshold, mode="ml_only"),
            eval_df,
            exact_per_frame=args.exact_latency,
        )
        systems["Hybrid (Rule+DL)"] = _evaluate_system(
            "Hybrid (Rule+DL)",
            HybridCANIDS(
                rule_engine=make_rule_engine(),
                ml_model=dl_clf,
                ml_threshold=args.ml_threshold,
                mode="hybrid",
            ),
            eval_df,
            exact_per_frame=args.exact_latency,
        )

    comp_df = metrics_to_dataframe(systems)
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    print(comp_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    saved = save_evaluation_artifacts(systems, args.out_dir)
    print("\nSaved evaluation artifacts:")
    for key, path in saved.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
