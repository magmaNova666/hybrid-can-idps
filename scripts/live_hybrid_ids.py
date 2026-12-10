"""
Live Linux SocketCAN Hybrid IDS monitor (Stage 1 RuleEngine + Stage 2 ML/DL).

Usage on Linux VM (after bringing up vcan0 and training models):
    python scripts/live_hybrid_ids.py --channel vcan0
    python scripts/live_hybrid_ids.py --channel vcan0 --model data/processed/models/deep_cnn.pt
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.hybrid import HybridCANIDS
from src.ml.baseline import ClassicalCANClassifier
from src.ml.deep_model import DeepCANClassifier
from src.rule_engine.rules import RuleEngine, RuleProfile
from src.rule_engine.socketcan_monitor import calibrate_profile_from_bus, monitor_bus


def _load_stage2_model(model_path: Path):
    if not model_path.exists():
        raise SystemExit(
            f"Stage-2 model not found at {model_path}.\n"
            f"Run: python scripts/train_models.py (or with --real)"
        )
    if model_path.suffix == ".pt":
        return DeepCANClassifier.load(model_path, device="cpu")
    return ClassicalCANClassifier.load(model_path)


def main():
    parser = argparse.ArgumentParser(description="Live SocketCAN Hybrid IDS (Rule + ML/DL)")
    parser.add_argument("--channel", default="vcan0", help="SocketCAN interface (default: vcan0)")
    parser.add_argument("--interface", default="socketcan", help="python-can backend (default: socketcan)")
    parser.add_argument(
        "--profile",
        type=Path,
        default=config.MODELS_DIR / "rule_profile.json",
        help="Path to RuleProfile JSON",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.MODELS_DIR / "random_forest.joblib",
        help="Path to Stage-2 model (.joblib or .pt)",
    )
    parser.add_argument(
        "--calibrate-seconds",
        type=float,
        default=None,
        help="Optional live calibration duration before monitoring",
    )
    parser.add_argument("--ml-threshold", type=float, default=0.5, help="Stage-2 attack probability threshold")
    parser.add_argument("--tolerance", type=float, default=0.5, help="Rule engine frequency tolerance")
    parser.add_argument("--window", type=float, default=1.0, help="Rule engine sliding window seconds")
    parser.add_argument("--no-slow-timing", action="store_true", help="Disable timing_too_slow alerts")
    parser.add_argument("--print-normal", action="store_true", help="Print every clean frame")
    parser.add_argument(
        "--log",
        type=Path,
        default=config.PROCESSED_DIR / "live_hybrid_alerts.csv",
        help="CSV path for logged alerts",
    )
    args = parser.parse_args()

    if args.calibrate_seconds is not None:
        profile = calibrate_profile_from_bus(
            channel=args.channel,
            duration_seconds=args.calibrate_seconds,
            interface=args.interface,
        )
    elif args.profile.exists():
        profile = RuleProfile.load(args.profile)
        print(f"[HYBRID] Loaded RuleProfile from {args.profile} ({len(profile.known_ids)} known IDs)")
    else:
        fallback = config.PROCESSED_DIR / "rule_profile.json"
        if fallback.exists():
            profile = RuleProfile.load(fallback)
            print(f"[HYBRID] Loaded fallback RuleProfile from {fallback}")
        else:
            raise SystemExit("No RuleProfile found. Run scripts/train_models.py or pass --calibrate-seconds.")

    ml_model = _load_stage2_model(args.model)
    print(f"[HYBRID] Loaded Stage-2 model from {args.model}")

    rule_engine = RuleEngine(
        profile=profile,
        tolerance=args.tolerance,
        window_seconds=args.window,
        check_slow_timing=not args.no_slow_timing,
    )
    hybrid = HybridCANIDS(
        rule_engine=rule_engine,
        ml_model=ml_model,
        ml_threshold=args.ml_threshold,
        mode="hybrid",
    )

    monitor_bus(
        engine=hybrid,
        channel=args.channel,
        interface=args.interface,
        log_csv_path=args.log,
        print_normal=args.print_normal,
    )


if __name__ == "__main__":
    main()
