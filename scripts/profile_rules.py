"""
Build and save a baseline RuleProfile JSON from normal CAN traffic.

Usage:
    python scripts/profile_rules.py                 # uses synthetic sample
    python scripts/profile_rules.py --real          # uses data/raw/car_hacking/
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_loader import load_car_hacking_dir, load_car_hacking_sample
from src.rule_engine.rules import build_profile


def main():
    parser = argparse.ArgumentParser(description="Build and save CAN RuleProfile from normal traffic")
    parser.add_argument("--real", action="store_true", help="Load real CSVs from data/raw/car_hacking/")
    parser.add_argument(
        "--normal-frac",
        type=float,
        default=0.5,
        help="Fraction of earliest normal (flag=R) frames to profile on (default: 0.5)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.PROCESSED_DIR / "rule_profile.json",
        help="Output JSON path for the learned RuleProfile",
    )
    args = parser.parse_args()

    df = load_car_hacking_dir() if args.real else load_car_hacking_sample()
    normal_df = df[df["flag"] == "R"].sort_values("timestamp").reset_index(drop=True)

    if len(normal_df) == 0:
        raise SystemExit("No normal frames (flag == 'R') found in dataset.")

    cutoff = max(1, int(len(normal_df) * args.normal_frac))
    profile_df = normal_df.iloc[:cutoff]

    profile = build_profile(profile_df)
    saved_path = profile.save(args.out)

    print(f"Profiled {len(profile_df):,} normal frames (of {len(normal_df):,} total normal frames).")
    print(f"Learned {len(profile.known_ids)} known CAN IDs.")
    print(f"Saved RuleProfile to: {saved_path}")


if __name__ == "__main__":
    main()
