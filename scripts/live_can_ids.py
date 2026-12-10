"""
Live Linux SocketCAN rule-based IDS monitor.

Usage on Linux VM (after bringing up vcan0):
    python scripts/live_can_ids.py --channel vcan0 --profile data/processed/rule_profile.json
    python scripts/live_can_ids.py --channel vcan0 --calibrate-seconds 10
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.rule_engine.rules import RuleEngine, RuleProfile
from src.rule_engine.socketcan_monitor import calibrate_profile_from_bus, monitor_bus


def main():
    parser = argparse.ArgumentParser(description="Live SocketCAN Rule-Based IDS")
    parser.add_argument("--channel", default="vcan0", help="SocketCAN interface (default: vcan0)")
    parser.add_argument("--interface", default="socketcan", help="python-can backend (default: socketcan)")
    parser.add_argument("--profile", type=Path, default=None, help="Path to saved rule_profile.json")
    parser.add_argument(
        "--calibrate-seconds",
        type=float,
        default=None,
        help="Learn baseline live from bus for N seconds before monitoring",
    )
    parser.add_argument(
        "--save-profile",
        type=Path,
        default=config.PROCESSED_DIR / "rule_profile.json",
        help="Where to save profile if --calibrate-seconds is used",
    )
    parser.add_argument("--tolerance", type=float, default=0.5, help="Frequency tolerance fraction")
    parser.add_argument("--window", type=float, default=1.0, help="Sliding window seconds")
    parser.add_argument("--no-slow-timing", action="store_true", help="Disable timing_too_slow alerts")
    parser.add_argument("--print-normal", action="store_true", help="Print every clean frame as well")
    parser.add_argument(
        "--log",
        type=Path,
        default=config.PROCESSED_DIR / "live_alerts.csv",
        help="CSV file path to log raised alerts",
    )
    args = parser.parse_args()

    if args.calibrate_seconds is not None:
        profile = calibrate_profile_from_bus(
            channel=args.channel,
            duration_seconds=args.calibrate_seconds,
            interface=args.interface,
        )
        profile.save(args.save_profile)
        print(f"[CALIBRATE] Saved learned profile to {args.save_profile}")
    elif args.profile is not None:
        profile = RuleProfile.load(args.profile)
        print(f"[IDS] Loaded profile from {args.profile} ({len(profile.known_ids)} known IDs)")
    else:
        default_profile = config.PROCESSED_DIR / "rule_profile.json"
        if default_profile.exists():
            profile = RuleProfile.load(default_profile)
            print(f"[IDS] Loaded default profile from {default_profile} ({len(profile.known_ids)} known IDs)")
        else:
            raise SystemExit(
                "No RuleProfile found. Either:\n"
                "  1. Run: python scripts/profile_rules.py\n"
                "  2. Pass: --profile path/to/rule_profile.json\n"
                "  3. Pass: --calibrate-seconds 10"
            )

    engine = RuleEngine(
        profile=profile,
        tolerance=args.tolerance,
        window_seconds=args.window,
        check_slow_timing=not args.no_slow_timing,
    )

    monitor_bus(
        engine=engine,
        channel=args.channel,
        interface=args.interface,
        log_csv_path=args.log,
        print_normal=args.print_normal,
    )


if __name__ == "__main__":
    main()
