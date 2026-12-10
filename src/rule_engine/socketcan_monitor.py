"""
Linux SocketCAN live monitor and calibration helpers for the rule-based IDS.

Requires `python-can` and a Linux SocketCAN interface (e.g. `vcan0` or `can0`).
"""

import csv
from pathlib import Path
import time
from typing import List, Optional

import numpy as np
import pandas as pd

from .rules import RuleEngine, RuleProfile, build_profile


def _import_can():
    try:
        import can  # type: ignore
        return can
    except ImportError as exc:
        raise ImportError(
            "python-can is required for live SocketCAN monitoring.\n"
            "Install it inside your virtual environment with:\n"
            "    pip install python-can"
        ) from exc


def format_can_id(arbitration_id: int, is_extended_id: bool = False) -> str:
    """Format a SocketCAN integer arbitration ID to normalized hex string."""
    if is_extended_id or arbitration_id > 0x7FF:
        return f"{arbitration_id:08x}"
    return f"{arbitration_id:04x}"


def calibrate_profile_from_bus(
    channel: str = "vcan0",
    duration_seconds: float = 10.0,
    interface: str = "socketcan",
) -> RuleProfile:
    """
    Listen to confirmed-normal live traffic on a SocketCAN channel for
    `duration_seconds` and build a baseline RuleProfile.
    """
    can = _import_can()
    rows = []
    start = time.time()
    deadline = start + duration_seconds

    print(f"[CALIBRATE] Listening on {channel} ({interface}) for {duration_seconds:.1f}s...")
    with can.interface.Bus(channel=channel, interface=interface) as bus:
        while time.time() < deadline:
            remaining = max(0.05, min(0.5, deadline - time.time()))
            msg = bus.recv(timeout=remaining)
            if msg is None:
                continue
            ts = float(msg.timestamp) if msg.timestamp else time.time()
            rows.append({
                "timestamp": ts,
                "can_id": format_can_id(msg.arbitration_id, msg.is_extended_id),
                "dlc": int(msg.dlc),
            })

    if not rows:
        raise RuntimeError(
            f"No CAN frames received on '{channel}' during {duration_seconds:.1f}s calibration. "
            f"Make sure traffic is being sent on {channel}."
        )

    df = pd.DataFrame(rows)
    profile = build_profile(df)
    print(f"[CALIBRATE] Captured {len(df)} frames across {len(profile.known_ids)} unique IDs.")
    return profile


def monitor_bus(
    engine: RuleEngine,
    channel: str = "vcan0",
    interface: str = "socketcan",
    log_csv_path: Optional[Path] = None,
    max_frames: Optional[int] = None,
    print_normal: bool = False,
    stats_interval_sec: float = 5.0,
) -> dict:
    """
    Monitor a live SocketCAN interface and evaluate every frame through `engine`.
    Press Ctrl+C to stop and print latency/detection statistics.
    """
    can = _import_can()
    latencies_ns: List[int] = []

    log_file = None
    csv_writer = None
    if log_csv_path is not None:
        log_csv_path = Path(log_csv_path)
        log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow(["timestamp", "can_id", "dlc", "data_hex", "rule_name", "detail", "latency_us"])

    print(f"[IDS] Monitoring {channel} ({interface})... Press Ctrl+C to stop.")
    last_stats = time.time()

    try:
        with can.interface.Bus(channel=channel, interface=interface) as bus:
            while True:
                if max_frames is not None and engine.total_frames >= max_frames:
                    break

                msg = bus.recv(timeout=0.5)
                now = time.time()

                if msg is None:
                    if now - last_stats >= stats_interval_sec:
                        print(
                            f"[STATUS] frames={engine.total_frames} "
                            f"alerts={engine.flagged_frames}"
                        )
                        last_stats = now
                    continue

                can_id = format_can_id(msg.arbitration_id, msg.is_extended_id)
                dlc = int(msg.dlc)
                data_bytes = list(msg.data[: max(0, min(dlc, 8))])
                ts = float(msg.timestamp) if msg.timestamp else now

                result = engine.process_frame(
                    can_id=can_id,
                    dlc=dlc,
                    data=data_bytes,
                    timestamp=ts,
                )
                latencies_ns.append(result.latency_ns)
                data_hex = " ".join(f"{b:02x}" for b in data_bytes)
                lat_us = result.latency_ns / 1000.0
                stage = getattr(result, "stage", None)
                alert_tag = f"[{stage.upper()}-ALERT]" if stage and stage != "clean" else "[ALERT]"

                if result.is_anomalous:
                    print(
                        f"{alert_tag} ts={ts:.6f} id={can_id} dlc={dlc} "
                        f"data=[{data_hex}] rule={result.rule_name} "
                        f"({lat_us:.1f} us) :: {result.detail}"
                    )
                    if csv_writer is not None:
                        csv_writer.writerow([
                            f"{ts:.6f}",
                            can_id,
                            dlc,
                            data_hex,
                            result.rule_name,
                            result.detail,
                            f"{lat_us:.2f}",
                        ])
                        log_file.flush()
                elif print_normal:
                    print(f"[OK]    ts={ts:.6f} id={can_id} dlc={dlc} data=[{data_hex}] ({lat_us:.1f} us)")

                if now - last_stats >= stats_interval_sec:
                    print(
                        f"[STATUS] frames={engine.total_frames} "
                        f"alerts={engine.flagged_frames}"
                    )
                    last_stats = now
    except KeyboardInterrupt:
        print("\n[IDS] Stopping monitor (Ctrl+C).")
    finally:
        if log_file is not None:
            log_file.close()

    summary = {
        "total_frames": engine.total_frames,
        "flagged_frames": engine.flagged_frames,
        "rule_hits": dict(engine.rule_hits),
        "stage_hits": dict(getattr(engine, "stage_hits", {})),
        "mean_latency_us": float(np.mean(latencies_ns) / 1000.0) if latencies_ns else 0.0,
        "p95_latency_us": float(np.percentile(latencies_ns, 95) / 1000.0) if latencies_ns else 0.0,
        "p99_latency_us": float(np.percentile(latencies_ns, 99) / 1000.0) if latencies_ns else 0.0,
    }

    print("\n--- Live Monitoring Summary ---")
    print(f"Total frames processed: {summary['total_frames']}")
    print(f"Total alerts raised:    {summary['flagged_frames']}")
    if summary["stage_hits"]:
        print(f"Stage breakdown:        {summary['stage_hits']}")
    if summary["rule_hits"]:
        print("Alerts by rule/label:")
        for rule, count in sorted(summary["rule_hits"].items(), key=lambda x: -x[1]):
            print(f"  {rule}: {count}")
    if latencies_ns:
        print(
            f"Per-frame latency (us): mean={summary['mean_latency_us']:.2f}, "
            f"p95={summary['p95_latency_us']:.2f}, p99={summary['p99_latency_us']:.2f}"
        )

    return summary
