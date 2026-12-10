"""
Rule-based (signature & specification) detection engine for automotive CAN bus IDS.

Implements deterministic, low-latency checks that flag anomalous frames
without ML:
  1. check_dlc_valid      -- DLC must be 0-8
  2. check_known_id       -- CAN ID must be in the learned whitelist
  3. check_id_dlc         -- DLC must match valid DLCs observed for that CAN ID
  4. check_timing         -- per-ID inter-arrival gap must be within bounds
  5. check_frequency      -- causal sliding-window rate per ID within tolerance
  6. check_data_patterns  -- byte-level signatures for known attack payloads

Provides both stateless helper functions (for unit tests and single-frame
inspection) and a stateful `RuleEngine` class for O(1)-per-frame real-time
streaming (SocketCAN) and O(N) batch evaluation.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import pandas as pd


DEFAULT_SIGNATURES: Dict[str, List[Tuple[int, int]]] = {
    # Map normalized hex CAN ID -> list of (byte_index, forbidden_byte_value)
    # Example: "0cff5a1a": [(0, 0xFF), (3, 0x00)]
}


def normalize_can_id(can_id: Union[str, int]) -> str:
    """Normalize a CAN identifier to stripped lowercase hex string."""
    if isinstance(can_id, int):
        return f"{can_id:04x}"
    return str(can_id).strip().lower()


def parse_data_bytes(raw_bytes: Sequence[Union[str, int, None]], dlc: int = 8) -> List[int]:
    """Convert up to `dlc` hex/int payload entries into integer byte values (0-255)."""
    limit = max(0, min(int(dlc), 8))
    out: List[int] = []
    for i in range(limit):
        if i >= len(raw_bytes):
            break
        val = raw_bytes[i]
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, str):
            s = val.strip()
            if not s or s.lower() == "nan":
                continue
            out.append(int(s, 16))
        else:
            out.append(int(val))
    return out


@dataclass
class RuleResult:
    is_anomalous: bool
    rule_name: Optional[str] = None
    detail: Optional[str] = None
    latency_ns: int = 0


def check_dlc_valid(dlc: int) -> RuleResult:
    """A CAN frame's DLC must be between 0 and 8 inclusive."""
    if 0 <= dlc <= 8:
        return RuleResult(is_anomalous=False)
    return RuleResult(
        is_anomalous=True,
        rule_name="invalid_dlc",
        detail=f"DLC={dlc} is outside the valid 0-8 range",
    )


def check_known_id(can_id: str, known_ids: Set[str]) -> RuleResult:
    """
    CAN ID must be in the whitelist learned from baseline normal traffic.
    """
    norm_id = normalize_can_id(can_id)
    if norm_id in known_ids:
        return RuleResult(is_anomalous=False)
    return RuleResult(
        is_anomalous=True,
        rule_name="unknown_id",
        detail=f"CAN ID {norm_id} not in the learned whitelist of {len(known_ids)} known IDs",
    )


def check_id_dlc(
    can_id: str,
    dlc: int,
    expected_dlcs: Dict[str, Set[int]],
) -> RuleResult:
    """Flag if DLC is valid (0-8) globally, but unexpected for this specific CAN ID."""
    norm_id = normalize_can_id(can_id)
    allowed = expected_dlcs.get(norm_id)
    if not allowed or dlc in allowed:
        return RuleResult(is_anomalous=False)
    allowed_str = ",".join(str(x) for x in sorted(allowed))
    return RuleResult(
        is_anomalous=True,
        rule_name="id_dlc_mismatch",
        detail=f"CAN ID {norm_id}: DLC={dlc} not in expected {{{allowed_str}}}",
    )


def check_frequency(
    can_id: str,
    observed_rate_hz: float,
    expected_rate_hz: float,
    tolerance: float = 0.5,
    check_lower: bool = True,
) -> RuleResult:
    """
    Flag if the observed rate for a CAN ID deviates from its baseline.

    `tolerance` is a fraction (0.5 = 50% deviation allowed).
    Set `check_lower=False` during stream warm-up or when missing frames should
    not trigger alerts.
    """
    norm_id = normalize_can_id(can_id)
    if expected_rate_hz <= 0:
        return RuleResult(is_anomalous=False)

    if observed_rate_hz <= 0:
        if not check_lower:
            return RuleResult(is_anomalous=False)
        return RuleResult(
            is_anomalous=True,
            rule_name="zero_rate",
            detail=f"CAN ID {norm_id}: observed rate is 0 Hz (expected {expected_rate_hz:.1f} Hz)",
        )

    lower = expected_rate_hz * (1.0 - tolerance)
    upper = expected_rate_hz * (1.0 + tolerance)

    if observed_rate_hz > upper:
        return RuleResult(
            is_anomalous=True,
            rule_name="frequency_anomaly",
            detail=(
                f"CAN ID {norm_id}: observed {observed_rate_hz:.1f} Hz is above "
                f"the expected {expected_rate_hz:.1f} Hz +/-{tolerance*100:.0f}%"
            ),
        )

    if check_lower and observed_rate_hz < lower:
        return RuleResult(
            is_anomalous=True,
            rule_name="frequency_anomaly",
            detail=(
                f"CAN ID {norm_id}: observed {observed_rate_hz:.1f} Hz is below "
                f"the expected {expected_rate_hz:.1f} Hz +/-{tolerance*100:.0f}%"
            ),
        )

    return RuleResult(is_anomalous=False)


def check_timing(
    can_id: str,
    current_ts: float,
    prev_ts: Optional[float],
    min_interval: float = 0.0,
    max_interval: float = 1.0,
    check_max: bool = True,
) -> RuleResult:
    """
    Flag if the inter-arrival time for a CAN ID is outside learned bounds.
    """
    if prev_ts is None:
        return RuleResult(is_anomalous=False)

    norm_id = normalize_can_id(can_id)
    gap = current_ts - prev_ts

    if gap < 0:
        # Out-of-order timestamp guard
        return RuleResult(is_anomalous=False)

    if gap < min_interval:
        return RuleResult(
            is_anomalous=True,
            rule_name="timing_too_fast",
            detail=f"CAN ID {norm_id}: gap {gap:.6f}s < minimum {min_interval:.6f}s (possible flood)",
        )
    if check_max and gap > max_interval:
        return RuleResult(
            is_anomalous=True,
            rule_name="timing_too_slow",
            detail=f"CAN ID {norm_id}: gap {gap:.6f}s > maximum {max_interval:.6f}s (possible ECU dropout or delay)",
        )

    return RuleResult(is_anomalous=False)


def check_data_patterns(
    can_id: str,
    data: Sequence[int],
    signatures: Optional[Dict[str, List[Tuple[int, int]]]] = None,
) -> RuleResult:
    """
    Signature check on data bytes for known attack patterns.
    """
    sig_table = DEFAULT_SIGNATURES if signatures is None else signatures
    norm_id = normalize_can_id(can_id)

    if norm_id not in sig_table:
        return RuleResult(is_anomalous=False)

    for byte_idx, bad_value in sig_table[norm_id]:
        if byte_idx < len(data) and data[byte_idx] == bad_value:
            return RuleResult(
                is_anomalous=True,
                rule_name="signature_match",
                detail=f"CAN ID {norm_id}: data[{byte_idx}]={bad_value:#04x} matches attack signature",
            )

    return RuleResult(is_anomalous=False)


@dataclass
class RuleProfile:
    """Baseline profile for CAN IDs, learned from confirmed-normal traffic."""
    known_ids: Set[str]
    expected_rates: Dict[str, float]
    timing_min: Dict[str, float]
    timing_max: Dict[str, float]
    expected_dlcs: Dict[str, Set[int]] = field(default_factory=dict)
    signatures: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "known_ids": sorted(self.known_ids),
            "expected_rates": dict(self.expected_rates),
            "timing_min": dict(self.timing_min),
            "timing_max": dict(self.timing_max),
            "expected_dlcs": {k: sorted(v) for k, v in self.expected_dlcs.items()},
            "signatures": {k: [list(pair) for pair in v] for k, v in self.signatures.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RuleProfile":
        return cls(
            known_ids={normalize_can_id(x) for x in data.get("known_ids", [])},
            expected_rates={normalize_can_id(k): float(v) for k, v in data.get("expected_rates", {}).items()},
            timing_min={normalize_can_id(k): float(v) for k, v in data.get("timing_min", {}).items()},
            timing_max={normalize_can_id(k): float(v) for k, v in data.get("timing_max", {}).items()},
            expected_dlcs={
                normalize_can_id(k): {int(d) for d in v}
                for k, v in data.get("expected_dlcs", {}).items()
            },
            signatures={
                normalize_can_id(k): [(int(pair[0]), int(pair[1])) for pair in v]
                for k, v in data.get("signatures", {}).items()
            },
        )

    def save(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RuleProfile":
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def build_profile(
    df: pd.DataFrame,
    signatures: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    min_samples_for_percentile: int = 20,
) -> RuleProfile:
    """
    Learn a baseline profile from confirmed-normal chronological traffic.

    IMPORTANT: Pass raw (non-deduplicated), timestamp-sorted normal frames
    so expected rates and inter-arrival intervals reflect actual ECU cadence.
    """
    if len(df) == 0:
        raise ValueError("Cannot build RuleProfile from an empty DataFrame.")

    work = df[["timestamp", "can_id", "dlc"]].copy()
    work["can_id"] = work["can_id"].map(normalize_can_id)
    work = work.sort_values("timestamp")

    total_duration = float(work["timestamp"].max() - work["timestamp"].min())
    if total_duration <= 0:
        total_duration = 1.0

    known_ids: Set[str] = set()
    expected_rates: Dict[str, float] = {}
    timing_min: Dict[str, float] = {}
    timing_max: Dict[str, float] = {}
    expected_dlcs: Dict[str, Set[int]] = {}

    for can_id, grp in work.groupby("can_id", sort=False):
        known_ids.add(can_id)
        expected_dlcs[can_id] = {int(d) for d in grp["dlc"].unique()}

        deltas = grp["timestamp"].diff().dropna()
        pos_deltas = deltas[deltas > 0]
        if len(pos_deltas) >= 5 and float(pos_deltas.median()) > 0:
            expected_rates[can_id] = 1.0 / float(pos_deltas.median())
        else:
            expected_rates[can_id] = len(grp) / total_duration

        if len(deltas) >= min_samples_for_percentile:
            low = float(deltas.quantile(0.01))
            high = float(deltas.quantile(0.99))
            timing_min[can_id] = low * 0.5
            timing_max[can_id] = max(high * 2.0, low * 2.0, 1e-4)
        elif len(deltas) > 0:
            timing_min[can_id] = float(deltas.min()) * 0.5
            timing_max[can_id] = max(float(deltas.max()) * 2.0, 1e-4)
        else:
            timing_min[can_id] = 0.0
            timing_max[can_id] = total_duration

    return RuleProfile(
        known_ids=known_ids,
        expected_rates=expected_rates,
        timing_min=timing_min,
        timing_max=timing_max,
        expected_dlcs=expected_dlcs,
        signatures=dict(signatures) if signatures else {},
    )


class RuleEngine:
    """
    Stateful, causal CAN rule engine for both live SocketCAN streams and
    linear-time O(N) offline batch evaluation.
    """

    def __init__(
        self,
        profile: Optional[RuleProfile] = None,
        tolerance: float = 0.5,
        window_seconds: float = 1.0,
        check_slow_timing: bool = True,
        check_low_frequency: bool = False,
        check_per_id_dlc: bool = True,
    ) -> None:
        self.profile = profile
        self.tolerance = tolerance
        self.window_seconds = max(float(window_seconds), 1e-3)
        self.check_slow_timing = check_slow_timing
        self.check_low_frequency = check_low_frequency
        self.check_per_id_dlc = check_per_id_dlc

        self.prev_ts_by_id: Dict[str, float] = {}
        self.window_by_id: Dict[str, Deque[float]] = defaultdict(deque)
        self.engine_start_ts: Optional[float] = None

        # Telemetry counters
        self.total_frames: int = 0
        self.flagged_frames: int = 0
        self.rule_hits: Counter = Counter()
        self.total_latency_ns: int = 0

    def reset_state(self) -> None:
        self.prev_ts_by_id.clear()
        self.window_by_id.clear()
        self.engine_start_ts = None
        self.total_frames = 0
        self.flagged_frames = 0
        self.rule_hits.clear()
        self.total_latency_ns = 0

    def _record(self, result: RuleResult, start_ns: int) -> RuleResult:
        elapsed = time.perf_counter_ns() - start_ns
        result.latency_ns = elapsed
        self.total_frames += 1
        self.total_latency_ns += elapsed
        if result.is_anomalous:
            self.flagged_frames += 1
            if result.rule_name:
                self.rule_hits[result.rule_name] += 1
        return result

    def process_frame(
        self,
        can_id: Union[str, int],
        dlc: int,
        data: Sequence[int],
        timestamp: float,
    ) -> RuleResult:
        """
        Evaluate a single CAN frame in causal real time and update internal state.
        """
        t0 = time.perf_counter_ns()
        norm_id = normalize_can_id(can_id)

        if self.engine_start_ts is None:
            self.engine_start_ts = timestamp

        # 1. Global DLC bounds (0-8)
        dlc_res = check_dlc_valid(dlc)
        if dlc_res.is_anomalous:
            return self._record(dlc_res, t0)

        if self.profile is None:
            return self._record(RuleResult(is_anomalous=False), t0)

        # 2. CAN ID whitelist
        id_res = check_known_id(norm_id, self.profile.known_ids)
        if id_res.is_anomalous:
            return self._record(id_res, t0)

        # 3. Per-ID expected DLC
        if self.check_per_id_dlc and self.profile.expected_dlcs:
            id_dlc_res = check_id_dlc(norm_id, dlc, self.profile.expected_dlcs)
            if id_dlc_res.is_anomalous:
                return self._record(id_dlc_res, t0)

        # 4. Update causal sliding window & previous timestamp for this ID
        prev_ts = self.prev_ts_by_id.get(norm_id)
        self.prev_ts_by_id[norm_id] = timestamp

        dq = self.window_by_id[norm_id]
        dq.append(timestamp)
        cutoff = timestamp - self.window_seconds
        while dq and dq[0] < cutoff:
            dq.popleft()

        # 5. Inter-arrival timing check
        if prev_ts is not None:
            min_int = self.profile.timing_min.get(norm_id, 0.0)
            max_int = self.profile.timing_max.get(norm_id, 1.0)
            timing_res = check_timing(
                norm_id,
                timestamp,
                prev_ts,
                min_interval=min_int,
                max_interval=max_int,
                check_max=self.check_slow_timing,
            )
            if timing_res.is_anomalous:
                return self._record(timing_res, t0)

        # 6. Causal sliding-window frequency check
        expected_rate = self.profile.expected_rates.get(norm_id, 0.0)
        if expected_rate > 0:
            observed_rate = len(dq) / self.window_seconds
            warmed_up = (timestamp - self.engine_start_ts) >= self.window_seconds
            freq_res = check_frequency(
                norm_id,
                observed_rate_hz=observed_rate,
                expected_rate_hz=expected_rate,
                tolerance=self.tolerance,
                check_lower=self.check_low_frequency and warmed_up,
            )
            if freq_res.is_anomalous:
                return self._record(freq_res, t0)

        # 7. Data-byte attack signatures
        sig_res = check_data_patterns(norm_id, data, signatures=self.profile.signatures)
        if sig_res.is_anomalous:
            return self._record(sig_res, t0)

        return self._record(RuleResult(is_anomalous=False), t0)


def evaluate_frame(frame: dict, profile: Optional[RuleProfile] = None) -> RuleResult:
    """
    Stateless single-frame helper (useful for unit tests and ad-hoc checks).
    """
    t0 = time.perf_counter_ns()
    dlc_result = check_dlc_valid(frame["dlc"])
    if dlc_result.is_anomalous:
        dlc_result.latency_ns = time.perf_counter_ns() - t0
        return dlc_result

    if profile is None:
        return RuleResult(is_anomalous=False, latency_ns=time.perf_counter_ns() - t0)

    norm_id = normalize_can_id(frame["can_id"])
    id_result = check_known_id(norm_id, profile.known_ids)
    if id_result.is_anomalous:
        id_result.latency_ns = time.perf_counter_ns() - t0
        return id_result

    if profile.expected_dlcs:
        id_dlc_res = check_id_dlc(norm_id, frame["dlc"], profile.expected_dlcs)
        if id_dlc_res.is_anomalous:
            id_dlc_res.latency_ns = time.perf_counter_ns() - t0
            return id_dlc_res

    prev_ts = frame.get("prev_timestamp")
    if prev_ts is not None:
        min_int = profile.timing_min.get(norm_id, 0.0)
        max_int = profile.timing_max.get(norm_id, 1.0)
        timing_result = check_timing(norm_id, frame["timestamp"], prev_ts, min_int, max_int)
        if timing_result.is_anomalous:
            timing_result.latency_ns = time.perf_counter_ns() - t0
            return timing_result

    raw_bytes = [frame.get(f"data{i}") for i in range(8)]
    data_ints = parse_data_bytes(raw_bytes, dlc=frame["dlc"])
    sig_result = check_data_patterns(norm_id, data_ints, signatures=profile.signatures)
    sig_result.latency_ns = time.perf_counter_ns() - t0
    return sig_result


def evaluate_batch(
    df: pd.DataFrame,
    profile: RuleProfile,
    tolerance: float = 0.5,
    window_seconds: float = 1.0,
    check_slow_timing: bool = True,
    check_low_frequency: bool = False,
) -> List[RuleResult]:
    """
    Run the stateful causal RuleEngine over a timestamp-sorted DataFrame in O(N) time.
    """
    engine = RuleEngine(
        profile=profile,
        tolerance=tolerance,
        window_seconds=window_seconds,
        check_slow_timing=check_slow_timing,
        check_low_frequency=check_low_frequency,
    )

    can_ids = df["can_id"].tolist()
    dlcs = df["dlc"].tolist()
    timestamps = df["timestamp"].tolist()

    byte_cols = [f"data{i}" for i in range(8) if f"data{i}" in df.columns]
    byte_arrays = [df[col].tolist() for col in byte_cols]

    # Precompute a tiny hex->int lookup cache for fast byte parsing
    hex_cache: Dict[str, int] = {}

    results: List[RuleResult] = []
    n_rows = len(df)
    n_bytes = len(byte_arrays)

    for idx in range(n_rows):
        dlc = int(dlcs[idx])
        limit = min(dlc, n_bytes) if dlc > 0 else 0
        data_ints: List[int] = []
        for b_i in range(limit):
            val = byte_arrays[b_i][idx]
            if val is None:
                continue
            if isinstance(val, str):
                parsed = hex_cache.get(val)
                if parsed is None:
                    s = val.strip()
                    if not s or s.lower() == "nan":
                        continue
                    parsed = int(s, 16)
                    hex_cache[val] = parsed
                data_ints.append(parsed)
            elif not pd.isna(val):
                data_ints.append(int(val))

        results.append(
            engine.process_frame(
                can_id=can_ids[idx],
                dlc=dlc,
                data=data_ints,
                timestamp=float(timestamps[idx]),
            )
        )

    return results
