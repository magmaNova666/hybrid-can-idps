"""
Causal, zero-skew CAN feature extraction for both O(N) offline batch processing
and O(1)-per-frame live SocketCAN / hybrid streaming inference.

Both `StreamingFeatureExtractor.update(...)` and `extract_causal_features(df)`
produce the exact same feature vector in `CAUSAL_FEATURE_COLUMNS`, guaranteeing
train/serve consistency.
"""

from collections import deque
import math
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..config import DATA_BYTE_COLUMNS
from ..rule_engine.rules import normalize_can_id

CAUSAL_FEATURE_COLUMNS: List[str] = [
    "can_id_num",
    "dlc",
    "inter_arrival",
    "id_inter_arrival",
    "can_id_prev1",
    "can_id_prev2",
    "can_id_prev3",
    "data0_num",
    "data1_num",
    "data2_num",
    "data3_num",
    "data4_num",
    "data5_num",
    "data6_num",
    "data7_num",
    "byte_mean",
    "byte_std",
    "byte_nonzero",
    "byte_entropy",
    "payload_l1_delta",
    "payload_changed_bytes",
]


def _payload_stats(active_bytes: Sequence[int]) -> Tuple[float, float, int, float]:
    """Compute (mean, std, nonzero_count, shannon_entropy) over valid payload bytes."""
    n = len(active_bytes)
    if n == 0:
        return 0.0, 0.0, 0, 0.0

    total = 0
    nonzero = 0
    counts: Dict[int, int] = {}
    for b in active_bytes:
        total += b
        if b != 0:
            nonzero += 1
        counts[b] = counts.get(b, 0) + 1

    mean = total / n
    var = sum((b - mean) ** 2 for b in active_bytes) / n
    std = math.sqrt(var)

    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * math.log2(p)

    return mean, std, nonzero, entropy


class StreamingFeatureExtractor:
    """
    O(1)-per-frame causal feature extractor for live SocketCAN and hybrid IDS.
    """

    def __init__(self) -> None:
        self.prev_ts: Optional[float] = None
        self.prev_ids: Deque[int] = deque([-1, -1, -1], maxlen=3)
        self.prev_ts_by_id: Dict[int, float] = {}
        self.prev_bytes_by_id: Dict[int, List[int]] = {}

    def reset(self) -> None:
        self.prev_ts = None
        self.prev_ids = deque([-1, -1, -1], maxlen=3)
        self.prev_ts_by_id.clear()
        self.prev_bytes_by_id.clear()

    def update(
        self,
        can_id: Union[str, int],
        dlc: int,
        data: Sequence[int],
        timestamp: float,
    ) -> List[float]:
        """
        Update causal state with one incoming frame and return a feature vector
        aligned with `CAUSAL_FEATURE_COLUMNS`.
        """
        if isinstance(can_id, int):
            can_id_num = can_id
        else:
            can_id_num = int(normalize_can_id(can_id), 16)

        dlc_clamped = max(0, min(int(dlc), 8))
        active_bytes = [int(data[i]) & 0xFF for i in range(min(dlc_clamped, len(data)))]

        # Bus-wide inter-arrival time
        if self.prev_ts is None:
            inter_arrival = 0.0
        else:
            inter_arrival = max(0.0, float(timestamp) - self.prev_ts)
        self.prev_ts = float(timestamp)

        # Per-ID inter-arrival time
        prev_id_ts = self.prev_ts_by_id.get(can_id_num)
        if prev_id_ts is None:
            id_inter_arrival = -1.0
        else:
            id_inter_arrival = max(0.0, float(timestamp) - prev_id_ts)
        self.prev_ts_by_id[can_id_num] = float(timestamp)

        # Previous 3 CAN IDs on the bus
        id_prev3, id_prev2, id_prev1 = self.prev_ids[0], self.prev_ids[1], self.prev_ids[2]
        self.prev_ids.append(can_id_num)

        # Fixed 8 data byte slots (-1 if absent)
        padded_bytes = [-1] * 8
        for i, b in enumerate(active_bytes):
            padded_bytes[i] = b

        byte_mean, byte_std, byte_nonzero, byte_entropy = _payload_stats(active_bytes)

        # Per-ID payload delta vs last frame of the same CAN ID
        prev_bytes = self.prev_bytes_by_id.get(can_id_num)
        if prev_bytes is None:
            payload_l1_delta = -1.0
            payload_changed_bytes = -1.0
        else:
            max_len = max(len(active_bytes), len(prev_bytes))
            l1 = 0
            changed = 0
            for i in range(max_len):
                cur_v = active_bytes[i] if i < len(active_bytes) else -1
                old_v = prev_bytes[i] if i < len(prev_bytes) else -1
                if cur_v != old_v:
                    changed += 1
                l1 += abs(cur_v - old_v)
            payload_l1_delta = float(l1)
            payload_changed_bytes = float(changed)

        self.prev_bytes_by_id[can_id_num] = active_bytes

        return [
            float(can_id_num),
            float(dlc_clamped),
            inter_arrival,
            id_inter_arrival,
            float(id_prev1),
            float(id_prev2),
            float(id_prev3),
            *(float(b) for b in padded_bytes),
            byte_mean,
            byte_std,
            float(byte_nonzero),
            byte_entropy,
            payload_l1_delta,
            payload_changed_bytes,
        ]


def extract_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute `CAUSAL_FEATURE_COLUMNS` causally over a DataFrame.

    If `source_file` is present, resets causal state at each file boundary so
    independent CAN captures do not bleed into one another.
    """
    if len(df) == 0:
        return pd.DataFrame(columns=CAUSAL_FEATURE_COLUMNS)

    has_source = "source_file" in df.columns
    extractor = StreamingFeatureExtractor()

    can_ids = df["can_id"].tolist()
    dlcs = df["dlc"].tolist()
    timestamps = df["timestamp"].tolist()
    sources = df["source_file"].tolist() if has_source else None

    byte_cols = [c for c in DATA_BYTE_COLUMNS if c in df.columns]
    byte_lists = [df[c].tolist() for c in byte_cols]
    hex_cache: Dict[str, int] = {}

    rows = np.empty((len(df), len(CAUSAL_FEATURE_COLUMNS)), dtype=np.float32)
    prev_source = None

    for idx in range(len(df)):
        if sources is not None:
            cur_src = sources[idx]
            if prev_source is not None and cur_src != prev_source:
                extractor.reset()
            prev_source = cur_src

        dlc = int(dlcs[idx])
        limit = min(max(0, dlc), len(byte_lists))
        active_bytes: List[int] = []
        for b_i in range(limit):
            val = byte_lists[b_i][idx]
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
                active_bytes.append(parsed)
            elif not pd.isna(val):
                active_bytes.append(int(val))

        rows[idx] = extractor.update(
            can_id=can_ids[idx],
            dlc=dlc,
            data=active_bytes,
            timestamp=float(timestamps[idx]),
        )

    return pd.DataFrame(rows, columns=CAUSAL_FEATURE_COLUMNS, index=df.index)
