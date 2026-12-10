"""
Hybrid Rule-Based + Machine Learning / Deep Learning CAN IDS -- November milestone.

Two-stage cascaded architecture:
  - Stage 1 (Fast Path, ~1 us/frame): Stateful `RuleEngine` checks DLC bounds,
    CAN ID whitelist, per-ID DLC, inter-arrival timing, sliding-window rate,
    and byte signatures. Known/volumetric anomalies (DoS, Fuzzy, invalid DLC)
    are caught immediately at microsecond latency.
  - Stage 2 (Deep Inspection): Frames that pass Stage 1 are inspected by a
    trained ML or PyTorch Deep Learning classifier over causal zero-skew
    features (`StreamingFeatureExtractor`), catching stealthy payload-spoofing
    attacks (e.g., Gear/RPM spoofing) that obey timing and ID rules.

Also supports `"rule_only"` and `"ml_only"` modes for fair ablation benchmarks.
"""

from collections import Counter
from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .config import DATA_BYTE_COLUMNS
from .ml.features import CAUSAL_FEATURE_COLUMNS, StreamingFeatureExtractor, extract_causal_features
from .rule_engine.rules import RuleEngine, RuleResult, normalize_can_id


@dataclass
class HybridResult:
    is_anomalous: bool
    stage: str = "clean"          # "clean" | "rule" | "ml"
    predicted_label: str = "normal"
    rule_name: Optional[str] = None
    attack_probability: float = 0.0
    detail: Optional[str] = None
    latency_ns: int = 0


def _pick_attack_label(probs: np.ndarray, classes: List[str], normal_idx: Optional[int], normal_label: str) -> str:
    """Return the predicted label, preferring the top attack class when flagging."""
    best_idx = int(np.argmax(probs))
    pred_label = classes[best_idx]
    if pred_label != normal_label or normal_idx is None or len(classes) <= 1:
        return pred_label
    # If attack_prob >= threshold but argmax was normal (e.g. threshold < 0.5),
    # pick the highest-scoring non-normal attack class for informative reporting.
    masked = probs.copy()
    masked[normal_idx] = -1.0
    return classes[int(np.argmax(masked))]


class HybridCANIDS:
    """
    Cascaded Hybrid Intrusion Detection System combining `RuleEngine` (Stage 1)
    and a trained ML/DL classifier (Stage 2).
    """

    VALID_MODES = ("hybrid", "rule_only", "ml_only")

    def __init__(
        self,
        rule_engine: Optional[RuleEngine] = None,
        ml_model: Optional[object] = None,
        ml_threshold: float = 0.5,
        mode: str = "hybrid",
        normal_label: str = "normal",
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got '{mode}'")
        if mode in ("hybrid", "rule_only") and rule_engine is None:
            raise ValueError(f"rule_engine is required for mode='{mode}'")
        if mode in ("hybrid", "ml_only") and ml_model is None:
            raise ValueError(f"ml_model is required for mode='{mode}'")

        self.rule_engine = rule_engine
        self.ml_model = ml_model
        self.ml_threshold = float(ml_threshold)
        self.mode = mode
        self.normal_label = normal_label

        self.feature_extractor = StreamingFeatureExtractor()

        # Telemetry counters (compatible with SocketCAN monitor)
        self.total_frames: int = 0
        self.flagged_frames: int = 0
        self.rule_caught_frames: int = 0
        self.ml_inspected_frames: int = 0
        self.ml_caught_frames: int = 0
        self.rule_hits: Counter = Counter()
        self.stage_hits: Counter = Counter()
        self.total_latency_ns: int = 0

    def reset_state(self) -> None:
        if self.rule_engine is not None:
            self.rule_engine.reset_state()
        self.feature_extractor.reset()
        self.total_frames = 0
        self.flagged_frames = 0
        self.rule_caught_frames = 0
        self.ml_inspected_frames = 0
        self.ml_caught_frames = 0
        self.rule_hits.clear()
        self.stage_hits.clear()
        self.total_latency_ns = 0

    def _record(self, result: HybridResult, start_ns: int) -> HybridResult:
        elapsed = time.perf_counter_ns() - start_ns
        result.latency_ns = elapsed
        self.total_frames += 1
        self.total_latency_ns += elapsed
        self.stage_hits[result.stage] += 1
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
    ) -> HybridResult:
        """
        Evaluate one CAN frame in real time and update causal state.
        """
        t0 = time.perf_counter_ns()

        # Always advance causal ML feature state so skipped frames never corrupt
        # inter-arrival or per-ID byte-delta tracking for later frames.
        feat_vec = None
        if self.mode != "rule_only":
            feat_vec = self.feature_extractor.update(
                can_id=can_id,
                dlc=dlc,
                data=data,
                timestamp=timestamp,
            )

        # Stage 1: Fast Rule Engine
        if self.mode in ("hybrid", "rule_only"):
            rule_res: RuleResult = self.rule_engine.process_frame(
                can_id=can_id,
                dlc=dlc,
                data=data,
                timestamp=timestamp,
            )
            if rule_res.is_anomalous:
                self.rule_caught_frames += 1
                res = HybridResult(
                    is_anomalous=True,
                    stage="rule",
                    predicted_label=f"rule:{rule_res.rule_name}",
                    rule_name=rule_res.rule_name,
                    attack_probability=1.0,
                    detail=rule_res.detail,
                )
                return self._record(res, t0)

            if self.mode == "rule_only":
                return self._record(
                    HybridResult(is_anomalous=False, stage="clean", predicted_label=self.normal_label),
                    t0,
                )

        # Stage 2: ML / Deep Learning inspection
        self.ml_inspected_frames += 1
        pred_label, attack_prob, _ = self.ml_model.predict_frame_vector(feat_vec)
        if attack_prob >= self.ml_threshold:
            if pred_label == self.normal_label:
                classes = getattr(self.ml_model, "classes_", [])
                normal_idx = getattr(self.ml_model, "normal_class_idx", None)
                if classes and normal_idx is not None and len(classes) > 1:
                    # Pick most likely attack fallback label
                    non_normal = [c for c in classes if c != self.normal_label]
                    pred_label = non_normal[0] if non_normal else "attack"
            self.ml_caught_frames += 1
            res = HybridResult(
                is_anomalous=True,
                stage="ml",
                predicted_label=pred_label,
                rule_name=f"ml:{pred_label}",
                attack_probability=attack_prob,
                detail=f"ML/DL Stage-2 classified as '{pred_label}' (P(attack)={attack_prob:.3f})",
            )
            return self._record(res, t0)

        return self._record(
            HybridResult(
                is_anomalous=False,
                stage="clean",
                predicted_label=self.normal_label,
                attack_probability=attack_prob,
            ),
            t0,
        )

    def evaluate_dataframe(
        self,
        df: pd.DataFrame,
        exact_per_frame: bool = False,
        latency_sample_size: int = 500,
    ) -> List[HybridResult]:
        """
        Evaluate a timestamp-sorted DataFrame.

        For small DataFrames (`<= 5000` rows) or when `exact_per_frame=True`,
        runs `process_frame()` directly for every row. For larger DataFrames,
        executes Stage 1 sequentially in O(N) and batches Stage 2 ML/DL
        predictions while benchmarking exact per-frame latency on up to
        `latency_sample_size` frames so large evaluations finish in seconds.
        """
        self.reset_state()
        n_rows = len(df)
        if n_rows == 0:
            return []

        if exact_per_frame or n_rows <= 5000:
            return self._evaluate_frame_by_frame(df)

        return self._evaluate_fast_batch(df, latency_sample_size=latency_sample_size)

    def _extract_row_bytes(self, df: pd.DataFrame) -> Tuple[List, List[int], List[float], List[List[int]]]:
        can_ids = df["can_id"].tolist()
        dlcs = [int(d) for d in df["dlc"].tolist()]
        timestamps = [float(t) for t in df["timestamp"].tolist()]

        byte_cols = [c for c in DATA_BYTE_COLUMNS if c in df.columns]
        byte_arrays = [df[c].tolist() for c in byte_cols]
        hex_cache: Dict[str, int] = {}

        parsed_bytes: List[List[int]] = []
        n_bytes = len(byte_arrays)
        for idx in range(n_rows := len(df)):
            limit = min(max(0, dlcs[idx]), n_bytes)
            row_b: List[int] = []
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
                    row_b.append(parsed)
                elif not pd.isna(val):
                    row_b.append(int(val))
            parsed_bytes.append(row_b)
        return can_ids, dlcs, timestamps, parsed_bytes

    def _evaluate_frame_by_frame(self, df: pd.DataFrame) -> List[HybridResult]:
        can_ids, dlcs, timestamps, parsed_bytes = self._extract_row_bytes(df)
        sources = df["source_file"].tolist() if "source_file" in df.columns else None
        results: List[HybridResult] = []
        prev_src = None
        for idx in range(len(df)):
            if sources is not None:
                cur_src = sources[idx]
                if prev_src is not None and cur_src != prev_src:
                    if self.rule_engine is not None:
                        self.rule_engine.prev_ts_by_id.clear()
                        self.rule_engine.window_by_id.clear()
                        self.rule_engine.engine_start_ts = None
                    self.feature_extractor.reset()
                prev_src = cur_src
            results.append(
                self.process_frame(
                    can_id=can_ids[idx],
                    dlc=dlcs[idx],
                    data=parsed_bytes[idx],
                    timestamp=timestamps[idx],
                )
            )
        return results

    def _evaluate_fast_batch(self, df: pd.DataFrame, latency_sample_size: int = 2000) -> List[HybridResult]:
        can_ids, dlcs, timestamps, parsed_bytes = self._extract_row_bytes(df)
        sources = df["source_file"].tolist() if "source_file" in df.columns else None
        n_rows = len(df)
        results: List[Optional[HybridResult]] = [None] * n_rows

        stage2_indices: List[int] = []
        rule_latencies = np.zeros(n_rows, dtype=np.int64)

        # 1. Run Stage 1 sequentially (already ~1 us/frame in pure Python)
        if self.mode in ("hybrid", "rule_only"):
            prev_src = None
            for idx in range(n_rows):
                if sources is not None:
                    cur_src = sources[idx]
                    if prev_src is not None and cur_src != prev_src:
                        self.rule_engine.prev_ts_by_id.clear()
                        self.rule_engine.window_by_id.clear()
                        self.rule_engine.engine_start_ts = None
                    prev_src = cur_src
                t0 = time.perf_counter_ns()
                r_res = self.rule_engine.process_frame(
                    can_id=can_ids[idx],
                    dlc=dlcs[idx],
                    data=parsed_bytes[idx],
                    timestamp=timestamps[idx],
                )
                elapsed = time.perf_counter_ns() - t0
                rule_latencies[idx] = elapsed
                if r_res.is_anomalous:
                    self.rule_caught_frames += 1
                    self.flagged_frames += 1
                    self.stage_hits["rule"] += 1
                    if r_res.rule_name:
                        self.rule_hits[r_res.rule_name] += 1
                    results[idx] = HybridResult(
                        is_anomalous=True,
                        stage="rule",
                        predicted_label=f"rule:{r_res.rule_name}",
                        rule_name=r_res.rule_name,
                        attack_probability=1.0,
                        detail=r_res.detail,
                        latency_ns=elapsed,
                    )
                elif self.mode == "rule_only":
                    self.stage_hits["clean"] += 1
                    results[idx] = HybridResult(
                        is_anomalous=False,
                        stage="clean",
                        predicted_label=self.normal_label,
                        latency_ns=elapsed,
                    )
                else:
                    stage2_indices.append(idx)
        else:
            stage2_indices = list(range(n_rows))

        # 2. Batch Stage 2 ML/DL inference on surviving frames
        if stage2_indices and self.mode in ("hybrid", "ml_only"):
            feat_df = extract_causal_features(df)
            feat_sub = feat_df.iloc[stage2_indices]
            feat_arr = feat_sub[CAUSAL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)

            probs = self.ml_model.predict_proba(feat_arr)
            classes = list(getattr(self.ml_model, "classes_", []))
            normal_idx = getattr(self.ml_model, "normal_class_idx", None)

            # Benchmark true single-frame ML inference latency on a representative sample
            sample_n = min(len(feat_arr), max(1, latency_sample_size))
            sample_latencies = np.empty(sample_n, dtype=np.int64)
            for s_i in range(sample_n):
                _, _, ml_ns = self.ml_model.predict_frame_vector(feat_arr[s_i])
                sample_latencies[s_i] = ml_ns
            median_ml_ns = int(np.median(sample_latencies))

            for pos, row_idx in enumerate(stage2_indices):
                self.ml_inspected_frames += 1
                row_probs = probs[pos]
                attack_prob = (
                    float(1.0 - row_probs[normal_idx])
                    if normal_idx is not None
                    else float(np.max(row_probs))
                )
                est_ns = int(rule_latencies[row_idx]) + (
                    int(sample_latencies[pos]) if pos < sample_n else median_ml_ns
                )

                if attack_prob >= self.ml_threshold:
                    pred_label = _pick_attack_label(row_probs, classes, normal_idx, self.normal_label)
                    self.ml_caught_frames += 1
                    self.flagged_frames += 1
                    self.stage_hits["ml"] += 1
                    self.rule_hits[f"ml:{pred_label}"] += 1
                    results[row_idx] = HybridResult(
                        is_anomalous=True,
                        stage="ml",
                        predicted_label=pred_label,
                        rule_name=f"ml:{pred_label}",
                        attack_probability=attack_prob,
                        detail=f"ML/DL Stage-2 classified as '{pred_label}' (P(attack)={attack_prob:.3f})",
                        latency_ns=est_ns,
                    )
                else:
                    self.stage_hits["clean"] += 1
                    results[row_idx] = HybridResult(
                        is_anomalous=False,
                        stage="clean",
                        predicted_label=self.normal_label,
                        attack_probability=attack_prob,
                        latency_ns=est_ns,
                    )

        self.total_frames = n_rows
        final_results = [r for r in results if r is not None]
        self.total_latency_ns = sum(r.latency_ns for r in final_results)
        return final_results
