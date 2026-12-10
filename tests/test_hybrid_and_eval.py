"""
Tests for HybridCANIDS (Stage 1 RuleEngine + Stage 2 ML/DL) and evaluation metrics.

Run with: pytest tests/test_hybrid_and_eval.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data_loader import load_car_hacking_sample
from src.evaluation.metrics import (
    compute_detection_metrics,
    metrics_to_dataframe,
    save_evaluation_artifacts,
)
from src.evaluation.splitting import chronological_split
from src.hybrid import HybridCANIDS
from src.ml.baseline import ClassicalCANClassifier
from src.ml.features import extract_causal_features
from src.rule_engine.rules import RuleEngine, RuleProfile, build_profile


def _make_synthetic_stealth_dataset():
    """
    Build a tiny dataset with normal ID 0316 (payload bytes ~0x10) and
    stealthy spoofing frames on the SAME ID 0316, SAME DLC=8, SAME 100 Hz
    cadence, but spoofed payload bytes (0xff) -- undetectable by rules alone.
    """
    rows = []
    ts = 0.0
    for i in range(80):
        is_spoof = i >= 60 and (i % 2 == 1)
        val = "ff" if is_spoof else "10"
        rows.append({
            "timestamp": ts,
            "can_id": "0316",
            "dlc": 8,
            **{f"data{b}": val for b in range(8)},
            "flag": "T" if is_spoof else "R",
            "label": "spoofing_gear" if is_spoof else "normal",
        })
        ts += 0.01
    return pd.DataFrame(rows)


def test_hybrid_stage1_short_circuits_and_stage2_catches_stealth_spoof():
    df = _make_synthetic_stealth_dataset()
    train_df = df.iloc[:50]
    normal_train = train_df[train_df["flag"] == "R"]
    profile = build_profile(normal_train)

    # Train Stage-2 ML on a dataset that includes both normal and spoof examples
    feats = extract_causal_features(df)
    clf = ClassicalCANClassifier(model_type="decision_tree")
    clf.fit(feats, df["label"])

    hybrid = HybridCANIDS(
        rule_engine=RuleEngine(profile=profile, tolerance=0.5, check_slow_timing=False),
        ml_model=clf,
        ml_threshold=0.5,
        mode="hybrid",
    )

    # 1. Unknown ID -> Stage 1 fast-path catch, Stage 2 NOT invoked
    res_unknown = hybrid.process_frame("07ff", 8, [0] * 8, timestamp=1.0)
    assert res_unknown.is_anomalous is True
    assert res_unknown.stage == "rule"
    assert res_unknown.rule_name == "unknown_id"
    assert hybrid.ml_inspected_frames == 0

    # 2. Normal frame on 0316 -> passes Stage 1, passes Stage 2
    res_normal = hybrid.process_frame("0316", 8, [0x10] * 8, timestamp=1.01)
    assert res_normal.is_anomalous is False
    assert res_normal.stage == "clean"
    assert hybrid.ml_inspected_frames == 1

    # 3. Stealthy spoof on 0316 at normal cadence (1.02s -> 10ms gap, DLC=8)
    #    Passes Stage 1 rules, caught by Stage 2 ML!
    res_spoof = hybrid.process_frame("0316", 8, [0xFF] * 8, timestamp=1.02)
    assert res_spoof.is_anomalous is True
    assert res_spoof.stage == "ml"
    assert res_spoof.predicted_label == "spoofing_gear"
    assert hybrid.ml_caught_frames == 1


def test_hybrid_batch_matches_frame_by_frame_on_sample():
    df = load_car_hacking_sample()
    train_df, test_df = chronological_split(df, test_size=0.25)
    profile = build_profile(train_df[train_df["flag"] == "R"])

    X_train = extract_causal_features(train_df)
    clf = ClassicalCANClassifier(model_type="random_forest").fit(X_train, train_df["label"])

    def make_hybrid():
        return HybridCANIDS(
            rule_engine=RuleEngine(profile=profile, check_slow_timing=False),
            ml_model=clf,
            mode="hybrid",
        )

    h1 = make_hybrid()
    res_seq = h1.evaluate_dataframe(test_df, exact_per_frame=True)
    h2 = make_hybrid()
    res_fast = h2._evaluate_fast_batch(test_df, latency_sample_size=50)

    assert len(res_seq) == len(res_fast) == len(test_df)
    # Predictions and stages should agree across both paths
    assert [r.is_anomalous for r in res_seq] == [r.is_anomalous for r in res_fast]
    assert [r.stage for r in res_seq] == [r.stage for r in res_fast]


def test_metrics_and_artifact_saving(tmp_path):
    y_true = ["normal", "normal", "dos", "dos", "spoofing_gear", "spoofing_gear"]
    y_pred = [False, True, True, True, True, False]
    stages = ["clean", "rule", "rule", "rule", "ml", "clean"]
    latencies = [800, 900, 750, 820, 45000, 42000]

    m = compute_detection_metrics(y_true, y_pred, stages=stages, latencies_ns=latencies)
    assert m["confusion_matrix"] == {"tp": 3, "fp": 1, "fn": 1, "tn": 1}
    assert m["per_attack"]["dos"]["recall"] == 1.0
    assert m["per_attack"]["spoofing_gear"]["recall"] == 0.5
    assert m["stage_counts"] == {"clean": 2, "rule": 3, "ml": 1}

    comp = {"Hybrid": m}
    df_comp = metrics_to_dataframe(comp)
    assert len(df_comp) == 1
    assert df_comp.loc[0, "caught_rule"] == 3

    saved = save_evaluation_artifacts(comp, tmp_path)
    assert saved["json"].exists()
    assert saved["csv"].exists()
    assert saved["perf_plot"].exists()
    assert saved["per_attack_plot"].exists()
    assert saved["latency_plot"].exists()
