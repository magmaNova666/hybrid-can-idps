"""
Evaluation metrics, per-attack breakdown, comparative benchmarking, and
publication-ready visualization helpers -- December milestone.
"""

from collections import Counter
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def compute_detection_metrics(
    y_true_labels: Sequence[str],
    y_pred_anomalous: Sequence[Union[bool, int]],
    stages: Optional[Sequence[str]] = None,
    latencies_ns: Optional[Sequence[int]] = None,
    normal_label: str = "normal",
) -> dict:
    """
    Compute comprehensive IDS evaluation metrics:
      - Confusion matrix (TP, FP, FN, TN)
      - Accuracy, Precision (attack), Recall (attack), F1-Attack, F1-Macro, FPR, FNR
      - Per-attack-type recall and Stage 1 (rule) vs Stage 2 (ml) breakdown
      - Latency percentiles (mean, p50, p95, p99 in us) and throughput (FPS)
    """
    labels_arr = np.asarray([str(x) for x in y_true_labels])
    y_true_bin = (labels_arr != normal_label).astype(int)
    y_pred_bin = np.asarray([1 if bool(p) else 0 for p in y_pred_anomalous], dtype=int)

    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    total = len(y_true_bin)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_attack = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    f1_macro = float(f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    stages_arr = np.asarray(list(stages)) if stages is not None else None
    per_attack: Dict[str, dict] = {}
    for lbl in sorted(set(labels_arr)):
        if lbl == normal_label:
            continue
        mask = labels_arr == lbl
        cnt = int(np.sum(mask))
        detected = int(np.sum(y_pred_bin[mask] == 1))
        entry = {
            "count": cnt,
            "detected": detected,
            "recall": detected / cnt if cnt > 0 else 0.0,
        }
        if stages_arr is not None:
            caught_stages = stages_arr[mask & (y_pred_bin == 1)]
            entry["by_stage"] = dict(Counter(caught_stages.tolist()))
        per_attack[lbl] = entry

    stage_counts = dict(Counter(stages_arr.tolist())) if stages_arr is not None else {}

    latency_us = {}
    if latencies_ns is not None and len(latencies_ns) > 0:
        lat = np.asarray(latencies_ns, dtype=np.float64)
        mean_ns = float(np.mean(lat))
        latency_us = {
            "mean": mean_ns / 1000.0,
            "p50": float(np.percentile(lat, 50) / 1000.0),
            "p95": float(np.percentile(lat, 95) / 1000.0),
            "p99": float(np.percentile(lat, 99) / 1000.0),
            "throughput_fps": float(1e9 / mean_ns) if mean_ns > 0 else 0.0,
        }

    return {
        "total_frames": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_attack": float(f1_attack),
        "f1_macro": float(f1_macro),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "per_attack": per_attack,
        "stage_counts": stage_counts,
        "latency_us": latency_us,
    }


def metrics_to_dataframe(results_by_system: Dict[str, dict]) -> pd.DataFrame:
    """Flatten system metric dicts into a comparison DataFrame."""
    rows = []
    for name, m in results_by_system.items():
        lat = m.get("latency_us", {})
        cm = m.get("confusion_matrix", {})
        stages = m.get("stage_counts", {})
        rows.append({
            "system": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_attack": m["f1_attack"],
            "f1_macro": m["f1_macro"],
            "fpr": m["fpr"],
            "tp": cm.get("tp", 0),
            "fp": cm.get("fp", 0),
            "fn": cm.get("fn", 0),
            "tn": cm.get("tn", 0),
            "caught_rule": stages.get("rule", 0),
            "caught_ml": stages.get("ml", 0),
            "mean_latency_us": lat.get("mean", 0.0),
            "p95_latency_us": lat.get("p95", 0.0),
            "throughput_fps": lat.get("throughput_fps", 0.0),
        })
    return pd.DataFrame(rows)


def save_evaluation_artifacts(
    results_by_system: Dict[str, dict],
    output_dir: Union[str, Path],
) -> Dict[str, Path]:
    """
    Save JSON summary, CSV comparison table, and matplotlib comparison plots
    into `output_dir`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    json_path = out / "comparison_summary.json"
    json_path.write_text(json.dumps(results_by_system, indent=2), encoding="utf-8")
    saved["json"] = json_path

    comp_df = metrics_to_dataframe(results_by_system)
    csv_path = out / "comparison_table.csv"
    comp_df.to_csv(csv_path, index=False)
    saved["csv"] = csv_path

    if len(comp_df) == 0:
        return saved

    # Plot 1: Detection Performance (F1-Macro, Recall, FPR)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(comp_df))
    w = 0.25
    ax.bar(x - w, comp_df["f1_macro"], width=w, label="F1-Macro", color="#2563eb")
    ax.bar(x, comp_df["recall"], width=w, label="Attack Recall", color="#16a34a")
    ax.bar(x + w, comp_df["fpr"], width=w, label="False Positive Rate", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["system"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score / Rate")
    ax.set_title("CAN IDS Detection Performance Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    perf_plot = out / "f1_and_recall_comparison.png"
    fig.savefig(perf_plot, dpi=150)
    plt.close(fig)
    saved["perf_plot"] = perf_plot

    # Plot 2: Per-Attack Recall Breakdown
    attack_types = sorted({
        atk for m in results_by_system.values() for atk in m.get("per_attack", {}).keys()
    })
    if attack_types:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        systems = list(results_by_system.keys())
        x = np.arange(len(attack_types))
        bar_w = 0.8 / max(1, len(systems))
        for s_idx, sys_name in enumerate(systems):
            recalls = [
                results_by_system[sys_name].get("per_attack", {}).get(atk, {}).get("recall", 0.0)
                for atk in attack_types
            ]
            offset = (s_idx - (len(systems) - 1) / 2.0) * bar_w
            ax.bar(x + offset, recalls, width=bar_w, label=sys_name)
        ax.set_xticks(x)
        ax.set_xticklabels(attack_types, rotation=15, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Detection Recall")
        ax.set_title("Per-Attack-Type Detection Recall")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        atk_plot = out / "per_attack_detection.png"
        fig.savefig(atk_plot, dpi=150)
        plt.close(fig)
        saved["per_attack_plot"] = atk_plot

    # Plot 3: Mean & p95 Per-Frame Latency
    if comp_df["mean_latency_us"].sum() > 0:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(comp_df))
        w = 0.35
        ax.bar(x - w / 2, comp_df["mean_latency_us"], width=w, label="Mean Latency (us)", color="#0ea5e9")
        ax.bar(x + w / 2, comp_df["p95_latency_us"], width=w, label="p95 Latency (us)", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["system"], rotation=15, ha="right")
        ax.set_ylabel("Latency (microseconds / frame)")
        ax.set_title("Per-Frame Processing Latency Comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        lat_plot = out / "latency_comparison.png"
        fig.savefig(lat_plot, dpi=150)
        plt.close(fig)
        saved["latency_plot"] = lat_plot

    return saved
