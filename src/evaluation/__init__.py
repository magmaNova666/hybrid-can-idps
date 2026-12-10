"""Leakage-aware splitting and IDS evaluation metrics."""

from .metrics import compute_detection_metrics, metrics_to_dataframe, save_evaluation_artifacts
from .splitting import chronological_split, deduplicate_frames, leakage_aware_split

__all__ = [
    "chronological_split",
    "compute_detection_metrics",
    "deduplicate_frames",
    "leakage_aware_split",
    "metrics_to_dataframe",
    "save_evaluation_artifacts",
]
