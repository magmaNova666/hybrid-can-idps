"""
Classical ML baseline -- September/October milestone.

Provides:
  1. Legacy `extract_features` / `FEATURE_COLUMNS` / `train_baseline`
     (preserved for `scripts/explore_sample.py`).
  2. `ClassicalCANClassifier`: production-ready wrapper supporting Decision Tree,
     Random Forest, Extra Trees, and HistGradientBoosting over the zero-skew
     `CAUSAL_FEATURE_COLUMNS`, with fast single-frame inference and save/load.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import classification_report, f1_score
from sklearn.tree import DecisionTreeClassifier

from ..config import DATA_BYTE_COLUMNS
from .features import CAUSAL_FEATURE_COLUMNS, extract_causal_features


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn the raw hex/string columns into numeric features:
      - can_id_num: CAN ID parsed from hex to int
      - dataN_num: each data byte parsed from hex to int (0-255, or -1 if absent)
      - inter_arrival: time since the previous frame (any ID), seconds
      - can_id_prev1/2/3: the previous 1, 2, and 3 frame IDs (numeric),
        matching the "current + 3 preceding IDs" feature used by
        Bari et al.

    Assumes `df` is already sorted by timestamp (load_car_hacking_dir
    and load_car_hacking_sample both return sorted frames).
    """
    out = df.copy()
    out["can_id_num"] = out["can_id"].apply(lambda x: int(x, 16))

    for col in DATA_BYTE_COLUMNS:
        out[f"{col}_num"] = out[col].apply(lambda x: int(x, 16) if pd.notna(x) else -1)

    out["inter_arrival"] = out["timestamp"].diff().fillna(0.0)

    for lag in (1, 2, 3):
        out[f"can_id_prev{lag}"] = out["can_id_num"].shift(lag).fillna(-1)

    return out


FEATURE_COLUMNS = (
    ["can_id_num", "dlc", "inter_arrival", "can_id_prev1", "can_id_prev2", "can_id_prev3"]
    + [f"{c}_num" for c in DATA_BYTE_COLUMNS]
)


def _build_sklearn_estimator(model_name: str, random_state: int = 42):
    if model_name == "decision_tree":
        return DecisionTreeClassifier(class_weight="balanced", random_state=random_state)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            class_weight="balanced",
            early_stopping=False,
            random_state=random_state,
        )
    raise ValueError(
        f"Unknown model '{model_name}', choose from "
        "'decision_tree', 'random_forest', 'extra_trees', 'hist_gradient_boosting'"
    )


class ClassicalCANClassifier:
    """
    Sklearn-based CAN frame classifier operating on `CAUSAL_FEATURE_COLUMNS`
    with unified `predict_frame_vector` interface for HybridCANIDS.
    """

    def __init__(
        self,
        model_type: str = "random_forest",
        normal_label: str = "normal",
        feature_columns: Optional[List[str]] = None,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.normal_label = normal_label
        self.feature_columns = feature_columns or list(CAUSAL_FEATURE_COLUMNS)
        self.random_state = random_state
        self.estimator = _build_sklearn_estimator(model_type, random_state=random_state)
        self.classes_: List[str] = []
        self.normal_class_idx: Optional[int] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Sequence[str]) -> "ClassicalCANClassifier":
        X_arr = X[self.feature_columns].to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        self.estimator.fit(X_arr, y_arr)
        # Disable multi-process/thread dispatch post-fit so single-frame inference has low latency
        if hasattr(self.estimator, "n_jobs"):
            self.estimator.n_jobs = 1
        self.classes_ = [str(c) for c in self.estimator.classes_]
        self.normal_class_idx = (
            self.classes_.index(self.normal_label) if self.normal_label in self.classes_ else None
        )
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        X_arr = X[self.feature_columns].to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        return self.estimator.predict(X_arr)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        X_arr = X[self.feature_columns].to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        return self.estimator.predict_proba(X_arr)

    def predict_attack_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return P(attack) = 1 - P(normal) for each row in X."""
        probs = self.predict_proba(X)
        if self.normal_class_idx is not None:
            return 1.0 - probs[:, self.normal_class_idx]
        return np.max(probs, axis=1)

    def predict_frame_vector(self, feat_vec: Sequence[float]) -> Tuple[str, float, int]:
        """
        Classify a single causal feature vector.
        Returns `(predicted_label, attack_probability, latency_ns)`.
        """
        t0 = time.perf_counter_ns()
        arr = np.asarray(feat_vec, dtype=np.float32).reshape(1, -1)
        probs = self.estimator.predict_proba(arr)[0]
        best_idx = int(np.argmax(probs))
        pred_label = self.classes_[best_idx]
        if self.normal_class_idx is not None:
            attack_prob = float(1.0 - probs[self.normal_class_idx])
        else:
            attack_prob = 1.0
        latency_ns = time.perf_counter_ns() - t0
        return pred_label, attack_prob, latency_ns

    def save(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_type,
                "normal_label": self.normal_label,
                "feature_columns": self.feature_columns,
                "random_state": self.random_state,
                "estimator": self.estimator,
                "classes_": self.classes_,
                "normal_class_idx": self.normal_class_idx,
            },
            out_path,
        )
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ClassicalCANClassifier":
        payload = joblib.load(Path(path))
        obj = cls(
            model_type=payload["model_type"],
            normal_label=payload["normal_label"],
            feature_columns=payload["feature_columns"],
            random_state=payload.get("random_state", 42),
        )
        obj.estimator = payload["estimator"]
        if hasattr(obj.estimator, "n_jobs"):
            obj.estimator.n_jobs = 1
        obj.classes_ = payload["classes_"]
        obj.normal_class_idx = payload["normal_class_idx"]
        return obj


def train_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str = "label",
    model: str = "random_forest",
    use_causal_features: bool = False,
) -> Tuple[object, dict]:
    """
    Train a classical ML baseline and report accuracy, F1-macro, and a full
    classification report on the test set.
    """
    if use_causal_features:
        train_feat = extract_causal_features(train_df)
        test_feat = extract_causal_features(test_df)
        feat_cols = CAUSAL_FEATURE_COLUMNS
    else:
        train_feat = extract_features(train_df)
        test_feat = extract_features(test_df)
        feat_cols = FEATURE_COLUMNS

    X_train, y_train = train_feat[feat_cols], train_df[label_col]
    X_test, y_test = test_feat[feat_cols], test_df[label_col]

    clf = _build_sklearn_estimator(model)

    print(
        f"Fitting {model} on {len(X_train):,} rows -- this can take a couple of "
        f"minutes on a large dataset, especially on a VM with few CPU cores. "
        f"Not stuck, just working."
    )
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"Done fitting in {time.time() - t0:.1f}s.")
    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": clf.score(X_test, y_test),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "report": classification_report(y_test, y_pred, zero_division=0),
    }
    return clf, metrics


if __name__ == "__main__":
    from ..data_loader import load_car_hacking_sample
    from ..evaluation.splitting import deduplicate_frames, leakage_aware_split

    sample = load_car_hacking_sample()
    deduped = deduplicate_frames(sample)
    train_df, test_df = leakage_aware_split(deduped, stratify=False)

    clf, metrics = train_baseline(train_df, test_df, model="random_forest")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"F1-macro: {metrics['f1_macro']:.3f}")
    print(metrics["report"])
