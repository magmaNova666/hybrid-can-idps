"""
Tests for causal feature extraction, chronological/leakage-aware splitting,
classical ML classifiers, PyTorch deep learning model, and normal_run_data loader.

Run with: pytest tests/test_ml_and_splitting.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data_loader import load_car_hacking_sample, load_normal_run_txt
from src.evaluation.splitting import chronological_split
from src.ml.baseline import ClassicalCANClassifier
from src.ml.deep_model import DeepCANClassifier
from src.ml.features import CAUSAL_FEATURE_COLUMNS, StreamingFeatureExtractor, extract_causal_features
from src.rule_engine.rules import parse_data_bytes


def test_causal_batch_matches_streaming_exactly():
    """Verify zero train/serve skew between batch and streaming feature extractors."""
    df = load_car_hacking_sample().iloc[:120].copy()
    batch_feats = extract_causal_features(df)
    assert list(batch_feats.columns) == CAUSAL_FEATURE_COLUMNS

    extractor = StreamingFeatureExtractor()
    stream_rows = []
    for row in df.itertuples(index=False):
        raw_bytes = [getattr(row, f"data{i}", None) for i in range(8)]
        data_ints = parse_data_bytes(raw_bytes, dlc=int(row.dlc))
        stream_rows.append(
            extractor.update(
                can_id=row.can_id,
                dlc=int(row.dlc),
                data=data_ints,
                timestamp=float(row.timestamp),
            )
        )
    stream_arr = np.asarray(stream_rows, dtype=np.float32)
    np.testing.assert_allclose(batch_feats.to_numpy(dtype=np.float32), stream_arr, rtol=1e-5, atol=1e-5)


def test_chronological_split_preserves_order_and_groups():
    df = pd.DataFrame({
        "timestamp": [10.0, 20.0, 30.0, 40.0, 50.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "source_file": ["a"] * 5 + ["b"] * 5,
        "label": ["normal"] * 10,
    })
    train_df, test_df = chronological_split(df, test_size=0.4, group_col="source_file")
    assert len(train_df) == 6
    assert len(test_df) == 4
    assert train_df[train_df["source_file"] == "a"]["timestamp"].max() < test_df[test_df["source_file"] == "a"]["timestamp"].min()
    assert train_df[train_df["source_file"] == "b"]["timestamp"].max() < test_df[test_df["source_file"] == "b"]["timestamp"].min()


def test_classical_classifier_fit_predict_and_roundtrip(tmp_path):
    df = load_car_hacking_sample()
    feats = extract_causal_features(df)
    train_df, test_df = chronological_split(df, test_size=0.2)
    X_train, y_train = feats.iloc[: len(train_df)], train_df["label"]
    X_test = feats.iloc[len(train_df) :]

    clf = ClassicalCANClassifier(model_type="random_forest")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    assert len(preds) == len(X_test)

    saved = clf.save(tmp_path / "rf.joblib")
    loaded = ClassicalCANClassifier.load(saved)
    lbl, prob, lat_ns = loaded.predict_frame_vector(X_test.iloc[0].to_numpy())
    assert lbl in loaded.classes_
    assert 0.0 <= prob <= 1.0
    assert lat_ns > 0


def test_deep_classifier_fit_predict_and_roundtrip(tmp_path):
    df = load_car_hacking_sample()
    feats = extract_causal_features(df)
    train_df, test_df = chronological_split(df, test_size=0.2)
    X_train, y_train = feats.iloc[: len(train_df)], train_df["label"]
    X_test = feats.iloc[len(train_df) :]

    dl = DeepCANClassifier(epochs=3, batch_size=128, device="cpu")
    dl.fit(X_train, y_train)
    probs = dl.predict_proba(X_test)
    assert probs.shape == (len(X_test), len(dl.classes_))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    saved = dl.save(tmp_path / "deep.pt")
    loaded = DeepCANClassifier.load(saved, device="cpu")
    lbl, atk_prob, lat_ns = loaded.predict_frame_vector(X_test.iloc[0].to_numpy())
    assert lbl in loaded.classes_
    assert 0.0 <= atk_prob <= 1.0
    assert lat_ns > 0


def test_load_normal_run_txt(tmp_path):
    txt = tmp_path / "normal_run_data.txt"
    txt.write_text(
        "Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 66 6d 00 00 a2\n"
        "Timestamp: 1479121434.850423        ID: 02b0    000    DLC: 5    14 00 00 00 01\n"
    )
    df = load_normal_run_txt(txt)
    assert len(df) == 2
    assert list(df["can_id"]) == ["0350", "02b0"]
    assert list(df["dlc"]) == [8, 5]
    assert df.loc[1, "data4"] == "01"
    assert pd.isna(df.loc[1, "data5"])
    assert (df["flag"] == "R").all()
