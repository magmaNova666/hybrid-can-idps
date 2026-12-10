"""
Tests for the rule-based detection engine.
Run with: pytest tests/test_rules.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_car_hacking_sample
from src.rule_engine.rules import (
    RuleEngine,
    RuleProfile,
    build_profile,
    check_data_patterns,
    check_dlc_valid,
    check_frequency,
    check_id_dlc,
    check_known_id,
    check_timing,
    evaluate_batch,
    evaluate_frame,
)


def test_dlc_valid():
    assert check_dlc_valid(0).is_anomalous is False
    assert check_dlc_valid(8).is_anomalous is False


def test_dlc_invalid():
    assert check_dlc_valid(9).is_anomalous is True
    assert check_dlc_valid(-1).is_anomalous is True


def test_known_id_pass():
    known = {"0316", "05a2"}
    assert check_known_id("0316", known).is_anomalous is False
    assert check_known_id(" 0316 ", known).is_anomalous is False


def test_known_id_fail():
    known = {"0316", "05a2"}
    result = check_known_id("ffff", known)
    assert result.is_anomalous is True
    assert result.rule_name == "unknown_id"


def test_id_dlc_mismatch():
    expected_dlcs = {"0316": {8}}
    assert check_id_dlc("0316", 8, expected_dlcs).is_anomalous is False
    res = check_id_dlc("0316", 2, expected_dlcs)
    assert res.is_anomalous is True
    assert res.rule_name == "id_dlc_mismatch"


def test_frequency_within_tolerance():
    result = check_frequency("0316", observed_rate_hz=100, expected_rate_hz=100, tolerance=0.5)
    assert result.is_anomalous is False


def test_frequency_above_tolerance():
    result = check_frequency("0316", observed_rate_hz=200, expected_rate_hz=100, tolerance=0.5)
    assert result.is_anomalous is True
    assert result.rule_name == "frequency_anomaly"


def test_frequency_dos_flood():
    result = check_frequency("0000", observed_rate_hz=3333, expected_rate_hz=1.0, tolerance=0.5)
    assert result.is_anomalous is True


def test_timing_normal():
    result = check_timing("0316", current_ts=1.0, prev_ts=0.0, min_interval=0.001, max_interval=1.0)
    assert result.is_anomalous is False


def test_timing_flood():
    result = check_timing("0000", current_ts=0.0001, prev_ts=0.0, min_interval=0.001, max_interval=1.0)
    assert result.is_anomalous is True
    assert result.rule_name == "timing_too_fast"


def test_signature_match():
    sigs = {"0316": [(0, 0xFF)]}
    assert check_data_patterns("0316", [0x10, 0x20], signatures=sigs).is_anomalous is False
    res = check_data_patterns("0316", [0xFF, 0x20], signatures=sigs)
    assert res.is_anomalous is True
    assert res.rule_name == "signature_match"


def test_build_profile_and_roundtrip_json(tmp_path):
    df = load_car_hacking_sample()
    normal_df = df[df["flag"] == "R"]
    profile = build_profile(normal_df, signatures={"0316": [(0, 0xFF)]})

    assert len(profile.known_ids) > 0
    assert len(profile.expected_rates) == len(profile.known_ids)
    assert len(profile.expected_dlcs) == len(profile.known_ids)

    saved = profile.save(tmp_path / "rule_profile.json")
    loaded = RuleProfile.load(saved)
    assert loaded.known_ids == profile.known_ids
    assert loaded.expected_dlcs == profile.expected_dlcs
    assert loaded.signatures == profile.signatures


def test_rule_engine_sliding_window_catches_burst():
    profile = RuleProfile(
        known_ids={"0316"},
        expected_rates={"0316": 10.0},
        timing_min={"0316": 0.001},
        timing_max={"0316": 0.5},
        expected_dlcs={"0316": {8}},
    )
    engine = RuleEngine(profile=profile, tolerance=0.5, window_seconds=1.0)

    # Normal spacing (0.1s -> 10 Hz) should pass
    for i in range(10):
        res = engine.process_frame("0316", 8, [1] * 8, timestamp=i * 0.1)
        assert res.is_anomalous is False

    # Inject rapid burst above 15 Hz upper bound while keeping gap >= timing_min (0.002s)
    flagged = []
    t = 1.0
    for _ in range(25):
        t += 0.005
        res = engine.process_frame("0316", 8, [1] * 8, timestamp=t)
        if res.is_anomalous:
            flagged.append(res.rule_name)

    assert "frequency_anomaly" in flagged


def test_evaluate_frame_dlc_only():
    frame_bad = {"can_id": "0316", "dlc": 9, "timestamp": 0.0}
    result_bad = evaluate_frame(frame_bad, profile=None)
    assert result_bad.is_anomalous is True
    assert result_bad.rule_name == "invalid_dlc"

    frame_ok = {"can_id": "0316", "dlc": 8, "timestamp": 0.0}
    result_ok = evaluate_frame(frame_ok, profile=None)
    assert result_ok.is_anomalous is False


def test_evaluate_batch_with_profile():
    df = load_car_hacking_sample()
    normal_df = df[df["flag"] == "R"]
    profile = build_profile(normal_df)
    results = evaluate_batch(df, profile, tolerance=0.5)
    assert len(results) == len(df)
    flagged = sum(1 for r in results if r.is_anomalous)
    assert flagged > 0


if __name__ == "__main__":
    test_dlc_valid()
    test_dlc_invalid()
    test_known_id_pass()
    test_known_id_fail()
    test_id_dlc_mismatch()
    test_frequency_within_tolerance()
    test_frequency_above_tolerance()
    test_frequency_dos_flood()
    test_timing_normal()
    test_timing_flood()
    test_signature_match()
    test_evaluate_frame_dlc_only()
    test_evaluate_batch_with_profile()
    print("All rule engine tests passed.")
