"""
Basic sanity tests for the data loader, run against the bundled sample
so they work offline with no dataset download.

Run with:  pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data_loader import load_car_hacking_sample, load_car_hacking_file, _read_raw_csv
from src.config import CAR_HACKING_COLUMNS
from src.evaluation.splitting import deduplicate_frames


def test_sample_loads():
    df = load_car_hacking_sample()
    assert len(df) > 0


def test_sample_has_expected_columns():
    df = load_car_hacking_sample()
    for col in CAR_HACKING_COLUMNS:
        assert col in df.columns
    assert "label" in df.columns


def test_flag_values_are_r_or_t():
    df = load_car_hacking_sample()
    assert set(df["flag"].unique()) <= {"R", "T"}


def test_dlc_in_valid_range():
    df = load_car_hacking_sample()
    assert df["dlc"].between(0, 8).all()


def test_deduplication_reduces_or_keeps_row_count():
    df = load_car_hacking_sample()
    deduped = deduplicate_frames(df)
    assert len(deduped) <= len(df)
    assert len(deduped) > 0


def test_variable_dlc_rows_parse_correctly(tmp_path):
    """
    Regression test: DLC ranges 0-8, so rows have a variable number of
    fields and the flag is NOT always in the same column position.
    """
    csv_path = tmp_path / "mixed_dlc.csv"
    csv_path.write_text(
        "0.001000,0316,8,11,22,33,44,55,66,77,88,R\n"
        "0.002000,0000,4,aa,bb,cc,dd,T\n"
        "0.003000,018f,0,R\n"
    )
    df = _read_raw_csv(csv_path)

    assert len(df) == 3
    assert list(df["flag"]) == ["R", "T", "R"]
    assert df.loc[0, "data7"] == "88"
    assert pd.isna(df.loc[1, "data4"])
    assert pd.isna(df.loc[2, "data0"])


def test_label_comes_from_flag_not_filename(tmp_path):
    """
    Regression test: a file named e.g. "DoS_dataset.csv" contains BOTH
    normal (R) and injected (T) rows.
    """
    csv_path = tmp_path / "DoS_dataset.csv"
    csv_path.write_text(
        "0.001000,0316,8,11,22,33,44,55,66,77,88,R\n"
        "0.002000,0000,8,00,00,00,00,00,00,00,00,T\n"
    )
    df = load_car_hacking_file(csv_path)
    assert list(df["label"]) == ["normal", "dos"]


if __name__ == "__main__":
    test_sample_loads()
    test_sample_has_expected_columns()
    test_flag_values_are_r_or_t()
    test_dlc_in_valid_range()
    test_deduplication_reduces_or_keeps_row_count()
    print("All tests passed.")
