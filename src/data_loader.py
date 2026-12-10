"""
Data loading for the HCRL Car-Hacking dataset.

Two entry points:

- load_car_hacking_sample()   -> load the tiny synthetic sample that ships
                                  with this repo, so the pipeline runs today
                                  without waiting on any download.
- load_car_hacking_dir(path)  -> load the *real* dataset once you've
                                  downloaded it (see scripts/download_car_hacking.py
                                  or the README for how to get it).

Both return a pandas DataFrame with columns:
    timestamp, can_id, dlc, data0..data7, flag, label

`flag` is the raw R/T value from the dataset. `label` is a friendlier
string ("normal", "dos", "fuzzy", "spoofing_gear", "spoofing_rpm"),
inferred from the file name for the real dataset, or set directly for
the sample file.
"""

from pathlib import Path
import re
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

from . import config

_NORMAL_RUN_LINE_RE = re.compile(
    r"Timestamp:\s*([0-9.]+)\s+ID:\s*([0-9a-fA-F]+)\s+\S+\s+DLC:\s*(\d+)\s*(.*)"
)


def _read_raw_csv(path: Union[str, Path], max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Read one Car-Hacking CSV.

    IMPORTANT: DLC (data length code) ranges from 0 to 8, so the number
    of comma-separated fields on a line is NOT fixed -- a DLC=4 row has
    4 data-byte fields, not 8. The flag (R/T) is always the LAST field
    on the line, wherever that ends up. Reading this with a fixed
    12-column schema silently misaligns short rows (the flag ends up
    parsed as a data byte), so this parses each line by its own DLC
    instead of assuming every row has 12 fields.

    Handles both the common case (no header row) and files that do have
    a header row -- if the first row's first cell can't be parsed as a
    float timestamp, we assume it's a header and skip it.
    """
    path = Path(path)

    lines = []
    with open(path, "r") as f:
        for raw_line in f:
            stripped = raw_line.rstrip("\r\n")
            if not stripped.strip():
                continue
            lines.append(stripped)
            if max_rows is not None and len(lines) >= max_rows + 1:
                # Read up to max_rows + 1 in case the first row is a header
                break

    if not lines:
        return pd.DataFrame(columns=config.CAR_HACKING_COLUMNS)

    first_cell = lines[0].split(",")[0]
    has_header = True
    try:
        float(first_cell)
        has_header = False
    except ValueError:
        has_header = True
    if has_header:
        lines = lines[1:]

    if max_rows is not None:
        lines = lines[:max_rows]

    if not lines:
        return pd.DataFrame(columns=config.CAR_HACKING_COLUMNS)

    # Vectorized ragged split: pandas pads short rows with None on the
    # right up to the widest row in the file, which is exactly what we
    # need since we look up each row's real fields by position below.
    split_df = pd.Series(lines).str.split(",", expand=True)
    n_cols = split_df.shape[1]
    for i in range(n_cols, 12):
        split_df[i] = None  # pad file-wide in case max DLC in this file is < 8

    timestamp = split_df[0].astype(float)
    can_id = split_df[1].str.strip().str.lower()
    dlc = split_df[2].astype(int)

    arr = split_df.to_numpy(dtype=object)
    row_idx = np.arange(len(arr))
    flag_col_idx = (3 + dlc).to_numpy()
    flag = pd.Series(arr[row_idx, flag_col_idx]).astype(str).str.strip().to_numpy()

    out = {"timestamp": timestamp, "can_id": can_id, "dlc": dlc}
    dlc_vals = dlc.to_numpy()
    for i in range(8):
        col_vals = arr[:, 3 + i]
        valid = dlc_vals > i  # this data byte only exists if DLC is large enough
        out[f"data{i}"] = np.where(valid, col_vals, None)
    out["flag"] = flag

    return pd.DataFrame(out)


def _infer_label_from_filename(path: Union[str, Path]) -> str:
    name = Path(path).stem.lower()
    for keyword, label in config.CAR_HACKING_FILE_LABELS.items():
        if keyword in name:
            return label
    return "unknown"


def load_car_hacking_file(
    path: Union[str, Path],
    attack_label: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load a single Car-Hacking CSV file and attach a `label` column.

    Each file (e.g. DoS_dataset.csv) contains a MIX of normal (flag='R')
    and injected (flag='T') messages -- typically well over half the
    rows in an "attack" file are actually normal background traffic
    that the attack was injected into. So the label is NOT the file's
    attack type for every row: it's "normal" wherever flag=='R', and
    the file's attack type only where flag=='T'.

    `attack_label` is what T-flagged rows in this file get labeled;
    if not given, it's inferred from the file name (e.g. "dos").
    """
    df = _read_raw_csv(path, max_rows=max_rows)
    attack_label = attack_label if attack_label is not None else _infer_label_from_filename(path)
    df["label"] = np.where(df["flag"] == "R", "normal", attack_label)
    return df


def load_normal_run_txt(
    path: Union[str, Path] = config.CAR_HACKING_RAW_DIR / "normal_run_data" / "normal_run_data.txt",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load the HCRL `normal_run_data.txt` log format into the canonical schema.
    Lines look like:
        Timestamp: 1479121434.850202        ID: 0350    000    DLC: 8    05 28 84 ...
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Normal run file not found: {path}")

    rows = []
    with open(path, "r") as f:
        for line in f:
            m = _NORMAL_RUN_LINE_RE.search(line)
            if not m:
                continue
            ts = float(m.group(1))
            can_id = m.group(2).strip().lower().zfill(4)
            dlc = int(m.group(3))
            byte_tokens = m.group(4).strip().split()
            row = {"timestamp": ts, "can_id": can_id, "dlc": dlc}
            for i in range(8):
                row[f"data{i}"] = byte_tokens[i].lower() if i < dlc and i < len(byte_tokens) else None
            row["flag"] = "R"
            row["label"] = "normal"
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break

    if not rows:
        cols = list(config.CAR_HACKING_COLUMNS) + ["label"]
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def load_car_hacking_dir(
    dir_path: Union[str, Path] = config.CAR_HACKING_RAW_DIR,
    max_rows_per_file: Optional[int] = None,
    files: Optional[Sequence[str]] = None,
    include_source: bool = False,
) -> pd.DataFrame:
    """
    Load every *.csv file in `dir_path` (default: data/raw/car_hacking/)
    and concatenate them into one labeled DataFrame.

    Raises FileNotFoundError with a helpful message if the folder is
    empty, since "silently return nothing" is a bad failure mode for a
    dataset you're about to build a rule engine and a model on top of.
    """
    dir_path = Path(dir_path)
    csv_files = sorted(dir_path.glob("*.csv"))
    if files is not None:
        wanted = {name.lower() for name in files}
        csv_files = [f for f in csv_files if f.name.lower() in wanted or f.stem.lower() in wanted]

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {dir_path}.\n"
            f"Download the Car-Hacking dataset first -- see "
            f"scripts/download_car_hacking.py or the README for instructions, "
            f"then place the CSV files in this folder.\n"
            f"In the meantime, use load_car_hacking_sample() to work with the "
            f"small synthetic sample that ships with this repo."
        )

    frames = []
    for f in csv_files:
        part = load_car_hacking_file(f, max_rows=max_rows_per_file)
        if include_source:
            part["source_file"] = f.stem
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    return combined


def load_car_hacking_sample() -> pd.DataFrame:
    """
    Load the small synthetic sample bundled with this repo
    (data/sample/car_hacking_sample.csv).

    This is NOT real data -- it's a hand-generated stand-in that follows
    the same 12-column schema and the same rough attack patterns
    (DoS flood on ID 0000, random-ID fuzzing, fixed-ID spoofing) described
    on the HCRL dataset page, just at a much smaller scale. It exists so
    you can run and test the whole pipeline today, before the real
    dataset is downloaded. Swap to load_car_hacking_dir() for anything
    you intend to report results from.
    """
    df = _read_raw_csv(config.SAMPLE_CSV)
    df["label"] = df["flag"].map({"R": "normal", "T": "attack_unspecified"})
    return df


if __name__ == "__main__":
    sample = load_car_hacking_sample()
    print(sample.head())
    print("\nRows:", len(sample))
    print("\nLabel counts:")
    print(sample["label"].value_counts())
