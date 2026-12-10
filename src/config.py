"""
Central configuration: file paths and dataset schema constants.

Keeping these in one place means the rule engine, ML pipeline, and
evaluation code all agree on column names and folder locations, so
nothing three months from now silently disagrees with how the data
loader named things today.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CAR_HACKING_RAW_DIR = RAW_DIR / "car_hacking"
CICIOV2024_RAW_DIR = RAW_DIR / "ciciov2024"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROCESSED_DIR / "models"
EVAL_DIR = PROCESSED_DIR / "evaluation"
SAMPLE_DIR = DATA_DIR / "sample"
SAMPLE_CSV = SAMPLE_DIR / "car_hacking_sample.csv"

# ---------------------------------------------------------------------------
# Car-Hacking dataset schema (HCRL, Korea University)
# Source: https://ocslab.hksecurity.net/Datasets/car-hacking-dataset
# No header row in the raw files -- columns are positional.
# ---------------------------------------------------------------------------
CAR_HACKING_COLUMNS = [
    "timestamp",   # seconds, float
    "can_id",      # hex string, e.g. "0316"
    "dlc",         # data length code, 0-8
    "data0", "data1", "data2", "data3",
    "data4", "data5", "data6", "data7",   # hex byte strings, "00".."ff"
    "flag",        # "R" = normal/regular, "T" = injected/attack
]

DATA_BYTE_COLUMNS = ["data0", "data1", "data2", "data3", "data4", "data5", "data6", "data7"]

# Attack labels used across the four Car-Hacking attack files.
# A file-name -> label mapping used by the loader when concatenating
# the individual per-attack CSVs into one labeled DataFrame.
CAR_HACKING_FILE_LABELS = {
    "dos": "dos",
    "denial": "dos",
    "fuzzy": "fuzzy",
    "gear": "spoofing_gear",
    "rpm": "spoofing_rpm",
    "normal": "normal",
    "attack_free": "normal",
}
