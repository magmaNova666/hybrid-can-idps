"""
Get the real HCRL Car-Hacking dataset onto your machine.

There's no single-command public API for this one (the official copy is
a Dropbox folder, not a package registry), so this script gives you two
options. Run it from the project root: python scripts/download_car_hacking.py

OPTION A -- manual download (no setup, works immediately):
    1. Open the official HCRL page and dataset link:
       https://ocslab.hksecurity.net/Datasets/car-hacking-dataset
       (Dataset Download Link on that page, currently a Dropbox folder)
    2. Download and unzip the CSVs into: data/raw/car_hacking/
    3. You should end up with files whose names contain one of:
       dos, fuzzy, gear, rpm, normal / attack_free
       (the loader matches on these keywords -- see
       src/config.py: CAR_HACKING_FILE_LABELS)

OPTION B -- Kaggle mirror via kagglehub (needs a free Kaggle account
and API token -- https://www.kaggle.com/settings -> Create New Token,
which downloads kaggle.json; kagglehub picks it up automatically from
~/.kaggle/kaggle.json or the KAGGLE_USERNAME/KAGGLE_KEY env vars):

    pip install kagglehub
    python scripts/download_car_hacking.py --kaggle

Either way, cite the original paper if you use this dataset in your
report (see README.md).
"""

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw" / "car_hacking"

# A recent, commonly-used Kaggle mirror of the same HCRL dataset.
# Double-check this still points somewhere sensible before relying on
# it -- Kaggle mirrors occasionally get renamed or taken down; the
# HCRL Dropbox link in the module docstring above is the authoritative
# source either way.
KAGGLE_DATASET = "pranavjha24/car-hacking-dataset"


def download_via_kaggle():
    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "kagglehub isn't installed. Run: pip install kagglehub\n"
            "Or just use the manual download option described in this "
            "file's module docstring."
        )

    print(f"Downloading '{KAGGLE_DATASET}' via kagglehub ...")
    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"Downloaded to kagglehub cache: {cache_path}")

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    csv_files = list(cache_path.rglob("*.csv"))
    if not csv_files:
        raise SystemExit(
            f"No CSV files found under {cache_path}. Check the Kaggle "
            f"dataset contents and adjust KAGGLE_DATASET / this script "
            f"if the layout has changed."
        )

    for f in csv_files:
        shutil.copy(f, TARGET_DIR / f.name)
        print(f"  copied {f.name} -> {TARGET_DIR}")

    print(f"\nDone. {len(csv_files)} CSV file(s) now in {TARGET_DIR}")


def print_manual_instructions():
    print(__doc__)
    print(f"\nTarget folder for either option: {TARGET_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch the Car-Hacking dataset")
    parser.add_argument(
        "--kaggle", action="store_true",
        help="Download automatically via kagglehub instead of showing manual instructions",
    )
    args = parser.parse_args()

    if args.kaggle:
        download_via_kaggle()
    else:
        print_manual_instructions()
