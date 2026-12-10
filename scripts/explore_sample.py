"""
Run this today to confirm the pipeline works end to end, using the
bundled synthetic sample -- no dataset download required.

    python scripts/explore_sample.py

Once the real dataset is in data/raw/car_hacking/, switch
load_car_hacking_sample() to load_car_hacking_dir() and rerun.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_car_hacking_sample
from src.evaluation.splitting import deduplicate_frames, leakage_aware_split
from src.ml.baseline import train_baseline

print("=" * 60)
print("1. Loading data")
print("=" * 60)
df = load_car_hacking_sample()
print(f"Loaded {len(df)} frames")
print(df["label"].value_counts())

print("\n" + "=" * 60)
print("2. De-duplicating (the accuracy-trap lesson, applied by default)")
print("=" * 60)
deduped = deduplicate_frames(df)

print("\n" + "=" * 60)
print("3. Leakage-aware train/test split")
print("=" * 60)
# This tiny sample has very few unique rows once de-duplicated, and some
# labels may have only 1-2 examples -- so stratify is turned off here.
# Turn it back on once you're working with the real dataset.
train_df, test_df = leakage_aware_split(deduped, stratify=False)
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

print("\n" + "=" * 60)
print("4. Baseline classifier (Random Forest)")
print("=" * 60)
clf, metrics = train_baseline(train_df, test_df, model="random_forest")
print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"F1-macro: {metrics['f1_macro']:.3f}")
print()
print(metrics["report"])

print(
    "\nReminder: these numbers are from a tiny synthetic sample and mean "
    "nothing on their own -- rerun this same script against the real "
    "Car-Hacking data once it's downloaded."
)
