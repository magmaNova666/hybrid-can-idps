"""
Leakage-aware evaluation helpers.

Le & Alsmadi (2026) found that CAN traffic is so repetitive that a plain
random train/test split leaks near-duplicate frames across both sides,
letting a model score well by memorizing rather than by genuinely
detecting attacks -- they call this the "accuracy trap". These helpers
exist so that lesson is applied by default in this project instead of
being discovered the hard way in December.

Usage:
    from src.evaluation.splitting import deduplicate_frames, leakage_aware_split

    deduped = deduplicate_frames(df)
    train_df, test_df = leakage_aware_split(deduped, test_size=0.2)
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import DATA_BYTE_COLUMNS


def deduplicate_frames(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    keep: str = "first",
) -> pd.DataFrame:
    """
    Drop exact-duplicate CAN frames.

    By default, "duplicate" means identical can_id, dlc, and all eight
    data bytes (i.e. identical payload) -- timestamp is deliberately
    excluded, since the whole point is to catch the same frame content
    repeating over time, not to require an exact timestamp match too.

    Report how much this removed: a very large reduction (as in Le &
    Alsmadi, where >99% of frames were duplicates) is expected and is
    exactly the phenomenon this function exists to surface, not a bug.
    """
    if subset is None:
        subset = ["can_id", "dlc"] + DATA_BYTE_COLUMNS

    before = len(df)
    deduped = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    after = len(deduped)
    reduction_pct = 0.0 if before == 0 else 100.0 * (before - after) / before

    print(
        f"De-duplication: {before:,} rows -> {after:,} unique rows "
        f"({reduction_pct:.2f}% reduction)"
    )
    return deduped


def leakage_aware_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    label_col: str = "label",
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a (already de-duplicated) DataFrame into train/test sets.

    This assumes `df` has already been through deduplicate_frames() --
    splitting first and de-duplicating after would defeat the purpose,
    since duplicates could still land on both sides before the drop.

    stratify=True keeps class proportions roughly consistent across the
    split; for very rare classes (as with the gas-spoofing style classes
    in CICIoV2024) you may need to fall back to stratify=False or a
    reduced number of folds if a class has too few samples to stratify.
    """
    from sklearn.model_selection import train_test_split

    strat_col = df[label_col] if stratify else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_col,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame chronologically (earliest `1 - test_size` -> train,
    latest `test_size` -> test) without shuffling.

    This preserves real inter-arrival timing and sliding-window cadence for
    hybrid (rule + ML) evaluation while preventing future frames from leaking
    into training. If `group_col` (e.g. "source_file") is provided, each
    capture file is split chronologically before concatenating.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    if group_col is not None and group_col in df.columns:
        train_parts = []
        test_parts = []
        for _, grp in df.groupby(group_col, sort=False):
            ordered = grp.sort_values("timestamp").reset_index(drop=True)
            cut = max(1, min(len(ordered) - 1, int(len(ordered) * (1.0 - test_size))))
            train_parts.append(ordered.iloc[:cut])
            test_parts.append(ordered.iloc[cut:])
        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)
        return train_df, test_df

    ordered = df.sort_values("timestamp").reset_index(drop=True)
    cut = max(1, min(len(ordered) - 1, int(len(ordered) * (1.0 - test_size))))
    return ordered.iloc[:cut].reset_index(drop=True), ordered.iloc[cut:].reset_index(drop=True)


if __name__ == "__main__":
    # Quick smoke test against the bundled sample data.
    from ..data_loader import load_car_hacking_sample

    sample = load_car_hacking_sample()
    deduped = deduplicate_frames(sample)
    train_df, test_df = leakage_aware_split(deduped)
    print("Train rows:", len(train_df), " Test rows:", len(test_df))
