from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def assert_no_group_leakage(y: np.ndarray, groups: np.ndarray) -> None:
    if len(np.unique(groups)) < 2:
        return
    for fold_idx, (tr, te) in enumerate(GroupKFold(n_splits=3).split(np.zeros(len(y)), y, groups=groups)):
        train_groups = set(groups[tr])
        test_groups = set(groups[te])
        if train_groups & test_groups:
            raise AssertionError(f"Leakage detected in fold {fold_idx}: shared groups across split")


def make_group_splits(df: pd.DataFrame, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    X = np.arange(len(df))
    y = df["label"].to_numpy()
    groups = df["subject_id"].to_numpy()
    splits = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups=groups):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups & test_groups:
            raise AssertionError("Leakage detected between train and test split")
        splits.append((train_idx, test_idx))
    return splits
