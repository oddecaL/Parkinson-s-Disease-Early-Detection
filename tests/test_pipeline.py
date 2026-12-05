from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_loading import discover_wavs
from splits import make_group_splits
import pandas as pd


def test_subject_ids_parsed_and_no_leakage():
    df = discover_wavs()
    assert not df.empty, "Expected to discover wav files"
    assert df["subject_id"].notna().all(), "Each record should have a subject id"

    splits = make_group_splits(df.head(20).copy(), n_splits=3)
    for train_idx, test_idx in splits:
        train_groups = set(df.iloc[train_idx]["subject_id"])
        test_groups = set(df.iloc[test_idx]["subject_id"])
        assert train_groups.isdisjoint(test_groups)
