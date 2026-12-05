from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

from config import DATA_ROOT


def parse_subject_id(path: str | Path) -> str | None:
    name = Path(path).name.replace(":Zone.Identifier", "")
    match = re.search(r"(?i)(id\d+)", name)
    if match:
        return match.group(1).upper()
    match = re.search(r"(?i)(\d{2,3})", name)
    return match.group(1) if match else None


def parse_label(path: str | Path) -> str | None:
    name = Path(path).name.lower().replace(":zone.identifier", "")
    if "pd" in name:
        return "PD"
    if "hc" in name or "healthy" in name or "control" in name:
        return "HC"
    return None


def discover_wavs(root: Path | None = None) -> pd.DataFrame:
    root = root or DATA_ROOT
    rows = []
    for dataset_dir in [root / "ReadText", root / "SpontaneousDialogue"]:
        for label_dir in ["HC", "PD"]:
            folder = dataset_dir / label_dir
            if not folder.exists():
                continue
            for file_path in sorted(folder.glob("*.wav")):
                if file_path.name.endswith(":Zone.Identifier"):
                    continue
                subject_id = parse_subject_id(file_path)
                rows.append({
                    "source": dataset_dir.name,
                    "dataset": dataset_dir.name.lower(),
                    "label": parse_label(file_path),
                    "subject_id": subject_id,
                    "path": str(file_path),
                })
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["subject_id", "label", "path"]).reset_index(drop=True)
    return df


def build_experiment_table() -> pd.DataFrame:
    df = discover_wavs()
    df["dataset_key"] = df["dataset"].map({"readtext": "RD", "spontaneousdialogue": "SD"})
    df["group"] = df["dataset_key"] + "-" + df["label"]
    # Build the combined RSD view by duplicating the rows with a combined key.
    combined = df.copy()
    combined["dataset_key"] = "RSD"
    combined["group"] = "RSD-" + combined["label"]
    return pd.concat([df, combined], ignore_index=True)
