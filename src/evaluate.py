from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def summarize_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label="PD", average="binary", zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label="PD", average="binary", zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label="PD", average="binary", zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=["HC", "PD"]),
    }


def aggregate_metrics(records: list[dict]) -> pd.Series:
    frame = pd.DataFrame(records)
    numeric = frame.select_dtypes(include=["number"])
    return numeric.mean()
