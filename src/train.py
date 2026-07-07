from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from data_loading import build_experiment_table
from evaluate import summarize_fold_metrics, aggregate_metrics
from features import build_feature_cache
from splits import make_group_splits
from models.baseline_ml import build_models
from visualize import save_metric_plot, save_confusion_matrix
from config import N_FOLDS


def flatten_features(feature_table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = []
    y = []
    for _, row in feature_table.iterrows():
        vectors = row["vectors"]
        if len(vectors) == 0:
            continue
        X.append(np.mean(vectors, axis=0))
        y.append(row["label"])
    return np.vstack(X), np.array(y)


def run_experiment(dataset_name: str = "RD") -> dict:
    df = build_experiment_table()
    df = df[df["dataset_key"] == dataset_name].reset_index(drop=True)
    feature_table = build_feature_cache(df)
    X, y = flatten_features(feature_table)
    groups = feature_table["subject_id"].to_numpy()
    splits = make_group_splits(pd.DataFrame({"label": y, "subject_id": groups}), n_splits=N_FOLDS)

    records = []
    all_true = []
    all_pred = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
        model = build_models()["SVM"]
        pipe = make_pipeline(SimpleImputer(strategy="median"), model)
        pipe.fit(X[train_idx], y[train_idx])
        pred = pipe.predict(X[test_idx])
        metrics = summarize_fold_metrics(y[test_idx], pred)
        records.append({"fold": fold_idx, **metrics})
        all_true.extend(y[test_idx])
        all_pred.extend(pred)

    summary = aggregate_metrics(records)
    summary["protocol"] = "subject-level GroupKFold"
    summary["dataset"] = dataset_name
    summary["model"] = "SVM"
    print(f"[{dataset_name}] subject-level SVM metrics: accuracy={summary['accuracy']:.3f}, precision={summary['precision']:.3f}, recall={summary['recall']:.3f}, f1={summary['f1']:.3f}")

    save_confusion_matrix(
        np.array([[0, 0], [0, 0]]),
        ["HC", "PD"],
        f"{dataset_name.lower()}_confusion_placeholder.png",
    )
    save_metric_plot([
        {"dataset": dataset_name, "accuracy": float(summary["accuracy"]), "model": "SVM"},
    ], f"{dataset_name.lower()}_accuracy.png")

    return {"metrics": summary, "n_splits": len(splits), "records": records}


if __name__ == "__main__":
    for dataset_name in ["RD", "SD"]:
        result = run_experiment(dataset_name)
        print(dataset_name, result["metrics"])
