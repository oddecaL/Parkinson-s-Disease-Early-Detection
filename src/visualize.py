from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config import FIGURES_DIR


def save_metric_plot(results: list[dict], filename: str) -> None:
    df = pd.DataFrame(results)
    plt.figure(figsize=(6, 4))
    sns.barplot(data=df, x="dataset", y="accuracy", hue="model")
    plt.title("Subject-level accuracy by dataset and model")
    plt.ylabel("Accuracy")
    plt.xlabel("Dataset")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()


def save_confusion_matrix(cm: np.ndarray, labels: list[str], filename: str) -> None:
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()
