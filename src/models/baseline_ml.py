from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


def build_models() -> dict[str, BaseEstimator]:
    return {
        "DT": DecisionTreeClassifier(random_state=7, class_weight="balanced"),
        "RF": RandomForestClassifier(n_estimators=50, random_state=7, class_weight="balanced"),
        "LR": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM": SVC(kernel="rbf", class_weight="balanced", probability=True),
        "NB": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=3),
    }
