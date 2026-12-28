"""Métriques de classification multiclasse."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, precision_score, recall_score)


def f1_macro(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def compute_metrics(y_true, y_pred) -> dict:
    """Les moyennes macro portent sur les classes présentes dans y_true ou y_pred."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def per_class_table(y_true, y_pred, names: list[str]) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(names)), zero_division=0)
    return pd.DataFrame({"precision": p, "rappel": r, "f1": f, "effectif": s}, index=names)


def roughness(values) -> float:
    """Instabilité d'une courbe : variation moyenne |Δ| d'une époque à l'autre, relative à son niveau."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return 0.0
    return float(np.abs(np.diff(v)).mean() / (np.abs(v).mean() + 1e-12))
