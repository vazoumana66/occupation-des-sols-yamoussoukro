"""Modèles classiques (Random Forest, SVM, XGBoost) réglés par validation croisée sur l'ensemble d'entraînement."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .metrics import f1_macro

# Les données sont déjà standardisées en amont (scaler ajusté sur train), ce qui convient au SVM.
MODELS = {
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
        {"max_depth": [None, 15], "max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 3],
         "class_weight": [None, "balanced_subsample"]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", random_state=0),
        {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1], "class_weight": [None, "balanced"]},
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8, random_state=0,
                      n_jobs=-1, verbosity=0),
        {"max_depth": [3, 6], "learning_rate": [0.05, 0.1], "min_child_weight": [1, 3],
         "balanced": [False, True]},
    ),
}


def _fit(model, params, X, y):
    """Ajuste un clone ; le paramètre fictif 'balanced' de XGBoost devient des poids d'échantillons."""
    params = dict(params)
    balanced = params.pop("balanced", False)
    m = clone(model).set_params(**params)
    if balanced:
        m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        m.fit(X, y)
    return m


def tune(name, X, y, n_splits=5, seed=0):
    """Recherche sur grille, critère Macro-F1 moyen en validation croisée stratifiée."""
    model, grid = MODELS[name]
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    rows = []
    for params in ParameterGrid(grid):
        scores = [f1_macro(y[va], _fit(model, params, X[tr], y[tr]).predict(X[va])) for tr, va in cv.split(X, y)]
        rows.append({"params": params, "cv_f1_macro_mean": np.mean(scores), "cv_f1_macro_std": np.std(scores)})
    table = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False)
    return table.iloc[0]["params"], table


def fit_best(name, params, X, y):
    t0 = time.perf_counter()
    m = _fit(MODELS[name][0], params, X, y)
    return m, time.perf_counter() - t0


def make_fitter(name, params):
    """Fonction (X, y) -> modèle entraîné, utilisée par la validation répétée."""
    return lambda X, y: _fit(MODELS[name][0], params, X, y)
