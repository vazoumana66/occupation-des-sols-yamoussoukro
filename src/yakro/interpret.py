"""Interprétabilité (permutation, SHAP) et analyse des erreurs du réseau."""
import numpy as np
import pandas as pd
import shap

from .ann import predict, predict_proba
from .metrics import f1_macro


def permutation_importance(model, X, y, features, n_repeats=30, seed=0) -> pd.DataFrame:
    """Baisse de Macro-F1 et d'exactitude quand une variable est permutée aléatoirement."""
    rng = np.random.default_rng(seed)
    p0 = predict(model, X)
    base_f1, base_acc = f1_macro(y, p0), (p0 == y).mean()
    rows = []
    for j, f in enumerate(features):
        d_f1, d_acc = [], []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            p = predict(model, Xp)
            d_f1.append(base_f1 - f1_macro(y, p))
            d_acc.append(base_acc - (p == y).mean())
        rows.append({"variable": f, "baisse_f1_macro": np.mean(d_f1), "baisse_f1_macro_std": np.std(d_f1),
                     "baisse_accuracy": np.mean(d_acc), "baisse_accuracy_std": np.std(d_acc)})
    return pd.DataFrame(rows).set_index("variable").sort_values("baisse_f1_macro", ascending=False)


def shap_values(model, X_background, X_explain, n_background=40, nsamples=400, seed=0) -> np.ndarray:
    """Valeurs SHAP (KernelExplainer) sur les probabilités : tableau (observations, variables, classes)."""
    bg = shap.kmeans(X_background, n_background)
    explainer = shap.KernelExplainer(lambda Z: predict_proba(model, Z.astype(np.float32)), bg)
    np.random.seed(seed)
    sv = explainer.shap_values(X_explain, nsamples=nsamples, silent=True)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] != X_explain.shape[0]:  # ancien format : liste par classe
        sv = np.transpose(sv, (1, 2, 0))
    return sv


def shap_global(sv, features) -> pd.Series:
    """Importance globale : moyenne des |SHAP| sur observations et classes."""
    return pd.Series(np.abs(sv).mean(axis=(0, 2)), index=features).sort_values(ascending=False)


def shap_per_class(sv, y, features, names) -> pd.DataFrame:
    """Pour chaque classe k : moyenne |SHAP| de la sortie k sur les observations réellement de classe k."""
    out = {}
    for k, n in enumerate(names):
        m = y == k
        out[n] = np.abs(sv[m, :, k]).mean(axis=0) if m.any() else np.full(len(features), np.nan)
    return pd.DataFrame(out, index=features)


def confusion_pairs(y, pred, names, top=10) -> pd.DataFrame:
    rows = []
    for t in range(len(names)):
        n_t = (y == t).sum()
        for p in range(len(names)):
            if t != p:
                c = int(((y == t) & (pred == p)).sum())
                if c:
                    rows.append({"classe_reelle": names[t], "classe_predite": names[p], "nombre": c,
                                 "part_de_la_classe": c / n_t})
    return pd.DataFrame(rows).sort_values("nombre", ascending=False).head(top).reset_index(drop=True)


def misclassified(df_rows: pd.DataFrame, y, proba, names) -> pd.DataFrame:
    """Observations mal classées avec la confiance de la prédiction et la probabilité de la vraie classe."""
    pred = proba.argmax(1)
    wrong = pred != y
    out = df_rows.loc[wrong, ["id"]].copy()
    out["classe_reelle"] = [names[i] for i in y[wrong]]
    out["classe_predite"] = [names[i] for i in pred[wrong]]
    out["confiance"] = proba[wrong].max(1)
    out["proba_vraie_classe"] = proba[wrong, y[wrong]]
    return out.sort_values("confiance", ascending=False)
