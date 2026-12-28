"""E9 : validation croisée répétée stratifiée et validation par blocs spatiaux."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .ann import TrainConfig, predict, train_model
from .config import SPLIT_SEED
from .metrics import compute_metrics


def spatial_groups(df: pd.DataFrame, n_clusters=15, seed=SPLIT_SEED) -> np.ndarray:
    """Blocs spatiaux obtenus par k-means sur les coordonnées (x, y)."""
    return KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(df[["x", "y"]].to_numpy())


def repeated_splits(y, n_splits=5, n_repeats=3, seed=SPLIT_SEED):
    return list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(y, y))


def spatial_splits(y, groups, n_splits=5, seed=SPLIT_SEED):
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y, groups))


def ann_fitter(cfg: TrainConfig, n_classes: int):
    """Le réseau réserve 15 % de son pli d'entraînement pour l'arrêt précoce."""
    def fit(X, y, seed):
        try:
            tr, va = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=seed)
        except ValueError:  # une classe a moins de 2 exemples dans le pli (cas spatial)
            tr, va = train_test_split(np.arange(len(y)), test_size=0.15, random_state=seed)
        model = train_model(cfg, X[tr], y[tr], X[va], y[va], n_classes, seed).model
        return lambda Z: predict(model, Z)
    return fit


def classic_fitter(make):
    def fit(X, y, seed):
        return make(X, y).predict
    return fit


def cross_validate(X_raw, y, splits, fitters: dict, scheme: str, verbose=True):
    """Évalue chaque modèle sur les mêmes plis ; la normalisation est ajustée sur le pli d'entraînement."""
    rows, preds = [], []
    for fold, (tr, te) in enumerate(splits):
        scaler = StandardScaler().fit(X_raw[tr])
        Xtr, Xte = scaler.transform(X_raw[tr]).astype(np.float32), scaler.transform(X_raw[te]).astype(np.float32)
        for name, fit in fitters.items():
            p = fit(Xtr, y[tr], fold)(Xte)
            rows.append({"schema": scheme, "pli": fold, "modele": name, "n_test": len(te),
                         "classes_absentes_train": int(len(np.unique(y)) - len(np.unique(y[tr]))),
                         **compute_metrics(y[te], p)})
            preds.append(pd.DataFrame({"schema": scheme, "pli": fold, "modele": name, "idx": te, "y": y[te], "pred": p}))
        if verbose:
            last = pd.DataFrame(rows[-len(fitters):])
            print(f"[{scheme}] pli {fold}: " + "  ".join(f"{r.modele}={r.f1_macro:.3f}" for r in last.itertuples()))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def paired_tests(res: pd.DataFrame, reference: str, metric="f1_macro") -> pd.DataFrame:
    """Test de Wilcoxon apparié (plis non indépendants : à interpréter avec prudence)."""
    out = []
    for scheme, g in res.groupby("schema"):
        piv = g.pivot(index="pli", columns="modele", values=metric)
        for other in piv.columns.drop(reference):
            d = piv[reference] - piv[other]
            p = wilcoxon(piv[reference], piv[other]).pvalue if (d != 0).any() else 1.0
            out.append({"schema": scheme, "comparaison": f"{reference} vs {other}",
                        "diff_moyenne": d.mean(), "p_value": p, "plis_gagnes": int((d > 0).sum()), "n_plis": len(d)})
    return pd.DataFrame(out)
