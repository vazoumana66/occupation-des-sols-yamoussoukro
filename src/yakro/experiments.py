"""Plan d'expériences A à F : un seul facteur varie par rapport à la configuration de référence."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .ann import TrainConfig, predict, train_model
from .config import DEFAULT_FEATURES, FEATURE_SETS, RESULTS_DIR, SEEDS, SPLIT_SEED
from .data import encode_target, prepare
from .metrics import compute_metrics, roughness

# Configuration de référence (E2) : ANN-2, ReLU, Adam 1e-3, entropie croisée, lots de 32, early stopping
REFERENCE = TrainConfig()

EXPERIMENTS = {
    "A": ("Architectures", {
        "ANN-1 (32)": dict(hidden=(32,)),
        "ANN-2 (64-32)": dict(hidden=(64, 32)),
        "ANN-3 (128-64-32)": dict(hidden=(128, 64, 32)),
        "ANN-4 (128-128-64-32)": dict(hidden=(128, 128, 64, 32)),
        "ANN-5 (64-32 + BN + Dropout 0,2)": dict(hidden=(64, 32), batchnorm=True, dropout=0.2),
        "1 couche de 16": dict(hidden=(16,)),
        "1 couche de 64": dict(hidden=(64,)),
        "1 couche de 128": dict(hidden=(128,)),
    }),
    "A_batch": ("Taille des lots", {
        "batch 16": dict(batch_size=16),
        "batch 32": dict(batch_size=32),
        "batch 64": dict(batch_size=64),
        "batch 128": dict(batch_size=128),
    }),
    "B": ("Optimiseurs", {
        "SGD lr=0,01": dict(optimizer="sgd", lr=1e-2),
        "SGD lr=0,1": dict(optimizer="sgd", lr=1e-1),
        "SGD+Momentum 0,5 lr=0,01": dict(optimizer="sgd", lr=1e-2, momentum=0.5),
        "SGD+Momentum 0,9 lr=0,01": dict(optimizer="sgd", lr=1e-2, momentum=0.9),
        "Adam lr=1e-4": dict(optimizer="adam", lr=1e-4),
        "Adam lr=1e-3": dict(optimizer="adam", lr=1e-3),
        "Adam lr=1e-2": dict(optimizer="adam", lr=1e-2),
        "RMSprop lr=1e-4": dict(optimizer="rmsprop", lr=1e-4),
        "RMSprop lr=1e-3": dict(optimizer="rmsprop", lr=1e-3),
        "AdamW lr=1e-3 wd=1e-4": dict(optimizer="adamw", lr=1e-3, weight_decay=1e-4),
        "AdamW lr=1e-3 wd=1e-2": dict(optimizer="adamw", lr=1e-3, weight_decay=1e-2),
    }),
    "C": ("Fonctions d'activation", {
        "ReLU": dict(activation="relu"),
        "Leaky ReLU": dict(activation="leaky_relu"),
        "Tanh": dict(activation="tanh"),
        "GELU": dict(activation="gelu"),
    }),
    "C_loss": ("Fonctions de perte", {
        "Entropie croisée": dict(loss="ce"),
        "Entropie croisée + lissage 0,1": dict(loss="label_smoothing"),
        "Perte focale (gamma=2)": dict(loss="focal"),
    }),
    "D": ("Régularisation", {
        "Aucune (300 époques)": dict(early_stopping=False),
        "Dropout 0,1": dict(early_stopping=False, dropout=0.1),
        "Dropout 0,2": dict(early_stopping=False, dropout=0.2),
        "Dropout 0,4": dict(early_stopping=False, dropout=0.4),
        "L2 1e-4": dict(early_stopping=False, l2=1e-4),
        "L2 1e-3": dict(early_stopping=False, l2=1e-3),
        "Batch Normalization": dict(early_stopping=False, batchnorm=True),
        "Early Stopping": dict(early_stopping=True),
        "Early Stopping + réduction du lr": dict(early_stopping=True, reduce_lr=True),
        "Combinée (ES + lr + Dropout 0,2 + L2 1e-4)": dict(early_stopping=True, reduce_lr=True, dropout=0.2, l2=1e-4),
    }),
    "E": ("Déséquilibre des classes", {
        "Sans correction": dict(),
        "Poids de classe": dict(class_weight=True),
        "Suréchantillonnage aléatoire": dict(resampling="ros"),
        "SMOTE": dict(resampling="smote"),
    }),
    "F": ("Variables d'entrée", {name: dict(features=feats) for name, feats in FEATURE_SETS.items()}),
}


def run_config(df, split, class_names, cfg: TrainConfig, features=DEFAULT_FEATURES, seeds=SEEDS):
    """Entraîne une configuration avec plusieurs graines ; renvoie les lignes de résultats et l'historique de la 1re graine."""
    data = prepare(df, split, list(features))
    k = len(class_names)
    rows, first_history = [], None
    for seed in seeds:
        res = train_model(cfg, data.X_train, data.y_train, data.X_val, data.y_val, k, seed)
        row = {"seed": seed, "n_params": res.n_params, "train_time_s": res.train_time,
               "best_epoch": res.best_epoch, "epochs_run": res.epochs_run,
               "val_loss_roughness": roughness(res.history["val_loss"])}
        for part, X, y in (("train", data.X_train, data.y_train), ("val", data.X_val, data.y_val),
                           ("test", data.X_test, data.y_test)):
            pred = predict(res.model, X)
            row.update({f"{part}_{m}": v for m, v in compute_metrics(y, pred).items()})
            if part != "train":
                for c in range(k):
                    mask = y == c
                    row[f"{part}_recall_{class_names[c]}"] = float((pred[mask] == c).mean()) if mask.any() else np.nan
        row["gap_f1"] = row["train_f1_macro"] - row["val_f1_macro"]
        row["gap_acc"] = row["train_accuracy"] - row["val_accuracy"]
        row["gap_loss"] = res.history["val_loss"][res.best_epoch - 1 if cfg.early_stopping else -1] - \
            res.history["train_loss"][res.best_epoch - 1 if cfg.early_stopping else -1]
        rows.append(row)
        if first_history is None:
            first_history = res.history
    return rows, first_history


def run_experiment(key, df, split, class_names, base: TrainConfig = REFERENCE, seeds=SEEDS, verbose=True):
    """Exécute toutes les configurations d'une expérience et enregistre runs, synthèse et historiques."""
    title, configs = EXPERIMENTS[key]
    all_rows, histories = [], {}
    for name, overrides in configs.items():
        overrides = dict(overrides)
        features = overrides.pop("features", DEFAULT_FEATURES)
        cfg = base.with_(**overrides)
        rows, hist = run_config(df, split, class_names, cfg, features, seeds)
        for r in rows:
            r.update({"experience": key, "config": name, "n_features": len(features), **cfg.as_dict()})
        all_rows += rows
        histories[name] = hist
        if verbose:
            f1 = [r["val_f1_macro"] for r in rows]
            print(f"[{key}] {name:45s} val Macro-F1 = {np.mean(f1):.3f} ± {np.std(f1):.3f}")
    runs = pd.DataFrame(all_rows)
    summary = summarize(runs)
    runs.to_csv(RESULTS_DIR / f"exp{key}_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"exp{key}_summary.csv")
    with open(RESULTS_DIR / f"exp{key}_histories.json", "w", encoding="utf-8") as fh:
        json.dump(histories, fh)
    return runs, summary, histories


SUMMARY_COLS = ["val_f1_macro", "val_accuracy", "val_kappa", "val_mcc", "train_f1_macro", "gap_f1",
                "test_f1_macro", "test_accuracy", "best_epoch", "epochs_run", "train_time_s",
                "val_loss_roughness"]


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et écart-type sur les graines, dans l'ordre de déclaration des configurations."""
    order = list(dict.fromkeys(runs["config"]))
    g = runs.groupby("config", sort=False)
    out = g[SUMMARY_COLS].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out = out.fillna(0.0)  # écart-type indéfini avec une seule graine
    out.insert(0, "n_params", g["n_params"].first())
    return out.loc[order]


def cv_config(df, dev_idx, cfg: TrainConfig, features, n_classes, n_splits=5, seed=SPLIT_SEED):
    """Validation croisée stratifiée sur l'ensemble de développement (train + val), le test restant intact.

    Dans chaque pli, 15 % du pli d'entraînement servent à l'arrêt précoce ; la normalisation est réajustée.
    Renvoie les métriques par pli et les prédictions regroupées (chaque observation prédite une fois).
    """
    X = df[list(features)].to_numpy(dtype=np.float32)[dev_idx]
    y = encode_target(df)[dev_idx]
    rows, pred = [], np.empty_like(y)
    for fold, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)):
        fit, es = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=fold)
        scaler = StandardScaler().fit(X[fit])
        s = lambda i: scaler.transform(X[i]).astype(np.float32)
        res = train_model(cfg, s(fit), y[fit], s(es), y[es], n_classes, seed=fold)
        pred[te] = predict(res.model, s(te))
        rows.append({"pli": fold, "best_epoch": res.best_epoch, **compute_metrics(y[te], pred[te])})
    return pd.DataFrame(rows), y, pred


def run_experiment_cv(key, df, dev_idx, class_names, base: TrainConfig = REFERENCE, verbose=True):
    """Réévalue toutes les configurations d'une expérience par validation croisée sur train + val."""
    rows = []
    for name, overrides in EXPERIMENTS[key][1].items():
        overrides = dict(overrides)
        features = overrides.pop("features", DEFAULT_FEATURES)
        folds, y, pred = cv_config(df, dev_idx, base.with_(**overrides), features, len(class_names))
        pooled = compute_metrics(y, pred)
        rows.append({"experience": key, "config": name, "cv_f1_macro_regroupe": pooled["f1_macro"],
                     "cv_accuracy_regroupe": pooled["accuracy"], "cv_kappa_regroupe": pooled["kappa"],
                     "cv_f1_macro_plis_moy": folds["f1_macro"].mean(), "cv_f1_macro_plis_std": folds["f1_macro"].std(),
                     "best_epoch_moy": folds["best_epoch"].mean(),
                     **{f"cv_rappel_{n}": float((pred[y == k] == k).mean()) for k, n in enumerate(class_names)}})
        if verbose:
            print(f"[CV {key}] {name:45s} Macro-F1 regroupé = {pooled['f1_macro']:.3f} "
                  f"(plis {folds['f1_macro'].mean():.3f} ± {folds['f1_macro'].std():.3f})")
    out = pd.DataFrame(rows).set_index("config")
    out.to_csv(RESULTS_DIR / f"exp{key}_cv.csv")
    return out


def best_config(key, summary: pd.DataFrame, column="val_f1_macro_mean"):
    """Configuration de meilleure Macro-F1 (validation simple, ou validation croisée avec column='cv_f1_macro_regroupe')."""
    name = summary[column].idxmax()
    return name, dict(EXPERIMENTS[key][1][name])
