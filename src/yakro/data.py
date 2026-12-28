"""Chargement, contrôle qualité, partition et normalisation des données."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, SPLIT_SEED, TARGET


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Lit le fichier Excel et extrait les coordonnées x, y de la colonne geometry (WKT POINT)."""
    df = pd.read_excel(path)
    xy = df["geometry"].str.extract(r"POINT\s*\(([-\d.eE]+)\s+([-\d.eE]+)\)").astype(float)
    df["x"], df["y"] = xy[0], xy[1]
    return df


def class_names(df: pd.DataFrame) -> list[str]:
    """Noms des classes ordonnés par code Classes1 (le code k devient l'étiquette k-1)."""
    return df.drop_duplicates(TARGET).sort_values(TARGET)["class_name"].tolist()


def encode_target(df: pd.DataFrame) -> np.ndarray:
    return (df[TARGET].to_numpy() - 1).astype(np.int64)


def quality_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Valeurs manquantes, infinies et aberrantes (règle IQR 1,5 et |z| > 3) par variable."""
    rows = []
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        q1, q3 = np.nanpercentile(v, [25, 75])
        iqr = q3 - q1
        z = (v - np.nanmean(v)) / np.nanstd(v)
        rows.append({
            "variable": c,
            "manquantes": int(np.isnan(v).sum()),
            "infinies": int(np.isinf(v).sum()),
            "aberrantes_IQR": int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()),
            "aberrantes_z>3": int((np.abs(z) > 3).sum()),
            "min": v.min(), "max": v.max(),
        })
    return pd.DataFrame(rows).set_index("variable")


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_split(y: np.ndarray, seed: int = SPLIT_SEED, val_size=0.15, test_size=0.15) -> Split:
    """Partition stratifiée 70/15/15 sur les indices des observations."""
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=val_size + test_size, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=test_size / (val_size + test_size),
                              stratify=y[tmp], random_state=seed)
    return Split(np.sort(tr), np.sort(va), np.sort(te))


@dataclass
class Dataset:
    """Matrices normalisées prêtes pour l'entraînement (scaler ajusté sur train uniquement)."""
    features: list[str]
    scaler: StandardScaler
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def prepare(df: pd.DataFrame, split: Split, features: list[str]) -> Dataset:
    X = df[features].to_numpy(dtype=np.float32)
    y = encode_target(df)
    scaler = StandardScaler().fit(X[split.train])
    t = lambda i: scaler.transform(X[i]).astype(np.float32)
    return Dataset(features, scaler, t(split.train), y[split.train], t(split.val), y[split.val],
                   t(split.test), y[split.test])
