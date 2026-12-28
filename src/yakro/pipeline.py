"""Modèle final sauvegardé avec son prétraitement (sélection des variables + standardisation)."""
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd

from .ann import TrainConfig, build_mlp, predict_proba
from .data import load_data


class LandCoverClassifier:
    def __init__(self, model: keras.Model, cfg: TrainConfig, scaler, features: list[str], class_names: list[str]):
        self.model, self.cfg, self.scaler, self.features, self.class_names = model, cfg, scaler, features, class_names

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        if ("x" in self.features) and "x" not in df and "geometry" in df:
            xy = df["geometry"].str.extract(r"POINT\s*\(([-\d.eE]+)\s+([-\d.eE]+)\)").astype(float)
            df = df.assign(x=xy[0], y=xy[1])
        return self.scaler.transform(df[self.features].to_numpy(dtype=np.float32)).astype(np.float32)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return predict_proba(self.model, self._X(df))

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Renvoie la classe prédite (nom et code Classes1) et sa probabilité."""
        p = self.predict_proba(df)
        k = p.argmax(1)
        return pd.DataFrame({"Classes1_pred": k + 1, "class_name_pred": [self.class_names[i] for i in k],
                             "probabilite": p.max(1)}, index=df.index)

    def save(self, directory: Path):
        """Poids (HDF5), scaler (joblib) et métadonnées (JSON) : l'architecture est reconstruite depuis la configuration."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_weights(directory / "model.weights.h5")
        joblib.dump(self.scaler, directory / "scaler.joblib")
        cfg = asdict(self.cfg)
        cfg["hidden"] = list(self.cfg.hidden)
        meta = {"framework": f"keras {keras.__version__}", "config": cfg, "features": self.features,
                "class_names": self.class_names, "n_in": len(self.features), "n_out": len(self.class_names)}
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "LandCoverClassifier":
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        c = meta["config"]
        c["hidden"] = tuple(c["hidden"])
        cfg = TrainConfig(**c)
        model = build_mlp(meta["n_in"], meta["n_out"], cfg.hidden, cfg.activation, cfg.batchnorm, cfg.dropout, cfg.l2)
        model.load_weights(directory / "model.weights.h5")
        return cls(model, cfg, joblib.load(directory / "scaler.joblib"), meta["features"], meta["class_names"])


if __name__ == "__main__":
    # Exemple : python -m yakro.pipeline  (prédit les classes du fichier de données)
    from .config import MODEL_DIR
    clf = LandCoverClassifier.load(MODEL_DIR / "ann_final")
    df = load_data()
    print(clf.predict(df).head())
