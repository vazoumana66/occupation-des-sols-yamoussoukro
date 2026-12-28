"""Constantes du projet : chemins, variables, graines aléatoires."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "Data_Yakro_New.xlsx"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"

# Graine de la partition train/val/test (identique pour toutes les expériences)
SPLIT_SEED = 42
# Graines d'initialisation des réseaux : chaque configuration est entraînée 5 fois
SEEDS = [0, 1, 2, 3, 4]

TARGET = "Classes1"
BANDS = [f"B{i}" for i in range(1, 11)]
INDICES_ALL = ["NDVI", "EVI", "NDRE", "SAVI", "NDMI", "NDWI", "NDWI2", "MSI", "NDBI", "BSI", "BI"]
# Doublons mathématiques exacts vérifiés dans l'analyse exploratoire
REDUNDANT = {"NDWI2": "identique à NDMI", "NDBI": "égal à -NDMI"}
INDICES = [v for v in INDICES_ALL if v not in REDUNDANT]
COORDS = ["x", "y"]

FEATURE_SETS = {
    "F1 : bandes B1-B10": BANDS,
    "F2 : indices": INDICES,
    "F3 : bandes + indices": BANDS + INDICES,
    "F4 : bandes + indices + coordonnées": BANDS + INDICES + COORDS,
}
DEFAULT_FEATURES = BANDS + INDICES

for _d in (RESULTS_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(exist_ok=True)
