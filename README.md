# Occupation des sols dans la région de Yamoussoukro

Reconnaissance de huit types d'occupation du sol à partir de données satellitaires. Des réseaux de neurones sont comparés à Random Forest, SVM et XGBoost sur 1 000 points.

📄 [Rapport](rapport/rapport.pdf) · 📓 [Notebook](notebook/Projet_ANN_Yakro.ipynb)

## Résultats

| Modèle | Test | Validation croisée | Zones non vues |
|---|---|---|---|
| **Random Forest** | 0,369 | **0,408** | **0,303** |
| XGBoost | **0,376** | 0,394 | 0,287 |
| Réseau retenu | 0,323 | 0,355 | 0,266 |
| SVM | 0,278 | 0,354 | 0,222 |
| Réseau de référence | 0,345 | 0,351 | 0,206 |

Macro-F1, de 0 à 1. La Random Forest arrive en tête et perd un quart de son score sur les zones absentes de l'entraînement.

<img src="docs/figures/comparaison_modeles.png" width="75%" alt="Macro-F1 des modèles en partition aléatoire et sur des zones non vues">

## Démarche

1. Contrôle et préparation des données
2. Comparaison de 41 réglages de réseau de neurones
3. Réglage de Random Forest, SVM et XGBoost
4. Validation croisée et validation par zones géographiques
5. Analyse des erreurs

## Utilisation

Python 3.12. Le fichier de données se place dans [`data/`](data/).

```bash
pip install -r requirements.txt
jupyter notebook notebook/Projet_ANN_Yakro.ipynb
```

## Outils

Python · Keras · scikit-learn · XGBoost · pandas

## Auteurs

ZINTA Arthur Ange Emmanuel · IRIE Bi Sehoue · KANTE Vazoumana  
Master 2 Data Science & IA, Université Félix Houphouët-Boigny

Données : fichier fourni dans le cadre du cours, non redistribué
