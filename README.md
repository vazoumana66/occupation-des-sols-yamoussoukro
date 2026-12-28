# Occupation des sols à Yamoussoukro

Classification de huit classes d'occupation des sols à partir de données satellitaires : réseaux de neurones artificiels comparés à Random Forest, SVM et XGBoost.

**[Lire le rapport](rapport/Rapport_Occupation_des_sols.pdf)**

## Résultats

![Macro-F1 des modèles en partition aléatoire et par blocs spatiaux](docs/figures/comparaison_modeles.png)

| Modèle | Test | Validation croisée répétée | Blocs spatiaux |
|---|---|---|---|
| **Random Forest** | 0,369 | **0,408** | **0,303** |
| XGBoost | **0,376** | 0,394 | 0,287 |
| ANN final | 0,323 | 0,355 | 0,266 |
| SVM (RBF) | 0,278 | 0,354 | 0,222 |
| ANN de référence | 0,345 | 0,351 | 0,206 |

Mesure : Macro-F1, adaptée à des classes très déséquilibrées.

- Les modèles à base d'arbres devancent les réseaux de neurones.
- Les scores baissent de 0,09 à 0,14 sur des zones non vues.
- Les réglages du réseau pèsent moins que la variation entre graines.

## Données

1 000 points géoréférencés, 10 bandes spectrales et 11 indices. La classe majoritaire représente 60 % des points, la plus rare 0,8 %.

## Méthode

1. **Préparation** : contrôle qualité, retrait des indices redondants, standardisation.
2. **Réseaux de neurones** : 41 configurations, cinq graines chacune.
3. **Modèles classiques** : Random Forest, SVM et XGBoost réglés par validation croisée.
4. **Évaluation** : test, validation croisée répétée et validation par blocs spatiaux.
5. **Interprétation** : analyse des erreurs, importance par permutation, SHAP.

## Utilisation

Python 3.12. Placer d'abord le fichier de données dans [`data/`](data/).

```bash
pip install -r requirements.txt
jupyter notebook notebook/Projet_ANN_Yakro.ipynb
```

Prédire avec le modèle sauvegardé :

```python
import sys
sys.path.insert(0, "src")

from yakro.data import load_data
from yakro.pipeline import LandCoverClassifier

modele = LandCoverClassifier.load("models/ann_final")
print(modele.predict(load_data()).head())
```

## Structure

```
src/yakro/    préparation, modèles, expériences, validation, interprétation
notebook/     protocole complet, avec ses sorties
models/       réseau final et son prétraitement
results/      tableaux de résultats
rapport/      rapport du projet
```

## Auteurs

ZINTA Arthur Ange Emmanuel, IRIE Bi Sehoue, KANTE Vazoumana

Master 2 Data Science & IA, Université Félix Houphouët-Boigny, 2026-2027.
