# SMARTCLEAN

Application intelligente de reconnaissance photographique des déchets pour faciliter le tri et le recyclage.

## Démarrage rapide

```powershell
python smartclean_setup.py
cd smartclean
python -m pip install -r requirements.txt
```

## Structure cible

- `data/raw/` : images brutes
- `data/external/` : sources externes et archives
- `data/processed/` : données nettoyées et découpées
- `notebooks/` : exploration et expériences
- `src/` : traitement des données, entraînement et évaluation
- `app/` : interface utilisateur
- `models/` : modèles entraînés
- `reports/` : rapports et graphiques
- `tests/` : tests automatisés

## Classes initiales proposées

- plastique
- papier_carton
- verre
- métal
- déchets_organiques
- autres

## Prochaine étape

Collecter au moins 200 à 500 images représentatives par classe, vérifier les licences des sources et préparer les splits entraînement/validation/test.
