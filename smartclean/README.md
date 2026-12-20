# SMARTCLEAN

Application Flask de reconnaissance photographique des déchets.

## Installation

```powershell
cd "C:\Users\NICOLAS NYEMEG\Desktop\python3\smartclean"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.app
```

> Sous Windows, si TensorFlow signale des DLL MSVC manquantes
> (`msvcp140_1.dll`), copiez `msvcp140.dll`, `msvcp140_1.dll`,
> `vcruntime140.dll` et `vcruntime140_1.dll` depuis `C:\Windows\System32`
> vers un dossier présent dans le `PATH` (ex. `%APPDATA%\local\bin`).

Ouvrir ensuite http://127.0.0.1:5000.

## Statut

- Interface responsive terminée
- Sélection ou prise de photo
- Aperçu de l'image
- Validation du format et de la taille
- Analyse avec seuil de confiance
- Préparation du jeu de données
- Entraînement MobileNetV2
- Évaluation et matrice de confusion
- Modèle réel inclus : `models/smartclean.keras` + `models/class_names.txt`
- Export navigateur prêt : `site/model/` (TensorFlow.js)

## Ajouter un modèle entraîné

Placez le modèle sous `models/smartclean.keras`.
Placez les noms de classes sous `models/class_names.txt`, un nom par ligne.

Exemple :

```text
plastique
papier_carton
verre
metal
organique
autres
```

## Préparer les données

Placez les images dans `data/`, avec un dossier par catégorie :

```text
data/
  plastique/
  papier_carton/
  verre/
  metal/
  organique/
  autres/
```

Puis exécutez (avec le Python du venv) :

```powershell
.\.venv\Scripts\python.exe src/prepare_data.py
.\.venv\Scripts\python.exe src/train_model.py
.\.venv\Scripts\python.exe src/evaluate_model.py
.\.venv\Scripts\python.exe src/build_inference_model.py
.\.venv\Scripts\python.exe src/export_tfjs.py
.\.venv\Scripts\python.exe -m app.app
```

> `start_training.bat` enchaîne automatiquement ces étapes.
> L'entraînement MobileNetV2 est long sur CPU ; le meilleur modèle est
> sauvegardé au fil des epochs dans `models/smartclean.keras`.

## Dataset

Les images proviennent du dataset **TrashNet** (Stanford), disponible sur
GitHub : <https://github.com/garythung/trashnet> (~42 Mo, ~2 500 images).

Correspondance des classes : cardboard→`papier_carton`, glass→`verre`,
metal→`metal`, paper→`papier_carton`, plastic→`plastique`, trash→`autres`.
La classe `organique` n'existe pas dans TrashNet : sa source doit être
précisée.

Après préparation : 3 550 images (train 2 485 / val 532 / test 533), avec un
fort déséquilibre — `autres` ne compte que 141 images. Voir
`reports/dataset_manifest.csv` et `reports/RAPPORT.md` pour le détail.

## Tests

```powershell
python -m pytest -q
```

Les conseils de tri sont génériques et doivent être adaptés aux infrastructures locales.

## Questions de réflexion

1. Pourquoi le transfer learning plutôt qu'un CNN entraîné de zéro ?
2. Comment le déséquilibre des classes affecte-t-il les métriques ?
3. Un unique split suffit-il pour valider les performances ?
4. Quels compromis entre inférence navigateur (TF.js) et serveur (Flask) ?

Voir `reports/RAPPORT.md` pour l'analyse complète.
