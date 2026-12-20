# Rapport TP — SMARTCLEAN

Application de reconnaissance photographique des déchets : classification d'images en 6 catégories pour faciliter le tri et le recyclage.

## 1. Objectifs et contexte

**Contexte.** Le tri des déchets à la source est une étape clé du recyclage, mais les citizens ne connaissent pas toujours la filière adaptée à chaque objet. Une application capable d'identifier une photo de déchet et de suggérer la bonne poubelle rend le tri accessible.

**Objectifs du TP.**

- Construire un modèle de classification d'images de déchets en 6 classes.
- Préparer le dataset (nettoyage, dédoublonnage, normalisation, split).
- Comparer des choix de modélisation et mesurer les performances (précision, rappel, F1, matrice de confusion).
- Déployer l'inférence dans une application utilisable (site web + API locale).

## 2. Dataset

**Source.** Images issues du dataset **TrashNet** (Stanford), disponible sur GitHub : <https://github.com/garythung/trashnet> (~42 Mo, ~2 500 images, 6 catégories : cardboard, glass, metal, paper, plastic, trash).

**Correspondance des classes.**

| Classe TrashNet | Classe projet |
|---|---|
| cardboard | `papier_carton` |
| glass | `verre` |
| metal | `metal` |
| paper | `papier_carton` |
| plastic | `plastique` |
| trash | `autres` |

> ⚠️ La classe `organique` n'existe pas dans la taxonomie originale de TrashNet : elle provient vraisemblablement d'une source complémentaire à préciser.

**Préparation** (`src/prepare_data.py`).

- Suppression des doublons par hash SHA-256.
- Correction EXIF, conversion RGB, redimensionnement 224×224 avec padding blanc.
- Split aléatoire stratifié : train 70 % / validation 15 % / test 15 % (seed = 42).
- Plafond de 1 000 images par classe.
- Manifeste complet : `reports/dataset_manifest.csv`.

**Distribution après préparation (3 550 images).**

| Classe | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| organique | 700 | 150 | 150 | 1 000 |
| papier_carton | 700 | 150 | 150 | 1 000 |
| verre | 353 | 76 | 75 | 504 |
| plastique | 342 | 73 | 74 | 489 |
| metal | 291 | 62 | 63 | 416 |
| autres | 99 | 21 | 21 | 141 |

**Déséquilibre.** La classe `autres` est très sous-représentée (141 images, ~4 % du dataset) et `organique`/`papier_carton` ont été plafonnées à 1 000 images. Ce déséquilibre explique en partie les performances plus faibles sur les classes minoritaires.

## 3. Modélisation

**Approche : transfer learning** sur MobileNetV2 (backbone ImageNet, features gelées) + tête de classification.

- Architecture : `Input 224×224×3 → augmentation → preprocess_input MobileNetV2 → backbone → GlobalAveragePooling2D → Dropout(0.25) → Dense(6, softmax)`
- Augmentation : flip horizontal, rotation ±8 %, zoom ±12 %, contraste ±12 %.
- Optimiseur : Adam, learning rate 1e-3.
- Loss : categorical crossentropy ; métrique suivie : accuracy.
- Entraînement : batch 16, 20 epochs max, early stopping (patience 4 sur `val_accuracy`), checkpoint du meilleur modèle.
- Normalisation : `mobilenet_v2.preprocess_input` (mise à l'échelle [-1, 1]).

Le script est `src/train_model.py` ; le modèle final est `models/smartclean.keras` (+ `smartclean_inference.keras` sans couches d'augmentation pour le déploiement).

## 4. Évaluation

Script : `src/evaluate_model.py`. Il produit `reports/evaluation.json` avec :

- `classification_report` sklearn : précision, rappel et F1-score par classe + moyennes.
- `confusion_matrix` : erreurs entre classes.

**Résultats sur le jeu de test (533 images) — accuracy globale : 81,8 %.**

| Classe | Précision | Rappel | F1-score | Support |
|---|---:|---:|---:|---:|
| organique | 0,90 | 0,97 | 0,94 | 150 |
| papier_carton | 0,96 | 0,86 | 0,91 | 150 |
| metal | 0,67 | 0,83 | 0,74 | 63 |
| plastique | 0,66 | 0,66 | 0,66 | 74 |
| verre | 0,70 | 0,68 | 0,69 | 75 |
| autres | 0,75 | 0,43 | 0,55 | 21 |
| **accuracy** | | | **0,82** | 533 |
| macro avg | 0,77 | 0,74 | 0,75 | 533 |
| weighted avg | 0,82 | 0,82 | 0,82 | 533 |

Matrice de confusion complète : `reports/evaluation.json`. Les confusions principales sont `plastique → verre` (16 cas), `verre → metal` (14 cas) et `verre → plastique` (10 cas) : les matériaux lisses et réfléchissants sont visuellement proches. La classe `autres` suffer le plus (rappel 43 %) mais son support de test est faible (21 images), donc la métrique est bruitée.

## 5. Analyse des résultats

- **Bonnes performances** sur `organique` (F1 0,94) et `papier_carton` (F1 0,91) : textures et formes distinctives, classes bien représentées.
- **Performances moyennes** sur `metal`, `plastique`, `verre` (F1 0,66–0,74) : ces classes se ressemblent (objets durs, surfaces lisses, reflets) et le modèle les confond fréquemment.
- **Faiblesse majeure** : `autres` (rappel 0,43). C'est la classe fourre-tout, visuellement hétérogène, et la moins fournie (141 images). Le modèle préfère la classer en `plastique` (6 cas) ou `metal` (3 cas).
- **Impact du déséquilibre** : l'accuracy globale (81,8 %) est tirée vers le haut par les grosses classes (`organique`, `papier_carton` = 56 % du test). Le macro-average F1 (0,75) est plus représentatif de la qualité réelle par classe.
- **Limites méthodologiques** : un seul split aléatoire, un seul modèle, aucune recherche d'hyperparamètres — les résultats sont une première estimation, pas une validation poussée.

## 6. Comparaison avec d'autres approches

| Approche | Avantages | Inconvénients |
|---|---|---|
| CNN from scratch | Adapté au domaine, pas de biais ImageNet | Nécessite beaucoup de données, lent à converger sur CPU |
| **MobileNetV2 transfer learning (choisi)** | Léger (~2,3 M paramètres pour la tête), rapide en inférence navigateur, bon compromis précision/taille | Features ImageNet pas toujours optimales pour des photos de déchets |
| EfficientNetB0/B1 | Meilleure précision potentielle | Plus lourd, export TF.js plus complexe |
| ResNet50/VGG | Référence classique | Trop lourd pour le navigateur et Vercel |
| SVM + features HOG/main | Simple, rapide | Peu adapté à la variabilité visuelle des photos |

Le choix de MobileNetV2 est motivé par le déploiement côté client (TensorFlow.js) : le modèle converti ne fait que ~9 Mo et s'exécute dans le navigateur sans serveur GPU.

## 7. Limites et améliorations possibles

- **Déséquilibre des classes** :Collecter plus d'images pour `autres`, `metal`, `plastique` ; envisager class weights ou rééchantillonnage.
- **Une seule configuration** : tester d'autres hyperparamètres (learning rate, dropout, fine-tuning partiel du backbone) et d'autres architectures.
- **Pas de validation croisée** : un seul split aléatoire peut surestimer les performances.
- **Métriques** : ajouter ROC-AUC et une analyse par classe des erreurs (confusions verre/plastique, par exemple).
- **Domaine** : TrashNet contient des photos posées sur fond neutre ; les photos réelles des utilisateurs sont plus variées → augmenter avec des photos « en conditions réelles ».

## 8. Questions de réflexion

1. Pourquoi le transfer learning est-il plus adapté ici qu'un CNN entraîné de zéro ? Quels biais peut introduire un backbone pré-entraîné sur ImageNet ?
2. Comment le déséquilibre des classes affecte-t-il la précision et le rappel de la classe `autres` ? Quelles stratégies (class weights, oversampling, Focal Loss) permettraient de corriger ça ?
3. La validation sur un unique split est-elle suffisante ? En quoi la validation croisée ou un split stratifié modifie-t-elle la confiance dans les métriques ?
4. Le modèle est déployé dans le navigateur via TensorFlow.js (~9 Mo) plutôt que sur un serveur Flask. Quels sont les compromis (latence, vie privée, mise à jour du modèle, charge serveur) ?
5. Quelles autres approches théoriques auraient pu être comparées (détection d'objets type YOLO pour localiser le déchet, segmentation, zero-shot avec un modèle vision-langage) ?

## 9. Application réalisée

- **Site statique** (`site/`) : interface + inférence TensorFlow.js dans le navigateur, déployé sur Vercel.
- **API Flask locale** (`app/`) : upload d'image → prédiction avec seuil de confiance.
- **Pipeline complet** : `src/prepare_data.py` → `src/train_model.py` → `src/evaluate_model.py` → `src/build_inference_model.py` → `src/export_tfjs.py`.
