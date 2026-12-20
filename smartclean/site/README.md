# SMARTCLEAN — Site statique (Vercel)

Version 100 % statique de l'interface, prête pour Vercel.
L'analyse se fait dans le navigateur via TensorFlow.js :

- `model/model.json` + poids : modèle converti au format GraphModel
- `model/class_names.json` : liste des classes
- Le site normalise les pixels (`x / 127.5 - 1`) avant l'inférence.
- Sans modèle, le site affiche l'interface et un message « modèle indisponible ».

## Déploiement Vercel

Sans CLI : https://vercel.com/new → glissez-déposez le dossier `site/`.

Avec CLI :

```powershell
npm i -g vercel
vercel login
vercel --prod
```

## Après l'entraînement du modèle

Depuis le dossier `smartclean/` :

```powershell
.\.venv\Scripts\python.exe src/export_tfjs.py
```

Le script convertit `models/smartclean.keras` vers `site/model/`
(`model.json`, poids `.bin`, `class_names.json`).
Redéployez ensuite le dossier `site/` sur Vercel.
