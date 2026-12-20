"""Exporte le modèle d'inférence vers TensorFlow.js pour le site statique.

Produit dans site/model/ :
- model.json + poids .bin (format GraphModel)
- class_names.json (tableau de noms de classes)

Le modèle attend des pixels normalisés : x / 127.5 - 1.0
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "smartclean_inference.keras"
SAVED_MODEL_DIR = ROOT / "models" / "smartclean_savedmodel"
CLASS_NAMES_PATH = ROOT / "models" / "class_names.txt"
OUTPUT_DIR = ROOT / "site" / "model"


def main() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Modèle d'inférence introuvable. "
            "Exécutez d'abord src/build_inference_model.py."
        )
    if not CLASS_NAMES_PATH.exists():
        raise RuntimeError(
            "Fichier de classes introuvable : models/class_names.txt"
        )

    try:
        import tensorflowjs  # noqa: F401
        from tensorflowjs.converters import converter
    except ImportError:
        print("Installation de tensorflowjs...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "tensorflowjs"]
        )
        from tensorflowjs.converters import converter

    print("Sauvegarde SavedModel...")
    model = tf.keras.models.load_model(MODEL_PATH)
    shutil.rmtree(SAVED_MODEL_DIR, ignore_errors=True)
    tf.saved_model.save(model, str(SAVED_MODEL_DIR))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Conversion TensorFlow.js en cours...")
    converter.convert([
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        str(SAVED_MODEL_DIR),
        str(OUTPUT_DIR),
    ])

    names = CLASS_NAMES_PATH.read_text(encoding="utf-8").split()
    (OUTPUT_DIR / "class_names.json").write_text(
        json.dumps(names, ensure_ascii=False), encoding="utf-8"
    )

    size_mb = sum(
        f.stat().st_size for f in OUTPUT_DIR.rglob("*") if f.is_file()
    ) / 1e6
    print(f"Modèle exporté dans {OUTPUT_DIR} ({size_mb:.1f} Mo)")
    print("Redéployez le dossier site/ sur Vercel pour activer l'analyse.")


if __name__ == "__main__":
    main()
