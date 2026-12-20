"""Construit une version d'inférence du modèle sans les couches d'augmentation.

Le checkpoint `models/smartclean.keras` contient une Sequential d'augmentation
(RandomFlip, RandomRotation, ...) et le prétraitement MobileNetV2 sous forme de
couches Keras 3 qui ne sont pas exportables proprement vers TensorFlow.js. Ce
script réutilise les couches entraînées (backbone, pooling, dropout, dense) et
sauvegarde `models/smartclean_inference.keras`. Les appelants doivent fournir
des pixels déjà normalisés avec `x / 127.5 - 1.0`.
"""
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "models" / "smartclean.keras"
OUTPUT_PATH = ROOT / "models" / "smartclean_inference.keras"
IMAGE_SIZE = (224, 224)


def main() -> None:
    if not SOURCE_PATH.exists():
        raise RuntimeError("Modèle source introuvable : models/smartclean.keras")

    trained = tf.keras.models.load_model(SOURCE_PATH)
    tail = trained.layers[2:]
    if len(tail) != 4:
        raise RuntimeError(
            "Architecture inattendue : attendu [backbone, pooling, dropout, dense], "
            f"reçu {[layer.name for layer in tail]}"
        )
    backbone, pooling, dropout, dense = tail

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = inputs
    x = backbone(x, training=False)
    x = pooling(x)
    x = dropout(x, training=False)
    outputs = dense(x)
    inference_model = tf.keras.Model(inputs, outputs, name="smartclean_inference")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    inference_model.save(OUTPUT_PATH)
    print("Modèle d'inférence enregistré dans:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
