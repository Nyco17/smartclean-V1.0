from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
MODEL_PATH = ROOT / "models" / "smartclean.keras"
REPORT_DIR = ROOT / "reports"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}


def main():
    if not MODEL_PATH.exists():
        raise RuntimeError("Aucun modèle trouvé. Exécutez d'abord train_model.py.")

    test_dir = DATA_DIR / "test"
    class_names = sorted(
        path.name for path in test_dir.iterdir() if path.is_dir()
    )
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    samples = sorted(
        (path, class_to_idx[path.parent.name])
        for name in class_names
        for path in (test_dir / name).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not samples:
        raise RuntimeError(f"Aucune image de test dans {test_dir}")

    model = tf.keras.models.load_model(MODEL_PATH)

    y_true = []
    probabilities = []
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        x = np.stack([
            np.asarray(
                Image.open(path).convert("RGB").resize(IMAGE_SIZE)
            )
            for path, _ in batch
        ]).astype("float32")
        probabilities.append(model.predict(x, verbose=0))
        y_true.extend(label for _, label in batch)
        print(f"{min(start + BATCH_SIZE, len(samples))}/{len(samples)}")

    y_prob = np.concatenate(probabilities, axis=0)
    y_pred = y_prob.argmax(axis=1)
    y_true = np.asarray(y_true)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"classification_report": report, "confusion_matrix": matrix,
              "classes": class_names}
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
