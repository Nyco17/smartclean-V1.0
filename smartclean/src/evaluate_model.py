from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
MODEL_PATH = ROOT / "models" / "smartclean.keras"
REPORT_DIR = ROOT / "reports"
IMAGE_SIZE = (224, 224)


def main():
    if not MODEL_PATH.exists():
        raise RuntimeError("Aucun modèle trouvé. Exécutez first train_model.py.")

    test_dir = DATA_DIR / "test"
    test = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=16,
        shuffle=False,
        label_mode="int",
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    y_true = np.concatenate([y.numpy() for _, y in test], axis=0).reshape(-1)
    y_prob = model.predict(test, verbose=0)
    y_pred = y_prob.argmax(axis=1)

    class_names = test.class_names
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
