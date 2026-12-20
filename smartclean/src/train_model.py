from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42


def main():
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"

    if not train_dir.exists():
        raise RuntimeError("Exécutez d'abord: python src/prepare_data.py")

    for category_dir in (ROOT / "data").iterdir():
        if (category_dir.is_dir()
                and not category_dir.name.startswith(".")):
            image_count = sum(
                1 for image in category_dir.iterdir()
                if image.is_file() and image.suffix.lower() in {
                    ".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"
                }
            )
            if image_count == 0:
                continue
            if image_count < 10:
                raise RuntimeError(
                    f"Dataset insuffisant : {category_dir.name} contient seulement "
                    f"{image_count} images. Ajoutez au moins 10 images par classe "
                    "avant l'entraînement."
                )

    train = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        label_mode="categorical",
    )
    val = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        label_mode="categorical",
    )

    class_names = train.class_names
    num_classes = len(class_names)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.12),
    ], name="augmentation")

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_DIR / "smartclean.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train,
        validation_data=val,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    MODEL_DIR.joinpath("class_names.txt").write_text(
        "\n".join(class_names), encoding="utf-8"
    )

    history_path = REPORT_DIR / "training_history.json"
    import json
    history_path.write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    print("Modèle enregistré dans:", MODEL_DIR / "smartclean.keras")
    print("Classes:", class_names)


if __name__ == "__main__":
    main()
