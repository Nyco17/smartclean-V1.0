from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATHS = [
    ROOT / "models" / "smartclean_inference.keras",
    ROOT / "models" / "smartclean.keras",
]
CLASS_NAMES_PATH = ROOT / "models" / "class_names.txt"
MAX_IMAGE_SIZE = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE

CATEGORIES = {
    "plastique": "Déposez ce déchet dans la poubelle dédiée aux plastiques.",
    "papier_carton": "Déposez ce déchet propre et sec dans la poubelle dédiée au papier et au carton.",
    "verre": "Déposez ce déchet dans le bac à verre.",
    "metal": "Déposez ce déchet dans la poubelle dédiée aux métaux.",
    "organique": "Déposez ce déchet dans le bac organique ou dans un compost.",
    "autres": "Renseignez-vous sur la filière locale pour ce type de déchet.",
}

CATEGORY_LIST = [
    ("plastique", "Plastique", "🧴"),
    ("papier_carton", "Papier / carton", "📄"),
    ("verre", "Verre", "🍾"),
    ("metal", "Métal", "🔩"),
    ("organique", "Déchets organiques", "🍂"),
    ("autres", "Autres déchets", "❓"),
]

model = None
model_needs_preprocess = False
class_names = []


def load_model():
    global model, model_needs_preprocess, class_names
    if model is not None:
        return True
    model_path = next((path for path in MODEL_PATHS if path.exists()), None)
    if model_path is None or not CLASS_NAMES_PATH.exists():
        return False
    model_needs_preprocess = model_path.name == "smartclean_inference.keras"

    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        class_names = CLASS_NAMES_PATH.read_text(encoding="utf-8").splitlines()
        return bool(class_names)
    except Exception:
        return False


def predict(image_file):
    if image_file.mimetype not in ALLOWED_TYPES:
        return {"error": "Format non pris en charge. Utilisez une image JPG, PNG ou WebP."}

    try:
        image = Image.open(image_file.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return {"error": "Cette image ne peut pas être lue."}

    if not load_model():
        return {
            "error": "Le modèle n'est pas encore disponible.",
            "detail": "Ajoutez un modèle entraîné dans models/smartclean.keras.",
        }

    import numpy as np

    image = np.asarray(
        image.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32
    )
    if model_needs_preprocess:
        image = image / 127.5 - 1.0
    probabilities = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    predicted_index = int(probabilities.argmax())
    category = class_names[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    if confidence < 60:
        return {
            "error": "Le modèle n'est pas suffisamment certain.",
            "detail": "Prenez une photo plus nette, rapprochée et avec un bon éclairage.",
        }

    return {
        "category": category,
        "category_label": category.replace("_", " / ").upper(),
        "confidence": round(confidence, 1),
        "advice": CATEGORIES.get(category, CATEGORIES["autres"]),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    preview = None

    if request.method == "POST":
        image_file = request.files.get("photo")
        if not image_file or not image_file.filename:
            result = {"error": "Veuillez sélectionner une photographie."}
        else:
            result = predict(image_file)

    return render_template(
        "index.html", result=result, preview=preview, categories=CATEGORY_LIST
    )


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html",
        result={"error": "L'image dépasse la taille maximale autorisée de 10 Mo."},
        preview=None,
        categories=CATEGORY_LIST,
    ), 413


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
