from pathlib import Path
import csv
import hashlib
import random
import shutil

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data"
OUTPUT = ROOT / "data_processed"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
MAX_IMAGES_PER_CLASS = 1000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}


def image_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_image(source: Path, destination: Path) -> bool:
    try:
        with Image.open(source) as image:
            image.load()
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((224, 224), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (224, 224), "white")
            offset = ((224 - image.width) // 2, (224 - image.height) // 2)
            canvas.paste(image, offset)
            canvas.save(destination, format="JPEG", quality=92)
            return True
    except Exception:
        return False


def main(seed: int = 42) -> None:
    random.seed(seed)
    seen = set()
    rows = []
    skipped = 0

    for split in RATIOS:
        split_dir = OUTPUT / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    categories = sorted(
        path for path in SOURCE.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not categories:
        raise RuntimeError(f"Aucune catégorie trouvée dans {SOURCE}")

    minimum_images = 3
    categories_without_enough_images = []

    for category_dir in categories:
        valid = []
        for image_path in category_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                digest = image_hash(image_path)
                if digest in seen:
                    skipped += 1
                    continue
                seen.add(digest)
                valid.append(image_path)

        if not valid:
            continue

        if len(valid) < minimum_images:
            categories_without_enough_images.append(
                f"{category_dir.name}: {len(valid)} image(s), minimum recommandé: {minimum_images}"
            )

        random.shuffle(valid)
        if len(valid) > MAX_IMAGES_PER_CLASS:
            valid = valid[:MAX_IMAGES_PER_CLASS]
        n_train = round(len(valid) * RATIOS["train"])
        n_val = n_train + round(len(valid) * RATIOS["val"])
        assignments = {
            "train": valid[:n_train],
            "val": valid[n_train:n_val],
            "test": valid[n_val:],
        }

        for split, image_paths in assignments.items():
            destination_dir = OUTPUT / split / category_dir.name
            destination_dir.mkdir(parents=True, exist_ok=True)
            for index, source_path in enumerate(image_paths):
                destination = destination_dir / f"{category_dir.name}_{index:05d}.jpg"
                if prepare_image(source_path, destination):
                    rows.append([str(destination.relative_to(ROOT)), category_dir.name, split])

    manifest = ROOT / "reports" / "dataset_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "category", "split"])
        writer.writerows(rows)

    if categories_without_enough_images:
        print("Attention — certaines classes sont insuffisamment représentées:")
        for warning in categories_without_enough_images:
            print(f"- {warning}")

    print(f"Images préparées : {len(rows)}")
    print(f"Doublons ignorés : {skipped}")
    print(f"Manifeste : {manifest}")


if __name__ == "__main__":
    main()
