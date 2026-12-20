from pathlib import Path

ROOT = Path(__file__).resolve().parent / "smartclean"

for directory in (
    "data/raw",
    "data/external",
    "data/processed",
    "notebooks",
    "src",
    "app/templates",
    "app/static",
    "models",
    "reports/figures",
    "tests",
):
    (ROOT / directory).mkdir(parents=True, exist_ok=True)

print(f"Structure SMARTCLEAN créée dans : {ROOT}")
