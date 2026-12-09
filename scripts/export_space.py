"""Prépare le dossier `space/` à pousser sur Hugging Face Spaces.

    uv run python scripts/export_space.py            # Space « Gradio » (Python choisi par HF)
    uv run python scripts/export_space.py --docker   # Space « Docker » (TA version de Python)

Contenu : app.py, code d'inférence minimal, modèle + métadonnées, requirements.txt,
README.md avec l'en-tête de configuration du Space. Le modèle est pickle-é avec les
versions de tes librairies : le Space DOIT utiliser les mêmes (d'où requirements.txt
exporté depuis uv.lock et python_version identique).
"""
import os
import shutil
import stat
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
VERSION = os.getenv("MODEL_VERSION", "v1")

CODE_FILES = [
    "app.py", "config.yaml",
    "utils/__init__.py", "utils/preprocessing.py", "utils/feature_engineering.py", "utils/explain.py",
    "models/__init__.py", "models/predict.py",
]
MODEL_FILES = [f"models/{VERSION}/best_model.joblib", f"models/{VERSION}/metrics.json"]

README = """---
title: Credit Risk Prediction
emoji: 💳
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {gradio_version}
python_version: "{python_version}"
app_file: app.py
pinned: false
---

# 💳 Prédiction du risque de défaut de micro-crédit

Modèle de machine learning (comparaison Régression logistique / Random Forest / XGBoost)
avec **explications SHAP** : pour chaque prédiction, les 3 facteurs qui ont le plus influencé le résultat.

⚠️ Outil pédagogique, pas une décision de crédit. Données : jeu public de prêts, utilisé comme proxy
du micro-crédit mobile africain.
"""


README_DOCKER = """---
title: Credit Risk Prediction
emoji: 💳
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 💳 Prédiction du risque de défaut de micro-crédit

Modèle de machine learning (comparaison Régression logistique / Random Forest / XGBoost)
avec **explications SHAP** : pour chaque prédiction, les 3 facteurs qui ont le plus influencé le résultat.

⚠️ Outil pédagogique, pas une décision de crédit. Données : jeu public de prêts, utilisé comme proxy
du micro-crédit mobile africain.
"""

DOCKERFILE = """FROM python:{python_version}-slim

# libgomp1 : requis par XGBoost / scikit-learn (OpenMP) sur une image slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \\
    PYTHONUNBUFFERED=1 \\
    GRADIO_SERVER_NAME=0.0.0.0 \\
    GRADIO_SERVER_PORT=7860

WORKDIR /app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . /app
EXPOSE 7860
CMD ["python", "app.py"]
"""


def fail(msg: str) -> None:
    sys.exit(f"❌ {msg}")


def _force_remove(func, path, *_):
    """Windows : retire l'attribut lecture seule puis réessaie (fichiers Git, OneDrive)."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clean_space() -> None:
    """Vide space/ SAUF le dossier .git (space/ peut être un dépôt Git relié à Hugging Face)."""
    if not SPACE.exists():
        return
    kwargs = {"onexc": _force_remove} if sys.version_info >= (3, 12) else {"onerror": _force_remove}
    for item in SPACE.iterdir():
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item, **kwargs)
        else:
            os.chmod(item, stat.S_IWRITE)
            item.unlink()


def main() -> None:
    missing = [f for f in CODE_FILES + MODEL_FILES if not (ROOT / f).exists()]
    if missing:
        fail(f"Fichiers introuvables : {missing}\n   -> lance d'abord `make data train`.")
    req = ROOT / "requirements.txt"
    if not req.exists():
        fail("requirements.txt introuvable.\n   -> uv export --no-dev --no-hashes --no-emit-project -o requirements.txt")

    clean_space()
    for rel in CODE_FILES + MODEL_FILES:
        dest = SPACE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)

    # requirements : on retire la ligne `-e .` (le projet lui-même) si elle est présente
    lines = [ln for ln in req.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("-e")]
    (SPACE / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # jeu de référence SHAP (utile seulement si le meilleur modèle est la régression logistique)
    train = ROOT / "data" / "processed" / "train.csv"
    if train.exists():
        bg = pd.read_csv(train).drop(columns=["loan_status"]).sample(200, random_state=42)
        bg.to_csv(SPACE / "models" / VERSION / "background.csv", index=False)

    try:
        gradio_version = metadata.version("gradio")
    except metadata.PackageNotFoundError:
        gradio_version = "REMPLACE_PAR_LA_VERSION_DE_GRADIO"
        print("⚠️  gradio n'est pas installé ici : complète `sdk_version` dans space/README.md")
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    if "--docker" in sys.argv:
        (SPACE / "README.md").write_text(README_DOCKER, encoding="utf-8")
        (SPACE / "Dockerfile").write_text(DOCKERFILE.format(python_version=py), encoding="utf-8")
    else:
        (SPACE / "README.md").write_text(README.format(gradio_version=gradio_version, python_version=py), encoding="utf-8")

    size = sum(f.stat().st_size for f in SPACE.rglob("*") if f.is_file() and ".git" not in f.parts) / 1e6
    mode = "Docker" if "--docker" in sys.argv else "Gradio"
    print(f"✅ Dossier prêt ({mode}) : {SPACE}  ({size:.1f} Mo, Python {py}, gradio {gradio_version})")
    for f in sorted(p for p in SPACE.rglob("*") if p.is_file() and ".git" not in p.parts):
        print("   ", f.relative_to(SPACE))


if __name__ == "__main__":
    main()
