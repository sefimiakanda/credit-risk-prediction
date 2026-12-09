# Image de l'application Gradio (inférence + explications SHAP).
# Build :  docker build -t credit-risk-app .
# Lancer : docker run -p 7860:7860 credit-risk-app   ->  http://localhost:7860
#
# Prérequis : models/v1/best_model.joblib doit exister localement (make train / python -m models.train_model).
# ⚠ PYTHON_VERSION doit correspondre à celle de ton projet (fichier .python-version) : le modèle est un pickle.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# libgomp1 : requis par XGBoost / scikit-learn (OpenMP) sur une image slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# uv : installation reproductible depuis uv.lock
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# 1) dépendances d'abord (couche mise en cache tant que uv.lock ne change pas)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) code et modèle (seulement ce qu'il faut pour l'inférence)
COPY app.py config.yaml ./
COPY utils ./utils
COPY models ./models

# utilisateur non-root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["uv", "run", "--no-sync", "python", "app.py"]
