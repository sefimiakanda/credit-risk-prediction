#!/usr/bin/env bash
# Entraîne les 3 modèles et sauvegarde les artefacts dans models/v1/
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m models.train_model
