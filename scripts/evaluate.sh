#!/usr/bin/env bash
# Évalue le meilleur modèle sur le jeu de test (une seule fois)
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m models.evaluate
