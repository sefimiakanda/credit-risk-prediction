#!/usr/bin/env bash
# Prépare les données : raw -> interim -> processed + préprocesseur
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m utils.preprocessing
