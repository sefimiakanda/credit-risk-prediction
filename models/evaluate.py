"""Évaluation finale du meilleur modèle sur le jeu de TEST (touché une seule fois).

Usage :  uv run python -m models.evaluate
"""
import json
import logging

import joblib

from utils.metrics import evaluate_binary
from utils.preprocessing import ROOT, load_config

logger = logging.getLogger(__name__)


def evaluate_on_test(cfg: dict | None = None):
    """Retourne (métriques test, probabilités test, y_test, pipeline, seuil)."""
    from models.train_model import load_splits

    cfg = cfg or load_config()
    model_dir = ROOT / cfg["paths"]["models_dir"]
    with open(model_dir / "metrics.json", encoding="utf-8") as f:
        meta = json.load(f)
    pipe = joblib.load(model_dir / "best_model.joblib")
    X_test, y_test = load_splits(cfg)["test"]
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_binary(y_test, proba, meta["threshold"])  # seuil fixé sur la validation
    metrics["model"] = meta["best_model"]
    return metrics, proba, y_test, pipe, meta["threshold"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config()
    metrics, *_ = evaluate_on_test(cfg)
    out = ROOT / cfg["paths"]["models_dir"] / "test_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Test (%s) : %s", metrics["model"],
                {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    from models.evaluate import main as _run

    _run()
