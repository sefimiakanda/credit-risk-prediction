"""Inférence : charge le meilleur modèle et prédit le risque de défaut.

    from models.predict import load_model, predict_one
    model, threshold = load_model()
    predict_one({...}, model, threshold)
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from utils.preprocessing import ROOT, load_config

# Colonnes brutes attendues en entrée (celles du CSV, hors cible)
RAW_FEATURES = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length",
]


def load_model(model_dir: str | Path | None = None):
    """Retourne (pipeline complet, seuil de décision)."""
    model_dir = Path(model_dir) if model_dir else ROOT / load_config()["paths"]["models_dir"]
    pipe = joblib.load(model_dir / "best_model.joblib")
    with open(model_dir / "metrics.json", encoding="utf-8") as f:
        threshold = json.load(f)["threshold"]
    return pipe, threshold


def risk_level(proba: float, threshold: float) -> str:
    if proba >= threshold:
        return "Élevé"
    return "Modéré" if proba >= threshold / 2 else "Faible"


def predict_one(record: dict, pipe, threshold: float) -> dict:
    """Prédit pour un emprunteur (dict de colonnes brutes)."""
    missing = [c for c in RAW_FEATURES if c not in record]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    X = pd.DataFrame([{c: record[c] for c in RAW_FEATURES}])
    proba = float(pipe.predict_proba(X)[0, 1])
    return {
        "probability": proba,
        "prediction": int(proba >= threshold),
        "label": "Défaut probable" if proba >= threshold else "Remboursement probable",
        "risk_level": risk_level(proba, threshold),
        "threshold": float(threshold),
    }
