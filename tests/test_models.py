"""Tests des métriques, de l'entraînement (baseline) et de l'inférence."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from models.predict import RAW_FEATURES, load_model, predict_one, risk_level
from models.train_model import feature_importance, get_feature_names, train_logreg
from utils.metrics import (
    best_f1_threshold,
    confidence_interval,
    cross_val_ci,
    evaluate_binary,
)

CFG = {"random_state": 42, "models": {"cv_folds": 3, "logreg": {"C": 1.0, "max_iter": 500}}}


@pytest.fixture
def data():
    """Données synthétiques avec un vrai signal (taux d'effort + note => défaut)."""
    rng = np.random.default_rng(1)
    n = 600
    X = pd.DataFrame({
        "person_age": rng.integers(21, 60, n),
        "person_income": rng.integers(15_000, 150_000, n),
        "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], n),
        "person_emp_length": rng.integers(0, 8, n).astype(float),
        "loan_intent": rng.choice(["PERSONAL", "EDUCATION", "MEDICAL"], n),
        "loan_grade": rng.choice(list("ABCDEFG"), n),
        "loan_amnt": rng.integers(500, 30_000, n),
        "loan_int_rate": rng.uniform(5, 22, n),
        "loan_percent_income": rng.uniform(0.01, 0.6, n),
        "cb_person_default_on_file": rng.choice(["Y", "N"], n),
        "cb_person_cred_hist_length": rng.integers(2, 20, n),
    })
    score = 4 * X["loan_percent_income"] + (X["loan_grade"].map(lambda g: "ABCDEFG".index(g)) / 3)
    y = pd.Series((score + rng.normal(0, 0.4, n) > 2.2).astype(int), name="loan_status")
    return X, y


def test_confidence_interval_contains_mean_and_shrinks_with_low_variance():
    m, lo, hi = confidence_interval([0.90, 0.91, 0.92, 0.93, 0.94])
    assert lo < m < hi and abs(m - 0.92) < 1e-9
    _, lo2, hi2 = confidence_interval([0.92, 0.92, 0.921, 0.919, 0.92])
    assert (hi2 - lo2) < (hi - lo)


def test_evaluate_binary_perfect_and_threshold():
    y = np.array([0, 0, 1, 1])
    m = evaluate_binary(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["roc_auc"] == 1.0 and m["recall"] == 1.0 and m["precision"] == 1.0
    assert 0.2 < best_f1_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) <= 0.8


def test_logreg_trains_and_beats_random(data):
    X, y = data
    pipe, _ = train_logreg(CFG, X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert evaluate_binary(y, proba)["roc_auc"] > 0.75


def test_cross_val_ci_structure(data):
    X, y = data
    pipe, _ = train_logreg(CFG, X, y)
    cv = cross_val_ci(pipe, X, y, cv=3)
    assert set(cv) == {"roc_auc", "f1", "recall", "precision"}
    lo, hi = cv["roc_auc"]["ci95"]
    assert lo <= cv["roc_auc"]["mean"] <= hi and len(cv["roc_auc"]["folds"]) == 3


def test_feature_importance_has_all_features_sorted(data):
    X, y = data
    pipe, _ = train_logreg(CFG, X, y)
    imp = feature_importance(pipe)
    assert len(imp) == len(get_feature_names(pipe)) >= 15
    assert imp.is_monotonic_decreasing


def test_predict_one_end_to_end(data, tmp_path):
    X, y = data
    pipe, _ = train_logreg(CFG, X, y)
    joblib.dump(pipe, tmp_path / "best_model.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({"threshold": 0.5}))
    model, thr = load_model(tmp_path)

    record = X.iloc[0].to_dict()
    out = predict_one(record, model, thr)
    assert 0.0 <= out["probability"] <= 1.0 and out["prediction"] in (0, 1)

    record["loan_int_rate"] = None            # valeur manquante tolérée
    record["person_emp_length"] = None
    assert 0.0 <= predict_one(record, model, thr)["probability"] <= 1.0

    with pytest.raises(ValueError):
        predict_one({"person_age": 30}, model, thr)


def test_risk_level_boundaries():
    assert risk_level(0.9, 0.5) == "Élevé"
    assert risk_level(0.3, 0.5) == "Modéré"
    assert risk_level(0.1, 0.5) == "Faible"
    assert len(RAW_FEATURES) == 11
