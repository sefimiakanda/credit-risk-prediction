"""Entraînement et comparaison des 3 modèles.

    Modèle 1 : Régression logistique (baseline, class_weight='balanced')
    Modèle 2 : Random Forest + GridSearchCV (scoring ROC-AUC)
    Modèle 3 : XGBoost avec early stopping sur le set de validation

Usage (depuis la racine) :  uv run python -m models.train_model
"""
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from utils.metrics import best_f1_threshold, cross_val_ci, evaluate_binary
from utils.preprocessing import ROOT, build_preprocessor, load_config

logger = logging.getLogger(__name__)

MODEL_LABELS = {
    "logreg": "Régression logistique (baseline)",
    "random_forest": "Random Forest (GridSearchCV)",
    "xgboost": "XGBoost (early stopping)",
}


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def load_splits(cfg: dict) -> dict:
    """{'train': (X, y), 'val': (X, y), 'test': (X, y)} depuis data/processed/."""
    folder, target = ROOT / cfg["paths"]["processed_dir"], cfg["target"]
    data = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(folder / f"{name}.csv")
        data[name] = (df.drop(columns=[target]), df[target])
    return data


# --------------------------------------------------------------------------- #
# Les 3 modèles (chaque pipeline = préprocesseur + classifieur : pas de fuite)
# --------------------------------------------------------------------------- #
def train_logreg(cfg: dict, X, y):
    clf = LogisticRegression(class_weight="balanced", random_state=cfg["random_state"],
                             **cfg["models"]["logreg"])
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", clf)])
    return pipe.fit(X, y), {}


def train_random_forest(cfg: dict, X, y):
    seed = cfg["random_state"]
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestClassifier(class_weight="balanced_subsample",
                                         random_state=seed, n_jobs=-1)),
    ])
    search = GridSearchCV(
        pipe, cfg["models"]["random_forest"]["grid"], scoring="roc_auc",
        cv=StratifiedKFold(cfg["models"]["cv_folds"], shuffle=True, random_state=seed),
        refit=True, verbose=1,
    )
    search.fit(X, y)
    info = {"best_params": search.best_params_, "grid_best_cv_auc": float(search.best_score_)}
    return search.best_estimator_, info


def train_xgboost(cfg: dict, X_train, y_train, X_val, y_val):
    """Early stopping sur le set de validation (jamais sur le test)."""
    try:
        from xgboost import XGBClassifier
    except ImportError as e:  # message clair plutôt qu'une trace obscure
        raise ImportError("XGBoost est requis : `uv add xgboost`") from e

    params = dict(cfg["models"]["xgboost"])
    stop = params.pop("early_stopping_rounds")
    seed = cfg["random_state"]
    # déséquilibre : poids de la classe positive = (#non-défauts / #défauts)
    spw = float((y_train == 0).sum() / (y_train == 1).sum())

    # Le préprocesseur est appris sur le train, puis appliqué au train ET à la validation
    pre = build_preprocessor().fit(X_train)
    clf = XGBClassifier(**params, scale_pos_weight=spw, eval_metric="auc",
                        early_stopping_rounds=stop, random_state=seed, n_jobs=-1)
    clf.fit(pre.transform(X_train), y_train,
            eval_set=[(pre.transform(X_val), y_val)], verbose=False)
    best_n = int(clf.best_iteration) + 1
    logger.info("XGBoost : early stopping à %d arbres (plafond %d)", best_n, params["n_estimators"])

    pipe = Pipeline([("preprocessor", pre), ("model", clf)])
    # Pour la validation croisée (sans eval_set) : même modèle, nombre d'arbres figé
    cv_params = {**params, "n_estimators": best_n}
    cv_estimator = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", XGBClassifier(**cv_params, scale_pos_weight=spw, eval_metric="auc",
                                random_state=seed, n_jobs=-1)),
    ])
    return pipe, {"best_n_estimators": best_n, "scale_pos_weight": spw,
                  "cv_estimator": cv_estimator}


# --------------------------------------------------------------------------- #
# Évaluation d'un modèle entraîné (validation + CV 5-fold + importances)
# --------------------------------------------------------------------------- #
def get_feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["preprocessor"].named_steps["encode"].get_feature_names_out())


def feature_importance(pipe: Pipeline) -> pd.Series:
    """Régression logistique : |coefficient| (features standardisées) ; arbres : importance native."""
    model = pipe.named_steps["model"]
    values = np.abs(model.coef_[0]) if hasattr(model, "coef_") else model.feature_importances_
    return pd.Series(values, index=get_feature_names(pipe)).sort_values(ascending=False)


def assess_model(name: str, pipe: Pipeline, info: dict, data: dict, cfg: dict) -> dict:
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]
    proba = pipe.predict_proba(X_val)[:, 1]
    thr = best_f1_threshold(y_val, proba)          # seuil choisi sur la VALIDATION
    cv = cross_val_ci(info.get("cv_estimator", pipe), X_tr, y_tr,
                      cv=cfg["models"]["cv_folds"], seed=cfg["random_state"])
    return {
        "name": name, "label": MODEL_LABELS[name], "pipeline": pipe,
        "val_proba": proba, "threshold": thr,
        "val_metrics": evaluate_binary(y_val, proba, thr),
        "cv": cv, "importance": feature_importance(pipe),
        "info": {k: v for k, v in info.items() if k != "cv_estimator"},
    }


def train_all(cfg: dict, data: dict) -> dict:
    X_tr, y_tr = data["train"]
    X_val, y_val = data["val"]
    results = {}
    steps = {
        "logreg": lambda: train_logreg(cfg, X_tr, y_tr),
        "random_forest": lambda: train_random_forest(cfg, X_tr, y_tr),
        "xgboost": lambda: train_xgboost(cfg, X_tr, y_tr, X_val, y_val),
    }
    for name, fit in steps.items():
        t0 = time.time()
        pipe, info = fit()
        results[name] = assess_model(name, pipe, info, data, cfg)
        m = results[name]["val_metrics"]
        logger.info("%-14s | val AUC=%.4f | F1=%.3f | recall=%.3f | %.0fs",
                    name, m["roc_auc"], m["f1"], m["recall"], time.time() - t0)
    return results


# --------------------------------------------------------------------------- #
# Sauvegarde des artefacts (models/<version>/)
# --------------------------------------------------------------------------- #
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Non sérialisable : {type(o)}")


def select_best(results: dict) -> str:
    """Meilleur modèle = plus haut ROC-AUC sur la validation."""
    return max(results, key=lambda n: results[n]["val_metrics"]["roc_auc"])


def save_artifacts(results: dict, cfg: dict) -> str:
    out = ROOT / cfg["paths"]["models_dir"]
    out.mkdir(parents=True, exist_ok=True)
    best = select_best(results)
    for name, r in results.items():
        joblib.dump(r["pipeline"], out / f"{name}.joblib")
    joblib.dump(results[best]["pipeline"], out / "best_model.joblib")

    metrics = {
        "best_model": best,
        "threshold": results[best]["threshold"],
        "n_features": len(results[best]["importance"]),
        "models": {
            n: {"label": r["label"], "val_metrics": r["val_metrics"], "cv": r["cv"],
                "info": r["info"], "top10_features": r["importance"].head(10).to_dict()}
            for n, r in results.items()
        },
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=_json_default)
    logger.info("Artefacts sauvegardés dans %s | meilleur modèle : %s", out, best)
    return best


def main() -> None:
    cfg = load_config()
    logs = ROOT / cfg["paths"]["logs_dir"]
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(logs / "training_logs.txt", encoding="utf-8")],
    )
    data = load_splits(cfg)
    results = train_all(cfg, data)
    save_artifacts(results, cfg)


if __name__ == "__main__":
    # ré-import sous le vrai nom du module (cf. utils/preprocessing.py : évite `__main__.X` dans le pickle)
    from models.train_model import main as _run

    _run()
