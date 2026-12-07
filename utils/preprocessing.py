"""Nettoyage, split et pipeline de prétraitement.

Usage (depuis la racine du projet) :
    uv run python -m utils.preprocessing
"""
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.feature_engineering import FeatureEngineer

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)

# Colonnes après FeatureEngineer
NUMERIC_COLS = [
    "person_age", "person_emp_length", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_cred_hist_length",
    "loan_grade", "log_income", "interest_burden",
]
BINARY_COLS = ["cb_person_default_on_file", "emp_length_missing"]
NOMINAL_COLS = ["person_home_ownership", "loan_intent"]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# 1. Nettoyage (règles de ligne, sans apprentissage -> pas de fuite de données)
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Supprime doublons et valeurs incohérentes. Retourne (df propre, rapport)."""
    report = {"rows_initial": len(df)}

    df = df.drop_duplicates()
    report["duplicates_removed"] = report["rows_initial"] - len(df)

    n = len(df)
    df = df[df["person_age"] <= cfg["max_age"]]
    report["age_outliers_removed"] = n - len(df)

    n = len(df)
    df = df[~(df["person_emp_length"] > cfg["max_emp_length"])]
    report["emp_length_outliers_removed"] = n - len(df)

    # ancienneté pro impossible par rapport à l'âge (NaN -> comparaison False -> conservé)
    n = len(df)
    df = df[~(df["person_emp_length"] > df["person_age"] - cfg["min_working_age"])]
    report["emp_vs_age_inconsistent_removed"] = n - len(df)

    report["rows_final"] = len(df)
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# 2. Split 70 / 15 / 15 stratifié
# --------------------------------------------------------------------------- #
def split_data(df: pd.DataFrame, target: str, val_size: float = 0.15,
               test_size: float = 0.15, seed: int = 42):
    train, temp = train_test_split(
        df, test_size=val_size + test_size, stratify=df[target], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=test_size / (val_size + test_size),
        stratify=temp[target], random_state=seed,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Pipeline de prétraitement (APPRIS sur le train uniquement)
# --------------------------------------------------------------------------- #
class MissingValueImputer(BaseEstimator, TransformerMixin):
    """Imputation guidée par le métier.

    - loan_int_rate : médiane par loan_grade (le taux dépend presque entièrement
      de la note : A ~ 7 %, G ~ 20 %), repli sur la médiane globale.
    - person_emp_length : médiane globale + indicateur 'emp_length_missing'
      (l'absence est informative : ~31 % de défaut vs ~21 %).
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.rate_by_grade_ = X.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        self.rate_global_ = X["loan_int_rate"].median()
        self.emp_median_ = X["person_emp_length"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["emp_length_missing"] = X["person_emp_length"].isna().astype(int)
        rate_fill = X["loan_grade"].map(self.rate_by_grade_).fillna(self.rate_global_)
        X["loan_int_rate"] = X["loan_int_rate"].fillna(rate_fill)
        X["person_emp_length"] = X["person_emp_length"].fillna(self.emp_median_)
        return X


def build_preprocessor() -> Pipeline:
    """Imputation -> feature engineering -> encodage/standardisation."""
    encode = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("bin", "passthrough", BINARY_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline([
        ("imputer", MissingValueImputer()),
        ("features", FeatureEngineer()),
        ("encode", encode),
    ])


# --------------------------------------------------------------------------- #
# 4. Orchestration : raw -> interim -> processed
# --------------------------------------------------------------------------- #
def prepare_data() -> None:
    cfg = load_config()
    target, seed = cfg["target"], cfg["random_state"]
    paths = {k: ROOT / v for k, v in cfg["paths"].items()}

    paths["logs_dir"].mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(paths["logs_dir"] / "training_logs.txt", encoding="utf-8")],
    )

    raw = pd.read_csv(paths["raw"])
    clean, report = clean_data(raw, cfg["cleaning"])
    logger.info("Nettoyage : %s", json.dumps(report))

    paths["interim"].parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(paths["interim"], index=False)

    train, val, test = split_data(clean, target, cfg["split"]["val_size"],
                                  cfg["split"]["test_size"], seed)
    paths["processed_dir"].mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "val": val, "test": test}.items():
        part.to_csv(paths["processed_dir"] / f"{name}.csv", index=False)
        logger.info("%-5s : %5d lignes | taux de défaut = %.3f",
                    name, len(part), part[target].mean())

    pre = build_preprocessor().fit(train.drop(columns=[target]))
    paths["models_dir"].mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, paths["models_dir"] / "preprocessor.joblib")
    n_feat = pre.transform(train.drop(columns=[target])).shape[1]
    logger.info("Préprocesseur ajusté sur le train -> %d features", n_feat)


if __name__ == "__main__":
    # Ré-import sous le vrai nom du module : sinon les classes custom seraient
    # pickle-ées comme `__main__.MissingValueImputer` et illisibles ailleurs
    # (notebooks, Gradio, Hugging Face Spaces).
    from utils.preprocessing import prepare_data as _run

    _run()
