"""Ingénierie des caractéristiques (transformations sans état à apprendre)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# La note de prêt est ordinale : A (meilleur profil) -> G (le plus risqué)
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]
GRADE_MAP = {g: i for i, g in enumerate(GRADE_ORDER)}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Encode les variables ordinales/binaires et crée les features dérivées.

    - loan_grade                -> entier 0..6 (ordre métier A<...<G)
    - cb_person_default_on_file -> 1 si 'Y' (défaut passé), sinon 0
    - log_income                -> log(1 + revenu) : réduit l'asymétrie (revenus jusqu'à 6M)
    - interest_burden           -> loan_percent_income * loan_int_rate :
                                   poids du prêt dans le revenu, pondéré par son coût
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["loan_grade"] = X["loan_grade"].map(GRADE_MAP)
        X["cb_person_default_on_file"] = (X["cb_person_default_on_file"] == "Y").astype(int)
        X["log_income"] = np.log1p(X["person_income"])
        X["interest_burden"] = X["loan_percent_income"] * X["loan_int_rate"]
        return X.drop(columns=["person_income"])
