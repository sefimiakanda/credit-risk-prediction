"""Tests unitaires du nettoyage, du split et du préprocesseur."""
import numpy as np
import pandas as pd
import pytest

from utils.preprocessing import (
    build_preprocessor,
    clean_data,
    load_config,
    split_data,
)

CFG = {"max_age": 100, "max_emp_length": 60, "min_working_age": 14}


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame({
        "person_age": rng.integers(21, 60, n),
        "person_income": rng.integers(10_000, 150_000, n),
        "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], n),
        "person_emp_length": rng.integers(0, 8, n).astype(float),  # <= 21 - 14 : cohérent avec l'âge
        "loan_intent": rng.choice(["PERSONAL", "EDUCATION", "MEDICAL"], n),
        "loan_grade": rng.choice(list("ABCDEFG"), n),
        "loan_amnt": rng.integers(500, 30_000, n),
        "loan_int_rate": rng.uniform(5, 22, n),
        "loan_status": rng.choice([0, 1], n, p=[0.78, 0.22]),
        "loan_percent_income": rng.uniform(0.01, 0.6, n),
        "cb_person_default_on_file": rng.choice(["Y", "N"], n),
        "cb_person_cred_hist_length": rng.integers(2, 20, n),
    })


def test_clean_removes_duplicates_and_outliers(df):
    dirty = pd.concat([df, df.iloc[:5]], ignore_index=True)          # 5 doublons
    dirty.loc[10, "person_age"] = 144                                  # âge aberrant
    dirty.loc[11, "person_emp_length"] = 123.0                         # ancienneté aberrante
    clean, report = clean_data(dirty, CFG)
    assert report["duplicates_removed"] == 5
    assert clean["person_age"].max() <= 100
    assert clean["person_emp_length"].max() <= 60
    assert report["rows_final"] == len(clean) == len(df) - 2


def test_split_proportions_and_stratification(df):
    train, val, test = split_data(df, "loan_status", 0.15, 0.15, seed=42)
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(len(train) / len(df) - 0.70) < 0.02
    assert abs(len(val) / len(df) - 0.15) < 0.02
    rates = [p["loan_status"].mean() for p in (train, val, test)]
    assert max(rates) - min(rates) < 0.02


def test_preprocessor_no_nan_and_imputes_by_grade(df):
    X = df.drop(columns=["loan_status"])
    X.loc[X.index[:20], "loan_int_rate"] = np.nan
    X.loc[X.index[:20], "person_emp_length"] = np.nan
    out = build_preprocessor().fit(X).transform(X)
    assert not out.isna().any().any()
    assert out["emp_length_missing"].sum() == 20


def test_preprocessor_handles_unseen_category_and_missing_inputs(df):
    X = df.drop(columns=["loan_status"])
    pre = build_preprocessor().fit(X)
    new = X.iloc[:1].copy()
    new["loan_intent"] = "NOUVELLE_CATEGORIE"
    new["loan_int_rate"] = np.nan
    out = pre.transform(new)
    assert out.shape[0] == 1 and not out.isna().any().any()


def test_config_has_expected_sections():
    cfg = load_config()
    assert {"target", "paths", "split", "cleaning"} <= set(cfg)
