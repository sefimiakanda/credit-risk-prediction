"""Tests de la logique de l'application et des explications (sans Gradio ni SHAP)."""
import numpy as np
import pandas as pd
import pytest

import app
from models.train_model import train_logreg
from utils.explain import (
    GROUP_LABELS,
    contribution_figure,
    feature_group,
    group_contributions,
    shap_contributions,
    top_factors,
)

CFG = {"random_state": 42, "models": {"cv_folds": 3, "logreg": {"C": 1.0, "max_iter": 500}}}


class LinearStub:
    """SHAP linéaire exact (coef × écart à la moyenne), même interface que shap.LinearExplainer."""

    def __init__(self, pipe, background):
        self.coef = pipe.named_steps["model"].coef_[0]
        self.mean = pipe.named_steps["preprocessor"].transform(background).mean().values

    def shap_values(self, X):
        return (X.values - self.mean) * self.coef


@pytest.fixture
def bundle():
    rng = np.random.default_rng(3)
    n = 800
    X = pd.DataFrame({
        "person_age": rng.integers(21, 60, n),
        "person_income": rng.integers(15_000, 150_000, n),
        "person_home_ownership": rng.choice(list(app.HOME_LABELS), n),
        "person_emp_length": rng.integers(0, 8, n).astype(float),
        "loan_intent": rng.choice(list(app.INTENT_LABELS), n),
        "loan_grade": rng.choice(list("ABCDEFG"), n),
        "loan_amnt": rng.integers(500, 30_000, n),
        "loan_int_rate": rng.uniform(5, 22, n),
        "loan_percent_income": rng.uniform(0.01, 0.6, n),
        "cb_person_default_on_file": rng.choice(["Y", "N"], n),
        "cb_person_cred_hist_length": rng.integers(2, 20, n),
    })
    score = 4 * X["loan_percent_income"] + X["loan_grade"].map(lambda g: "ABCDEFG".index(g)) / 3
    y = pd.Series((score + rng.normal(0, 0.4, n) > 2.2).astype(int))
    pipe, _ = train_logreg(CFG, X, y)
    return pipe, 0.5, LinearStub(pipe, X)


def test_build_record_derives_effort_and_accepts_missing():
    r = app.build_record(30, 40_000, "RENT", None, "PERSONAL", "C", 10_000, None, "N", 4)
    assert r["loan_percent_income"] == 0.25
    assert r["person_emp_length"] is None and r["loan_int_rate"] is None


@pytest.mark.parametrize("bad", [
    {"income": 0}, {"income": None}, {"amount": -5}, {"emp": -1}, {"rate": 150},
])
def test_build_record_rejects_invalid_inputs(bad):
    args = {"income": 40_000, "amount": 10_000, "emp": 3, "rate": 12.0}
    args.update(bad)
    with pytest.raises(ValueError):
        app.build_record(30, args["income"], "RENT", args["emp"], "PERSONAL", "C", args["amount"], args["rate"], "N", 4)


def test_every_encoded_column_belongs_to_a_known_group():
    from utils.preprocessing import BINARY_COLS, NUMERIC_COLS
    cols = NUMERIC_COLS + BINARY_COLS + [f"person_home_ownership_{k}" for k in app.HOME_LABELS] \
        + [f"loan_intent_{k}" for k in app.INTENT_LABELS]
    assert {feature_group(c) for c in cols} <= set(GROUP_LABELS)
    assert len({feature_group(c) for c in cols}) == 10


def test_grouping_preserves_additivity_and_sorts_by_impact(bundle):
    pipe, _thr, stub = bundle
    out = app.analyse(*app.EXAMPLES[2], bundle=bundle)
    X = pd.DataFrame([{c: out["record"][c] for c in app.RAW_FEATURES}])
    raw = shap_contributions(pipe, stub, X)
    grouped = group_contributions(raw)
    assert np.isclose(raw.sum(), grouped.sum())
    assert grouped.abs().is_monotonic_decreasing and len(grouped) == 10


def test_analyse_end_to_end_returns_three_factors_and_figure(bundle):
    out = app.analyse(*app.EXAMPLES[2], bundle=bundle)
    assert 0.0 <= out["result"]["probability"] <= 1.0
    assert len(out["factors"]) == 3 and out["explanation_error"] is None
    assert all({"label", "value", "contribution", "increases_risk"} <= set(f) for f in out["factors"])
    fig = contribution_figure(out["grouped"], out["record"])
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getbuffer().nbytes > 1000


def test_missing_values_are_displayed_not_crashing(bundle):
    out = app.analyse(30, 40_000, "RENT", None, "PERSONAL", "C", 10_000, None, "N", 4, bundle=bundle)
    values = {f["group"]: f["value"] for f in top_factors(out["grouped"], out["record"], k=10)}
    assert values["emp_length"] == "non renseignée"
    assert values["loan_grade"] == "C"            # taux inconnu : on n'affiche que la note


def test_explanation_failure_does_not_hide_prediction(bundle):
    pipe, thr, _ = bundle

    class Broken:
        def shap_values(self, X):
            raise RuntimeError("boom")

    out = app.analyse(*app.EXAMPLES[0], bundle=(pipe, thr, Broken()))
    assert out["result"]["label"] and out["grouped"] is None and out["explanation_error"]


def test_examples_are_valid_and_riskiest_scores_highest(bundle):
    scores = [app.analyse(*ex, bundle=bundle)["result"]["probability"] for ex in app.EXAMPLES]
    assert len(app.EXAMPLES) == 3 and all(len(ex) == 10 for ex in app.EXAMPLES)
    assert scores[0] < scores[2]                  # profil rassurant < profil à risque


def test_batch_contributions_match_single_and_group_additively(bundle):
    from utils.explain import (
        effect_by_category,
        global_importance,
        group_contributions_batch,
        shap_contributions_batch,
    )
    pipe, _, stub = bundle
    rng = np.random.default_rng(5)
    X = pd.DataFrame([dict(zip(app.RAW_FEATURES, [
        int(rng.integers(21, 60)), float(rng.integers(15_000, 90_000)), str(rng.choice(list(app.HOME_LABELS))),
        float(rng.integers(0, 8)), str(rng.choice(list(app.INTENT_LABELS))), str(rng.choice(list("ABCDEFG"))),
        float(rng.integers(1_000, 20_000)), float(rng.uniform(6, 20)), float(rng.uniform(0.05, 0.5)),
        str(rng.choice(["Y", "N"])), int(rng.integers(2, 15)),
    ])) for _ in range(60)])
    raw = shap_contributions_batch(pipe, stub, X)
    grouped = group_contributions_batch(raw)
    assert grouped.shape == (60, 10)
    assert np.allclose(raw.sum(axis=1), grouped.sum(axis=1))          # additivité conservée
    assert np.allclose(shap_contributions(pipe, stub, X).values, raw.iloc[0].values)

    imp = global_importance(grouped)
    assert np.isclose(imp["share_pct"].sum(), 100) and imp["mean_abs_shap"].is_monotonic_decreasing

    eff = effect_by_category(grouped, "home_ownership", X["person_home_ownership"])
    assert eff["n"].sum() == 60
    eff_bins = effect_by_category(grouped, "loan_percent_income", X["loan_percent_income"], [0, .2, .4, 1.0])
    assert eff_bins["n"].sum() == 60
