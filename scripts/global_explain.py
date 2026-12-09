"""Explications GLOBALES du meilleur modèle, pour le rapport d'interprétabilité.

    uv run python scripts/global_explain.py

Produit dans reports/ :
  - figures/global_shap.png     importance moyenne (|SHAP|) par variable
  - global_importance.csv       mêmes chiffres en tableau
  - global_effects.csv          effet moyen par modalité / tranche (RENT, note A..G, effort 0-10 %...)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.predict import load_model  # noqa: E402
from utils.explain import (  # noqa: E402
    GROUP_LABELS, build_explainer, effect_by_category, global_importance,
    group_contributions_batch, shap_contributions_batch,
)
from utils.preprocessing import load_config  # noqa: E402

N_SAMPLE = 1500

# (groupe SHAP, colonne brute, découpage en tranches ou None)
EFFECTS = [
    ("loan_percent_income", "loan_percent_income", [0, .1, .2, .3, .4, 1.0]),
    ("loan_grade", "loan_grade", None),
    ("home_ownership", "person_home_ownership", None),
    ("loan_intent", "loan_intent", None),
    ("default_on_file", "cb_person_default_on_file", None),
    ("income", "person_income", [0, 25_000, 50_000, 75_000, 100_000, 10_000_000]),
    ("person_age", "person_age", [0, 25, 30, 40, 100]),
]


def main(model_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    cfg = load_config()
    target = cfg["target"]
    model_dir = Path(model_dir or ROOT / cfg["paths"]["models_dir"])
    out_dir = Path(out_dir or ROOT / "reports")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    pipe, _ = load_model(model_dir)
    processed = ROOT / cfg["paths"]["processed_dir"]
    test = pd.read_csv(processed / "test.csv")
    X = test.drop(columns=[target]).sample(min(N_SAMPLE, len(test)), random_state=cfg["random_state"])
    background = pd.read_csv(processed / "train.csv").drop(columns=[target]).sample(200, random_state=42)

    explainer = build_explainer(pipe, background)
    grouped = group_contributions_batch(shap_contributions_batch(pipe, explainer, X))

    imp = global_importance(grouped)
    imp.to_csv(out_dir / "global_importance.csv", index_label="groupe")

    effects = []
    for group, column, bins in EFFECTS:
        eff = effect_by_category(grouped, group, X[column], bins).reset_index()
        eff.columns = ["modalite", "shap_moyen", "n"]
        eff.insert(0, "variable", GROUP_LABELS[group])
        effects.append(eff)
    effects = pd.concat(effects, ignore_index=True)
    effects.to_csv(out_dir / "global_effects.csv", index=False)

    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    top = imp.head(10)[::-1]
    ax.barh(top["variable"], top["mean_abs_shap"], color="#4c72b0")
    ax.set_xlabel("Impact moyen sur la prédiction (|SHAP|, échelle log-odds)")
    ax.set_title("Quelles variables pèsent le plus dans le modèle ?")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "global_shap.png", dpi=150)

    print(imp.round(3).to_string())
    print("\nEffets par modalité (SHAP moyen > 0 : pousse vers le défaut) :")
    print(effects.to_string(index=False))
    print(f"\n✅ Résultats écrits dans {out_dir}")
    return imp


if __name__ == "__main__":
    main()
