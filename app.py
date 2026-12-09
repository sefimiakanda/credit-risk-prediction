"""Interface Gradio : risque de défaut de micro-crédit + explication SHAP.

Local :   uv run python app.py
Spaces :  Hugging Face exécute ce fichier (voir scripts/export_space.py)
"""
import logging
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from models.predict import RAW_FEATURES, load_model, predict_one
from utils.explain import (
    HOME_LABELS,
    INTENT_LABELS,
    build_explainer,
    contribution_figure,
    factors_markdown,
    group_contributions,
    shap_contributions,
    top_factors,
)

logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models" / os.getenv("MODEL_VERSION", "v1")

HOME_CHOICES = [(label, key) for key, label in HOME_LABELS.items()]
INTENT_CHOICES = [(label, key) for key, label in INTENT_LABELS.items()]
GRADE_CHOICES = list("ABCDEFG")
YES_NO = [("Non", "N"), ("Oui", "Y")]

# Ordre = ordre des entrées de l'interface :
# âge, revenu, logement, ancienneté, motif, note, montant, taux, défaut passé, historique
EXAMPLES = [
    # 1. Profil rassurant : propriétaire stable, petit prêt, bonne note
    [38, 85000, "OWN", 12, "VENTURE", "A", 6000, 7.5, "N", 12],
    # 2. Profil limite : prêt immobilier en cours, effort de ~28 % du revenu, note D
    [35, 50000, "MORTGAGE", 8, "HOMEIMPROVEMENT", "D", 14000, 15.5, "N", 8],
    # 3. Profil à risque : jeune locataire, effort > 50 %, défaut passé
    [22, 18000, "RENT", 1, "DEBTCONSOLIDATION", "E", 9500, 17.0, "Y", 2],
]

INTRO = """
# 💳 Risque de défaut de micro-crédit
Estime le **risque qu'un emprunteur ne rembourse pas son prêt** et **explique pourquoi**.
Choisis un exemple en bas de page ou saisis un profil, puis clique sur **Prédire**.
"""
DISCLAIMER = """
---
⚠️ **Outil pédagogique, pas une décision de crédit.** Modèle entraîné sur un jeu de données public de prêts
(proxy du micro-crédit). Le score est un **indicateur de classement du risque**, pas une probabilité exacte
(les classes ont été rééquilibrées à l'entraînement). Les explications SHAP décrivent le comportement du modèle,
pas une relation de cause à effet.
"""


# --------------------------------------------------------------------------- #
# Logique (sans Gradio, donc testable)
# --------------------------------------------------------------------------- #
def _num(x):
    """Entrée numérique facultative : None / '' / NaN -> None."""
    if x is None or (isinstance(x, str) and not x.strip()) or pd.isna(x):
        return None
    return float(x)


def build_record(age, income, home, emp_length, intent, grade, amount, rate, default_on_file, cred_hist) -> dict:
    """Valide la saisie et construit l'enregistrement brut attendu par le modèle."""
    income, amount = _num(income), _num(amount)
    if income is None or income <= 0:
        raise ValueError("Le revenu annuel doit être strictement positif.")
    if amount is None or amount <= 0:
        raise ValueError("Le montant du prêt doit être strictement positif.")
    emp, rate = _num(emp_length), _num(rate)
    if emp is not None and emp < 0:
        raise ValueError("L'ancienneté professionnelle ne peut pas être négative.")
    if rate is not None and not 0 < rate < 100:
        raise ValueError("Le taux d'intérêt doit être compris entre 0 et 100 %.")
    return {
        "person_age": int(age), "person_income": income, "person_home_ownership": home,
        "person_emp_length": emp, "loan_intent": intent, "loan_grade": grade,
        "loan_amnt": amount, "loan_int_rate": rate,
        "loan_percent_income": amount / income,           # calculé : l'utilisateur ne le saisit pas
        "cb_person_default_on_file": default_on_file, "cb_person_cred_hist_length": int(cred_hist),
    }


@lru_cache(maxsize=1)
def get_bundle():
    """(pipeline, seuil, explainer) chargés une seule fois."""
    pipe, threshold = load_model(MODEL_DIR)
    bg_path = MODEL_DIR / "background.csv"
    background = pd.read_csv(bg_path) if bg_path.exists() else None
    return pipe, threshold, build_explainer(pipe, background)


def analyse(age, income, home, emp_length, intent, grade, amount, rate, default_on_file, cred_hist, bundle=None) -> dict:
    pipe, threshold, explainer = bundle or get_bundle()
    record = build_record(age, income, home, emp_length, intent, grade, amount, rate, default_on_file, cred_hist)
    out = {"record": record, "result": predict_one(record, pipe, threshold),
           "grouped": None, "factors": [], "explanation_error": None}
    try:
        X = pd.DataFrame([{c: record[c] for c in RAW_FEATURES}])
        out["grouped"] = group_contributions(shap_contributions(pipe, explainer, X))
        out["factors"] = top_factors(out["grouped"], record, k=3)
    except Exception as exc:             # la prédiction reste affichée même si l'explication échoue
        logger.exception("Explication impossible")
        out["explanation_error"] = str(exc)
    return out


ICONS = {"Élevé": "🔴", "Modéré": "🟠", "Faible": "🟢"}


def summary_markdown(result: dict) -> str:
    icon = ICONS[result["risk_level"]]
    return (f"## {icon} {result['label']}\n"
            f"**Niveau de risque : {result['risk_level']}** — score {result['probability']:.0%} "
            f"(seuil de décision : {result['threshold']:.0%})")


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
def predict_ui(*inputs):
    import gradio as gr

    try:
        out = analyse(*inputs)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    r = out["result"]
    p = r["probability"]
    confidences = {"Défaut probable": p, "Remboursement probable": 1 - p}
    if out["grouped"] is None:
        return confidences, summary_markdown(r), f"_Explication indisponible : {out['explanation_error']}_", None
    explanation = ("**Les 3 facteurs qui ont le plus influencé cette prédiction :**\n\n"
                   + factors_markdown(out["factors"]))
    return confidences, summary_markdown(r), explanation, contribution_figure(out["grouped"], out["record"])


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Risque de défaut de micro-crédit") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 👤 Emprunteur")
                age = gr.Slider(18, 80, value=30, step=1, label="Âge")
                income = gr.Number(value=40000, minimum=1, label="Revenu annuel (USD)")
                home = gr.Dropdown(HOME_CHOICES, value="RENT", label="Situation de logement")
                emp = gr.Number(value=3, minimum=0, label="Ancienneté professionnelle (années) — vide si inconnue")
                cred = gr.Slider(2, 30, value=4, step=1, label="Historique de crédit (années)")
                default = gr.Radio(YES_NO, value="N", label="Défaut de paiement par le passé ?")
                gr.Markdown("### 💳 Prêt demandé")
                intent = gr.Dropdown(INTENT_CHOICES, value="PERSONAL", label="Motif du prêt")
                amount = gr.Slider(500, 35000, value=8000, step=500, label="Montant du prêt (USD)")
                grade = gr.Dropdown(GRADE_CHOICES, value="C", label="Note du prêt (A = meilleur, G = plus risqué)")
                rate = gr.Number(value=None, minimum=0, label="Taux d'intérêt (%) — vide si inconnu")
                button = gr.Button("Prédire", variant="primary")
            with gr.Column():
                gr.Markdown("### 🎯 Prédiction")
                label = gr.Label(num_top_classes=2, label="Confiance du modèle")
                summary = gr.Markdown()
                gr.Markdown("### 🔍 Explication (SHAP)")
                explanation = gr.Markdown()
                plot = gr.Plot(label="Contribution de chaque variable")

        inputs = [age, income, home, emp, intent, grade, amount, rate, default, cred]
        gr.Markdown("### 📋 Exemples prédéfinis\n"
                    "**1** profil rassurant · **2** profil limite · **3** profil à risque "
                    "(clique sur une ligne, puis sur *Prédire*)")
        gr.Examples(examples=EXAMPLES, inputs=inputs)
        button.click(predict_ui, inputs=inputs, outputs=[label, summary, explanation, plot])
        gr.Markdown(DISCLAIMER)
    return demo


demo = None
if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
