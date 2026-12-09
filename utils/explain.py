"""Explications SHAP lisibles : contributions regroupées par variable d'origine.

Les modèles travaillent sur 21 colonnes encodées (one-hot, features dérivées...).
Pour un humain, on regroupe : `person_home_ownership_RENT` + `_OWN` + ... -> « Situation
de logement », `person_emp_length` + `emp_length_missing` -> « Ancienneté », etc.
La somme des contributions est conservée (propriété d'additivité de SHAP).
Les variables corrélées sont fusionnées par concept (voir `_DIRECT`) : 10 groupes au final.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Libellés affichés (source unique, aussi utilisés par l'interface)
HOME_LABELS = {"RENT": "Locataire", "OWN": "Propriétaire", "MORTGAGE": "Prêt immobilier en cours", "OTHER": "Autre"}
INTENT_LABELS = {
    "PERSONAL": "Personnel", "EDUCATION": "Études", "MEDICAL": "Frais médicaux",
    "VENTURE": "Création d'activité", "HOMEIMPROVEMENT": "Amélioration de l'habitat",
    "DEBTCONSOLIDATION": "Regroupement de dettes",
}
GROUP_LABELS = {
    "loan_percent_income": "Taux d'effort (prêt / revenu)",
    "loan_grade": "Note et taux d'intérêt du prêt",
    "income": "Revenu annuel",
    "home_ownership": "Situation de logement",
    "loan_intent": "Motif du prêt",
    "default_on_file": "Défaut de paiement passé",
    "cred_hist": "Historique de crédit",
    "emp_length": "Ancienneté professionnelle",
    "person_age": "Âge",
    "loan_amnt": "Montant du prêt",
}
_DIRECT = {
    "person_age": "person_age", "person_emp_length": "emp_length", "emp_length_missing": "emp_length",
    "loan_amnt": "loan_amnt",
    # Regroupement par concept : ces variables sont fortement corrélées (la note détermine
    # presque le taux ; interest_burden = effort × taux). Les lire séparément donnerait des
    # signes opposés trompeurs (colinéarité) ; leur somme est l'effet net, plus fiable.
    "loan_percent_income": "loan_percent_income", "interest_burden": "loan_percent_income",
    "loan_grade": "loan_grade", "loan_int_rate": "loan_grade",
    "cb_person_cred_hist_length": "cred_hist", "log_income": "income",
    "cb_person_default_on_file": "default_on_file",
}


def feature_group(column: str) -> str:
    """Variable d'origine (lisible) d'une colonne encodée."""
    if column.startswith("person_home_ownership_"):
        return "home_ownership"
    if column.startswith("loan_intent_"):
        return "loan_intent"
    return _DIRECT[column]


def group_contributions(contribs: pd.Series) -> pd.Series:
    """Somme les contributions par variable d'origine, triées par |impact| décroissant."""
    grouped = contribs.groupby(feature_group).sum()
    return grouped.reindex(grouped.abs().sort_values(ascending=False).index)


def format_value(group: str, record: dict) -> str:
    """Valeur saisie, formatée pour l'affichage (gère les valeurs non renseignées)."""
    def missing(k):
        return k not in record or record[k] is None or pd.isna(record[k])

    if group == "loan_percent_income":
        return f"{record['loan_percent_income']:.0%}"
    if group == "loan_grade":
        grade = str(record["loan_grade"])
        return grade if missing("loan_int_rate") else f"{grade}, {record['loan_int_rate']:.1f} %"
    if group == "income":
        return f"{record['person_income']:,.0f}".replace(",", " ")
    if group == "home_ownership":
        return HOME_LABELS.get(record["person_home_ownership"], record["person_home_ownership"])
    if group == "loan_intent":
        return INTENT_LABELS.get(record["loan_intent"], record["loan_intent"])
    if group == "default_on_file":
        return "oui" if record["cb_person_default_on_file"] == "Y" else "non"
    if group == "cred_hist":
        return f"{record['cb_person_cred_hist_length']} ans"
    if group == "emp_length":
        return "non renseignée" if missing("person_emp_length") else f"{record['person_emp_length']:g} ans"
    if group == "person_age":
        return f"{record['person_age']} ans"
    if group == "loan_amnt":
        return f"{record['loan_amnt']:,.0f}".replace(",", " ")
    return "?"


def top_factors(grouped: pd.Series, record: dict, k: int = 3) -> list[dict]:
    """Les k variables qui ont le plus influencé CETTE prédiction."""
    factors = []
    for group, value in grouped.head(k).items():
        factors.append({
            "group": group, "label": GROUP_LABELS[group], "value": format_value(group, record),
            "contribution": float(value), "increases_risk": bool(value > 0),
        })
    return factors


def factors_markdown(factors: list[dict]) -> str:
    lines = []
    for f in factors:
        icon, verb = ("🔺", "augmente le risque") if f["increases_risk"] else ("🟢", "réduit le risque")
        lines.append(f"- {icon} **{f['label']}** ({f['value']}) : {verb}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Calcul des valeurs SHAP
# --------------------------------------------------------------------------- #
def build_explainer(pipe, background_raw: pd.DataFrame | None = None):
    """TreeExplainer pour RF/XGBoost, LinearExplainer pour la régression logistique.
    Retourne None si SHAP est indisponible (repli : contributions natives XGBoost)."""
    model = pipe.named_steps["model"]
    try:
        import shap

        if hasattr(model, "coef_"):
            if background_raw is None:
                raise ValueError("un jeu de référence (background) est requis pour un modèle linéaire")
            return shap.LinearExplainer(model, pipe.named_steps["preprocessor"].transform(background_raw))
        return shap.TreeExplainer(model)
    except Exception as exc:
        logger.warning("Explainer SHAP indisponible (%s) ; repli sur les contributions natives si possible.", exc)
        return None


def _positive_class(values) -> np.ndarray:
    """Normalise les sorties SHAP (liste par classe / tableau 3D / tableau 2D) vers (n, features)."""
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def _xgboost_native(model, X_t: pd.DataFrame) -> np.ndarray:
    """Valeurs TreeSHAP exactes calculées par XGBoost lui-même (sans la librairie shap)."""
    import xgboost as xgb

    contribs = model.get_booster().predict(xgb.DMatrix(X_t), pred_contribs=True)
    return contribs[:, :-1]          # dernière colonne = biais


def shap_contributions_batch(pipe, explainer, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Contributions SHAP (log-odds) de chaque colonne encodée, une ligne par observation."""
    model = pipe.named_steps["model"]
    X_t = pipe.named_steps["preprocessor"].transform(X_raw)
    values = None
    if explainer is not None:
        try:
            values = explainer.shap_values(X_t)
        except Exception as exc:
            logger.warning("shap_values a échoué (%s)", exc)
    if values is None:
        if not hasattr(model, "get_booster"):
            raise RuntimeError("Explication indisponible pour ce modèle.")
        values = _xgboost_native(model, X_t)
    return pd.DataFrame(_positive_class(values), columns=X_t.columns, index=X_raw.index)


def shap_contributions(pipe, explainer, X_raw: pd.DataFrame) -> pd.Series:
    """Contributions SHAP pour UNE ligne (la première de X_raw)."""
    return shap_contributions_batch(pipe, explainer, X_raw.iloc[:1]).iloc[0]


def group_contributions_batch(contribs: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les colonnes encodées par variable d'origine (une colonne par groupe)."""
    return contribs.T.groupby(feature_group).sum().T


def global_importance(grouped: pd.DataFrame) -> pd.DataFrame:
    """Importance globale : |SHAP| moyen par variable, part relative et libellé."""
    imp = grouped.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({
        "variable": [GROUP_LABELS[g] for g in imp.index],
        "mean_abs_shap": imp.values,
        "share_pct": imp.values / imp.sum() * 100,
    }, index=imp.index)


def effect_by_category(grouped: pd.DataFrame, group: str, values: pd.Series, bins=None) -> pd.DataFrame:
    """SHAP moyen d'une variable selon ses modalités (ou ses tranches si `bins` est donné).

    > 0 : la modalité pousse en moyenne vers le défaut ; < 0 : elle rassure.
    """
    key = pd.cut(values, bins=bins) if bins is not None else values
    out = grouped[group].groupby(key, observed=True).agg(shap_moyen="mean", n="size")
    return out.round(3)


# --------------------------------------------------------------------------- #
# Graphique
# --------------------------------------------------------------------------- #
def contribution_figure(grouped: pd.Series, record: dict, top: int = 8):
    """Barres horizontales : rouge = pousse vers le défaut, vert = rassure."""
    from matplotlib.figure import (
        Figure,  # pas de pyplot : pas d'état global côté serveur
    )

    s = grouped.head(top)[::-1]
    labels = [f"{GROUP_LABELS[g]} = {format_value(g, record)}" for g in s.index]
    fig = Figure(figsize=(7.5, 4.2))
    ax = fig.subplots()
    ax.barh(labels, s.values, color=["#d62728" if v > 0 else "#2ca02c" for v in s.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Contribution SHAP (échelle log-odds) : ← réduit le risque | augmente le risque →")
    ax.set_title("Pourquoi cette prédiction ?")
    fig.tight_layout()
    return fig
