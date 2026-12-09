"""Métriques d'évaluation, intervalles de confiance et graphiques."""
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def best_f1_threshold(y_true, proba) -> float:
    """Seuil de décision qui maximise le F1 de la classe 'défaut'."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def evaluate_binary(y_true, proba, threshold: float = 0.5) -> dict:
    """Métriques de classification binaire à un seuil donné (+ AUC indépendantes du seuil)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def confidence_interval(scores, confidence: float = 0.95) -> tuple[float, float, float]:
    """Moyenne et IC (loi de Student) d'une série de scores de validation croisée."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    mean = scores.mean()
    half = stats.sem(scores) * stats.t.ppf((1 + confidence) / 2, n - 1)
    return float(mean), float(mean - half), float(mean + half)


def cross_val_ci(estimator, X, y, cv: int = 5, seed: int = 42,
                 scoring=("roc_auc", "f1", "recall", "precision")) -> dict:
    """Validation croisée stratifiée k-fold : moyenne + IC à 95 % pour chaque métrique."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    res = cross_validate(estimator, X, y, cv=skf, scoring=list(scoring))
    out = {}
    for m in scoring:
        mean, lo, hi = confidence_interval(res[f"test_{m}"])
        out[m] = {"mean": mean, "ci95": [lo, hi], "folds": [float(s) for s in res[f"test_{m}"]]}
    return out


def format_ci(entry: dict, digits: int = 3) -> str:
    """'0.931 [0.924, 0.938]' à partir d'une entrée de cross_val_ci."""
    lo, hi = entry["ci95"]
    return f"{entry['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# --------------------------------------------------------------------------- #
# Graphiques (import matplotlib à la demande)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(ax, y_true, pred, title: str = "Matrice de confusion"):
    import seaborn as sns

    cm = confusion_matrix(y_true, pred)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.1f} %)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Remboursé", "Défaut"], yticklabels=["Remboursé", "Défaut"])
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(title)
    return ax


def plot_roc(ax, curves: dict, title: str = "Courbe ROC"):
    """curves = {'nom du modèle': (y_true, proba)}"""
    for label, (y_true, proba) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], "--", c="grey", lw=1)
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs (recall)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8)
    return ax


def plot_top_features(ax, importance, title: str = "Top 10 variables", top: int = 10):
    """importance = pd.Series triée décroissante (index = noms de variables)."""
    import seaborn as sns

    s = importance.head(top)[::-1]
    sns.barplot(x=s.values, y=s.index, ax=ax, color="#4c72b0")
    ax.set_title(title); ax.set_xlabel("Importance"); ax.set_ylabel("")
    return ax
