# 💳 Prédiction du risque de défaut de micro-crédit

Projet de fin de sprint S2 : construire, comparer et déployer un modèle de machine learning sur un problème de prédiction pertinent pour le contexte africain.

**Démo en ligne** : `https://huggingface.co/spaces/<ton-user>/credit-risk-prediction` *(à compléter)*

---

## 1. Le problème

Les institutions de micro-crédit, notamment le crédit mobile, prêtent de petits montants à des emprunteurs qui ont souvent peu d'historique bancaire formel. Prêter à quelqu'un qui ne remboursera pas fragilise l'institution ; refuser à tort un bon emprunteur prive un ménage d'un financement utile.

**Objectif** : prédire si un emprunteur fera **défaut** (`loan_status = 1`) et **expliquer pourquoi**, afin d'aider un conseiller à décider, pas de décider à sa place.

> **Cadrage** : le jeu de données est un jeu public de prêts (Kaggle, « Credit Risk Dataset »), utilisé ici comme **proxy du micro-crédit**. Il n'est pas africain à l'origine ; les limites de ce transfert sont discutées en section 7.

## 2. Les données

| | |
|---|---|
| Observations | 32 581 prêts, 12 colonnes |
| Cible | `loan_status` : 1 = défaut (≈ 21,8 %), 0 = remboursé |
| Déséquilibre | environ 78 % / 22 % |
| Valeurs manquantes | `loan_int_rate` (3 116), `person_emp_length` (895) |
| Anomalies | 165 doublons, 7 valeurs aberrantes (âge de 144 ans, 123 ans d'ancienneté) |

Variables : âge, revenu, logement, ancienneté professionnelle, motif du prêt, note du prêt (A à G), montant, taux d'intérêt, taux d'effort (montant / revenu), défaut passé, ancienneté de l'historique de crédit.

**Ce que l'exploration a montré** (`notebooks/01_eda.ipynb`) :
- le défaut passe de **10 % (note A) à 98 % (note G)** ;
- au-delà de **30 % du revenu** consacré au prêt, le défaut passe de 22 % à 69 % ;
- les locataires font environ 4 fois plus défaut que les propriétaires ;
- un défaut passé double presque le risque (38 % contre 18 %).

## 3. Méthode

1. **Nettoyage** : suppression des doublons et des valeurs incohérentes → **32 409 lignes**.
2. **Split stratifié 70 / 15 / 15** : 22 686 en entraînement, 4 861 en validation, 4 862 en test, avec le même taux de défaut (21,9 %) dans les trois.
3. **Prétraitement appris sur l'entraînement uniquement** (aucune fuite de données), dans un pipeline scikit-learn :
   - taux d'intérêt manquant → médiane **par note de prêt** ;
   - ancienneté manquante → médiane + indicateur (l'absence est un signal : 31 % de défauts contre 22 %) ;
   - revenu → `log1p` ; note → ordinal A=0 … G=6 ; autres catégories → one-hot ;
   - variable créée : `interest_burden` = taux d'effort × taux d'intérêt.
4. **Déséquilibre** : `class_weight` / `scale_pos_weight` plutôt que SMOTE (même effet, sans observations synthétiques ni risque de fuite en validation croisée).
5. **Trois modèles comparés** :
   - **Régression logistique** (baseline) ;
   - **Random Forest** avec `GridSearchCV` (scoring ROC-AUC, 5-fold) ;
   - **XGBoost** avec early stopping sur la validation.
6. **Rigueur** : le seuil de décision et le meilleur modèle sont choisis sur la **validation** ; le **test** n'est utilisé qu'une fois.

## 4. Résultats

> À remplir avec `models/v1/metrics.json` et `models/v1/test_metrics.json`.

| Modèle | AUC validation | AUC CV 5-fold [IC 95 %] | Recall | Précision | F1 |
|---|---|---|---|---|---|
| Régression logistique | __ | __ | __ | __ | __ |
| Random Forest | __ | __ | __ | __ | __ |
| XGBoost | __ | __ | __ | __ | __ |

**Meilleur modèle** : __ — **AUC sur le test** : __ (seuil de décision : __)

### Ablation : que vaut le modèle sans les variables attribuées par le prêteur ?

`loan_grade` et `loan_int_rate` sont attribués par le prêteur : ils résument déjà son évaluation du risque. Un gradient boosting scikit-learn, mesuré sur la validation, donne :

| Variables retirées | AUC |
|---|---|
| Aucune | 0,947 |
| `loan_grade` seul | 0,939 |
| `loan_grade` + taux d'intérêt | 0,899 |

Le modèle conserve donc un signal solide à partir du seul profil de l'emprunteur, ce qui est encourageant pour un contexte sans note de crédit préexistante.

## 5. Interprétabilité

L'interface affiche, pour chaque prédiction, les **3 variables qui ont le plus influencé le résultat** (valeurs SHAP). Les variables corrélées sont regroupées par concept : la note et le taux d'intérêt, ou le taux d'effort et sa version pondérée par le taux. Lues séparément, elles recevaient des signes opposés trompeurs.

> Rapport d'interprétabilité (ce que dit le modèle sur le problème africain) : [`reports/interpretability_report.md`](reports/interpretability_report.md). Les explications globales se génèrent avec `scripts/global_explain.py`.

## 6. Installation et utilisation

Prérequis : [uv](https://docs.astral.sh/uv/) et Git. **Aucune commande `make` n'est nécessaire.**

```bash
git clone <url-du-depot>
cd credit-risk-prediction
uv sync                                   # installe les dépendances
```

Place le jeu de données dans `data/raw/credit_risk_dataset.csv`, puis, depuis la racine :

| Étape | Commande |
|---|---|
| Préparer les données | `uv run python -m utils.preprocessing` |
| Lancer les tests | `uv run pytest -v` |
| Entraîner les 3 modèles | `uv run python -m models.train_model` |
| Évaluer sur le test | `uv run python -m models.evaluate` |
| Lancer l'interface | `uv run python app.py` (puis ouvrir http://127.0.0.1:7860) |
| Explications globales (rapport) | `uv run python scripts/global_explain.py` |
| Préparer le déploiement | `uv run python scripts/export_space.py` |
| Conteneur Docker | `docker build -t credit-risk-app .` puis `docker run -p 7860:7860 credit-risk-app` |

Les notebooks (`notebooks/`) s'ouvrent avec `uv run jupyter lab` et s'exécutent dans l'ordre : `01_eda`, `02_training`, `03_evaluation`.

Si `make` est installé, les mêmes commandes sont disponibles sous forme de raccourcis (`make data`, `make train`, `make test`, `make app`…).

### Déploiement sur Hugging Face Spaces

`export_space.py` génère un dossier autonome `space/` (application, modèle, `requirements.txt`, `README.md` de configuration). Son contenu est ensuite envoyé vers un Space Gradio, soit par l'interface web (*Files → Upload files*), soit avec Git.

> Le modèle est un fichier pickle : le Space doit utiliser les **mêmes versions** de scikit-learn, pandas et XGBoost que l'entraînement. Régénère `requirements.txt` après tout `uv add` :
> `uv export --no-dev --no-hashes --no-emit-project -o requirements.txt`

## 7. Limites et précautions

- **Outil pédagogique, pas une décision de crédit.**
- **Transfert vers l'Afrique** : revenus formels, bureau de crédit et propriété immobilière sont rares chez les emprunteurs de micro-crédit mobile. En pratique, ces variables seraient remplacées par des données d'usage de mobile money, absentes de ce jeu de données.
- **Variables du prêteur** : la note et le taux résument déjà l'évaluation du prêteur ; l'ablation de la section 4 mesure ce qui reste sans elles.
- **Probabilités** : le rééquilibrage des classes gonfle les scores. Ils servent à **classer** le risque, pas à l'estimer exactement (voir la courbe de calibration dans `03_evaluation.ipynb`).
- **Équité** : l'âge est une variable sensible. Les explications SHAP décrivent le comportement du modèle, **pas une causalité**.

## 8. Structure du projet

```
credit-risk-prediction/
├── app.py                    # Interface Gradio (prédiction + explication SHAP)
├── config.yaml               # Paramètres : chemins, split, grilles d'hyperparamètres
├── pyproject.toml, uv.lock   # Dépendances
├── requirements.txt          # Dépendances exportées (utilisé par Hugging Face)
├── data/
│   ├── raw/                  # Données brutes (jamais modifiées)
│   ├── interim/              # Données nettoyées
│   └── processed/            # train.csv, val.csv, test.csv
├── notebooks/
│   ├── 01_eda.ipynb          # Analyse exploratoire
│   ├── 02_training.ipynb     # Entraînement et comparaison des 3 modèles
│   └── 03_evaluation.ipynb   # Test final, calibration, erreurs, ablation
├── models/
│   ├── train_model.py        # Entraînement des 3 modèles
│   ├── evaluate.py           # Évaluation finale sur le test
│   ├── predict.py            # Inférence
│   └── v1/                   # Artefacts : *.joblib, metrics.json
├── utils/
│   ├── preprocessing.py      # Nettoyage, split, pipeline de prétraitement
│   ├── feature_engineering.py
│   ├── metrics.py            # Métriques, IC à 95 %, graphiques
│   └── explain.py            # Explications SHAP regroupées par variable
├── scripts/                  # export_space.py, global_explain.py, train.sh, evaluate.sh
├── tests/                    # 25 tests unitaires
├── reports/                  # Rapport d'interprétabilité + figures + tableaux SHAP
├── logs/                     # Historique des entraînements
├── Dockerfile, .dockerignore # Conteneurisation de l'application
└── .github/workflows/ci.yml  # CI : ruff + pytest à chaque push
```

## 9. Reproductibilité

Graine aléatoire fixée (`random_state: 42` dans `config.yaml`), dépendances verrouillées (`uv.lock`), prétraitement appris uniquement sur l'entraînement et sauvegardé avec le modèle.
