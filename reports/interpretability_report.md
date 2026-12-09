# Rapport d'interprétabilité : que dit le modèle sur le risque de défaut de micro-crédit ?

> **Mode d'emploi de cette trame.** Les passages marqués ✏️ dépendent de **tes** résultats : remplace-les en lisant la source indiquée. Les chiffres déjà écrits ont été mesurés sur le jeu de données (EDA, ablation). Supprime ces consignes avant de rendre le rapport.
>
> Sources à ouvrir : `models/v1/metrics.json`, `models/v1/test_metrics.json`, `reports/global_importance.csv`, `reports/global_effects.csv`, `reports/figures/global_shap.png`, notebooks `02_training` et `03_evaluation`.
> Pour générer les fichiers globaux : `uv run python scripts/global_explain.py`.

---

## 1. Résumé

✏️ *3 à 5 phrases : le problème, le meilleur modèle, sa performance sur le test, la conclusion principale sur ce que le modèle a appris, et la principale limite.*

Trame : « Ce projet prédit le risque de défaut de remboursement d'un prêt à partir du profil de l'emprunteur. Le meilleur modèle est **\_\_** (AUC test = **\_\_**). Il s'appuie surtout sur **\_\_, \_\_ et \_\_**, ce qui est cohérent avec la pratique du crédit. Il reste limité par **\_\_**. »

## 2. Le problème et son contexte africain

Les institutions de micro-crédit, notamment le crédit mobile, prêtent de petits montants à des emprunteurs souvent sans historique bancaire formel. Deux erreurs coûtent cher : prêter à quelqu'un qui ne remboursera pas (perte pour l'institution) et refuser à tort un bon emprunteur (exclusion financière d'un ménage).

Le jeu de données est un jeu public de prêts, utilisé comme **proxy**. Il n'est pas africain à l'origine (voir section 7).

## 3. Données et choix de variables

- 32 581 prêts, 12 colonnes ; 21,8 % de défauts. Après nettoyage (165 doublons, 7 valeurs aberrantes) : 32 409 lignes.
- Découpage stratifié 70 / 15 / 15 (22 686 / 4 861 / 4 862). Prétraitement appris sur l'entraînement uniquement.
- Imputation du taux d'intérêt par médiane **par note de prêt** (le taux dépend presque entièrement de la note) ; indicateur d'ancienneté manquante (31 % de défauts contre 22 %).

## 4. Performance

✏️ *Recopie depuis `metrics.json` (validation et validation croisée) et `test_metrics.json` (test).*

| Modèle | AUC validation | AUC CV 5-fold [IC 95 %] | Recall | Précision | F1 |
|---|---|---|---|---|---|
| Régression logistique | ✏️ | ✏️ | ✏️ | ✏️ | ✏️ |
| Random Forest | ✏️ | ✏️ | ✏️ | ✏️ | ✏️ |
| XGBoost | ✏️ | ✏️ | ✏️ | ✏️ | ✏️ |

**Test final** (une seule évaluation) : AUC = ✏️, recall = ✏️, précision = ✏️.

✏️ *Commente en 3 points :*
1. *Les intervalles de confiance se chevauchent-ils ? Si oui, la différence entre deux modèles n'est pas démontrée.*
2. *L'écart validation / test est-il faible ? (sinon : sur-ajustement du seuil ou du choix de modèle).*
3. *Que signifie le seuil retenu en pratique : combien de défauts laissés passer, combien de bons clients refusés ?*

## 5. Ce que le modèle a appris

### 5.1 Variables les plus influentes (global)

✏️ *Insère `reports/figures/global_shap.png` et recopie le haut de `global_importance.csv`.*

Les variables corrélées sont regroupées par concept : la note et le taux d'intérêt d'un côté, le taux d'effort et sa version pondérée par le taux de l'autre. Lues séparément, elles recevaient des signes opposés trompeurs (colinéarité).

✏️ *Classe les 5 premières variables et vérifie leur cohérence avec l'EDA ci-dessous.*

### 5.2 Sens des effets (`global_effects.csv`)

Un SHAP moyen **positif** signifie que la modalité pousse vers le défaut ; **négatif**, qu'elle rassure.

| Ce que l'exploration des données avait montré | Le modèle l'a-t-il retrouvé ? |
|---|---|
| Défaut de 10 % (note A) à 98 % (note G) | ✏️ |
| Au-delà de 30 % de taux d'effort, le défaut passe de 22 % à 69 % | ✏️ *(regarde les tranches 0,2-0,3 puis 0,3-0,4)* |
| Les locataires font ≈ 4 fois plus défaut que les propriétaires | ✏️ |
| Un défaut passé : 38 % de défauts contre 18 % | ✏️ *(attention : l'effet peut être absorbé par la note de prêt, qui l'incorpore déjà)* |
| Revenu élevé associé à moins de défauts | ✏️ |

⚠️ *Si un effet va à l'encontre du bon sens (ex. un défaut passé qui « rassure »), ne le cache pas : explique-le (variable corrélée à une autre qui porte déjà l'information, peu d'observations dans la modalité, limite du modèle).*

### 5.3 Trois cas concrets (interface)

✏️ *Passe les 3 exemples de l'interface et note, pour chacun, le score, le niveau de risque et les 3 facteurs principaux affichés.*

| Cas | Score / niveau | Facteurs principaux |
|---|---|---|
| 1. Profil rassurant | ✏️ | ✏️ |
| 2. Profil limite | ✏️ | ✏️ |
| 3. Profil à risque | ✏️ | ✏️ |

## 6. Ce que le modèle apprend *sans* l'évaluation du prêteur

`loan_grade` et `loan_int_rate` sont **attribués par le prêteur** : ils résument déjà son évaluation du risque. Un gradient boosting scikit-learn, mesuré sur la validation, donne :

| Variables retirées | AUC |
|---|---|
| Aucune | 0,947 |
| `loan_grade` seul | 0,939 |
| `loan_grade` + taux d'intérêt | 0,899 |

Le signal reste solide (AUC ≈ 0,90) à partir du seul profil de l'emprunteur : taux d'effort, revenu, logement, motif. C'est le scénario le plus proche du micro-crédit africain, où il n'existe souvent pas de note préexistante.

✏️ *Compare avec l'ablation de `03_evaluation.ipynb` si tu l'as relancée, et conclus : la performance affichée vient-elle surtout de l'évaluation déjà faite par le prêteur, ou du profil de l'emprunteur ?*

## 7. Limites et précautions

- **Transfert vers l'Afrique.** Revenus formels, bureau de crédit et propriété immobilière sont rares chez les emprunteurs de micro-crédit mobile. En pratique, on les remplacerait par des données d'usage de mobile money (fréquence et régularité des transactions, solde moyen, historique de recharges), absentes ici. Le modèle n'a pas été validé sur une population africaine : ses performances ne s'y transposent pas automatiquement.
- **Probabilités.** Le rééquilibrage des classes gonfle les scores : ils servent à **classer** le risque, pas à l'estimer exactement. ✏️ *Appuie-toi sur la courbe de calibration de `03_evaluation.ipynb`.*
- **Corrélation, pas causalité.** SHAP décrit le comportement du modèle. Qu'un facteur « augmente le risque » ne prouve pas qu'agir sur lui réduirait le défaut.
- **Équité.** L'âge est une variable sensible. ✏️ *Son importance globale est-elle faible ? (voir `global_importance.csv`). Vérifie aussi que le logement et le revenu ne servent pas de proxys d'une discrimination indirecte.*
- **Erreurs résiduelles.** ✏️ *Reprends l'analyse d'erreurs du notebook 03 : quels défauts sont manqués (recall par note de prêt) et pourquoi ils sont intrinsèquement difficiles à prévoir.*

## 8. Recommandations

✏️ *3 à 4 recommandations concrètes pour un prêteur, justifiées par les sections 5 et 6.*

Pistes à adapter selon tes résultats :
1. **Plafonner le taux d'effort** (montant / revenu) : c'est le levier le plus actionnable.
2. **Ne jamais utiliser le score seul** : il aide un conseiller à prioriser, la décision reste humaine.
3. **Collecter des variables adaptées au contexte** (données mobile money) avant tout déploiement réel.
4. **Surveiller le modèle dans le temps** (dérive des données) et vérifier régulièrement l'équité entre groupes.

## 9. Reproductibilité

Graine fixée (`random_state: 42`), dépendances verrouillées (`uv.lock`), prétraitement appris sur l'entraînement uniquement et sauvegardé avec le modèle. Commandes dans le `README.md`.
