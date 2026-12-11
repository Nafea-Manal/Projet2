# Projet 01 – Imputation des valeurs manquantes et préservation de la structure multivariée

Master SDIA-S9, AU 2026-2027. Ce dépôt contient les données, le code, les résultats et le rapport.

## Organisation

```
Donnees/        jeux D1, D2, D7 (fichiers originaux en lecture seule + PROVENANCE.json)
Articles/       R01, R02, R03
code/
  donnees.py              chargement et audit des jeux (ne modifie jamais les originaux)
  outils_imputation.py    masquage MCAR/MAR/MNAR, 5 méthodes d'imputation, indicateurs
  run_experiences.py      lance les expériences d'un jeu
  analyse_resultats.py    agrège les résultats et compare les critères de sélection
  01_eda_reference.py     ACP de référence de D1 (existant)
resultats/
  experiences/<jeu>/      resultats_bruts.csv + journal_traitements.json
  analyse/                tableaux et figures
rapport/        rapport Word
```

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt
```

## Utilisation (depuis la racine du dépôt)

```
python code/donnees.py                              # audit des 3 jeux
python code/run_experiences.py --jeu D1 --rapide    # test de bon fonctionnement (~1 min)
python code/run_experiences.py --jeu D1             # D1 complet : 5 méthodes x 3 mécanismes x 3 taux x 5 graines
python code/run_experiences.py --jeu D2
python code/run_experiences.py --jeu D7 --max-lignes 3000 --n-arbres 30
python code/analyse_resultats.py
```

* Si un calcul est interrompu : relancer la même commande avec `--reprendre`.
* D7 est volumineux (21 263 lignes, 81 variables) : `--max-lignes` en prend un sous-échantillon par groupes
  entiers (mêmes matériaux ensemble) ; la graine du tirage est fixée et notée dans le journal.
* Ordres de grandeur sur un seul cœur : D2 quelques minutes, D1 environ 40 minutes, D7 plus d'une heure
  (la méthode `missforest_like` est la plus lente). Pour aller plus vite : `--methodes median knn acp_iterative_reg`.

## Méthodes comparées

| Nom dans le code | Méthode |
|---|---|
| `median` | médiane par variable |
| `knn` | k plus proches voisins sur variables standardisées, k ∈ {3, 5, 10, 20} choisi sur validation |
| `missforest_like` | imputation itérative par forêts aléatoires (principe de missForest ; implémentation scikit-learn) |
| `acp_iterative` | ACP itérative non régularisée (Kiers, 1997), nombre de dimensions choisi sur validation |
| `acp_iterative_reg` | ACP itérative régularisée (Josse et Husson, 2016), nombre de dimensions choisi sur validation |

## Protocole

1. Séparation apprentissage (75 %) / test (25 %) **avant** tout traitement, par groupes : les doublons exacts
   (D1 : 1 179 lignes en double, D2 : 25) et, pour D7, les lignes d'un même matériau ne sont jamais séparés.
2. Masquage de 5 %, 15 % et 30 % des cellules : MCAR ; MAR (dépend de `alcohol` pour D1, `age_jours` pour D2) ; MNAR
   (les valeurs faibles disparaissent plus souvent). Mêmes partitions, masques et graines pour toutes les méthodes.
3. Hyperparamètres d'imputation réglés sur l'apprentissage seul (5 % de cellules observées supplémentaires cachées).
4. Apprentissage imputé de façon transductive ; test imputé avec les paramètres appris sur l'apprentissage (inductif).
5. Indicateurs : NRMSE/NMAE sur les cellules masquées ; écart de corrélation (Frobenius) et de variance ;
   angles principaux et distance entre projecteurs (k = 2 et k expliquant 70 % de la variance) ; MAE/RMSE de la cible
   (Ridge et forêt aléatoire, réglés sur validation) sur le test. Une ligne `donnees_completes` donne le plafond de prédiction.

## À savoir

* La cible (`quality`, `resistance_MPa`, `critical_temp`) n'est jamais utilisée dans l'ACP ni dans l'imputation.
* Les graines vont de 0 à 4 par défaut (5 graines, minimum du cahier des charges).
* Le journal de chaque exécution est dans `resultats/experiences/<jeu>/journal_traitements.json`
  (empreintes SHA-256 des fichiers sources, audit, paramètres, versions).
