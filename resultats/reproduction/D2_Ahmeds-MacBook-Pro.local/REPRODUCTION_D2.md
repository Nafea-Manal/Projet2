# Reproduction des résultats de D2

* Exécuté par : ahmedyassine sur Ahmeds-MacBook-Pro.local le 2026-12-17 12:04
* Python 3.15.0, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, Darwin 27.2.0
* Durée du calcul : 2.8 minutes
* Exécutions comparées avec resultats/experiences/D2_Concrete_Strength/resultats_bruts.csv : **230**
* Exécutions identiques (tous les indicateurs à moins de 1e-06) : **1 sur 230**
* Plus grand écart observé, tous indicateurs confondus : **47.8** (angle_max_k4)

## Indicateurs ayant les plus grands écarts

| Indicateur | Écart maximal |
|---|---|
| angle_max_k4 | 47.8 |
| angle_max_k2 | 20.2 |
| hyper_k | 15 |
| angle_moyen_k2 | 12.3 |
| angle_moyen_k4 | 12.2 |
| rf_min_samples_leaf | 4 |
| rf_rmse | 0.65 |
| ridge_rmse | 0.532 |

## Résultat par méthode

| Méthode | Exécutions identiques | Écart maximal de NRMSE (test) |
|---|---|---|
| acp_iterative | 0 sur 45 | 9.12e-12 |
| acp_iterative_reg | 0 sur 45 | 5.77e-15 |
| donnees_completes | 0 sur 5 | 0 |
| knn | 0 sur 45 | 0.157 |
| median | 1 sur 45 | 0 |
| missforest_like | 0 sur 45 | 0.141 |

## Conclusion

Des écarts existent : les relever ci-dessus, indiquer les versions des bibliothèques de chaque ordinateur et en discuter dans la revue croisée.
