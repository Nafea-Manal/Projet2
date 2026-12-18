# Tâche 5 – Régression avec et sans projection ACP ; effets sur les cellules non modifiées

Fichier généré par `python code/regression_acp.py --analyse`. Tous les chiffres viennent de `resultats/regression_acp/<jeu>/resultats_bruts.csv`.

## 1. Exécutions prises en compte

| jeu | executions | graines | methodes | mecanismes | taux | k70 |
|---|---|---|---|---|---|---|
| D1 | 225 | 5 | 5 | 3 | 3 | 4 |
| D2 | 225 | 5 | 5 | 3 | 3 | 4 |
| D7 | 225 | 5 | 5 | 3 | 3 | 5 |

## 2. Régression avec et sans projection ACP

RMSE sur le test, en moyenne sur les mécanismes, les taux et les graines.

**Ridge**

| jeu | methode | Sans ACP | ACP (k = 2) | ACP (k = k70) |
|---|---|---|---|---|
| D1 | Données complètes | 0,730 | 0,824 | 0,788 |
| D1 | Médiane | 0,748 | 0,830 | 0,798 |
| D1 | kNN | 0,745 | 0,824 | 0,793 |
| D1 | missForest-like | 0,738 | 0,824 | 0,790 |
| D1 | ACP itér. | 0,748 | 0,828 | 0,798 |
| D1 | ACP itér. rég. | 0,742 | 0,825 | 0,790 |
| D2 | Données complètes | 10,822 | 16,239 | 13,496 |
| D2 | Médiane | 12,288 | 16,103 | 13,927 |
| D2 | kNN | 11,920 | 15,963 | 13,838 |
| D2 | missForest-like | 11,586 | 15,890 | 13,596 |
| D2 | ACP itér. | 12,237 | 16,258 | 14,147 |
| D2 | ACP itér. rég. | 11,845 | 16,013 | 13,663 |
| D7 | Données complètes | 18,216 | 26,290 | 24,092 |
| D7 | Médiane | 21,560 | 26,599 | 24,736 |
| D7 | kNN | 19,479 | 26,248 | 24,139 |
| D7 | missForest-like | 19,120 | 26,288 | 24,090 |
| D7 | ACP itér. | 20,446 | 26,391 | 24,439 |
| D7 | ACP itér. rég. | 19,429 | 26,310 | 24,148 |

**Forêt aléatoire**

| jeu | methode | Sans ACP | ACP (k = 2) | ACP (k = k70) |
|---|---|---|---|---|
| D1 | Données complètes | 0,680 | 0,849 | 0,743 |
| D1 | Médiane | 0,709 | 0,834 | 0,775 |
| D1 | kNN | 0,711 | 0,846 | 0,770 |
| D1 | missForest-like | 0,705 | 0,830 | 0,761 |
| D1 | ACP itér. | 0,711 | 0,832 | 0,769 |
| D1 | ACP itér. rég. | 0,707 | 0,828 | 0,763 |
| D2 | Données complètes | 5,234 | 14,474 | 10,086 |
| D2 | Médiane | 7,972 | 15,408 | 12,388 |
| D2 | kNN | 8,414 | 14,947 | 12,093 |
| D2 | missForest-like | 7,771 | 14,853 | 11,469 |
| D2 | ACP itér. | 8,249 | 15,680 | 12,585 |
| D2 | ACP itér. rég. | 7,930 | 15,053 | 11,738 |
| D7 | Données complètes | 13,691 | 21,395 | 17,529 |
| D7 | Médiane | 15,950 | 23,952 | 21,077 |
| D7 | kNN | 14,396 | 21,262 | 17,747 |
| D7 | missForest-like | 14,398 | 21,384 | 17,579 |
| D7 | ACP itér. | 15,212 | 22,536 | 18,881 |
| D7 | ACP itér. rég. | 15,096 | 22,431 | 18,770 |

Effet de la projection, situation par situation (une situation = une méthode, un mécanisme, un taux ; moyenne sur les graines). Un écart positif signifie que la projection **augmente** l'erreur.

- D1, ACP (k = 2) : Ridge, écart médian 11,7 %, erreur réduite dans 0 situations sur 45 ; Forêt, écart médian 17,6 %, erreur réduite dans 0 situations sur 45.
- D1, ACP (k = k70) : Ridge, écart médian 6,9 %, erreur réduite dans 0 situations sur 45 ; Forêt, écart médian 8,8 %, erreur réduite dans 0 situations sur 45.
- D2, ACP (k = 2) : Ridge, écart médian 36,9 %, erreur réduite dans 0 situations sur 45 ; Forêt, écart médian 90,5 %, erreur réduite dans 0 situations sur 45.
- D2, ACP (k = k70) : Ridge, écart médian 17,3 %, erreur réduite dans 0 situations sur 45 ; Forêt, écart médian 52,8 %, erreur réduite dans 0 situations sur 45.
- D7, ACP (k = 2) : Ridge, écart médian 35,0 %, erreur réduite dans 1 situations sur 45 ; Forêt, écart médian 49,8 %, erreur réduite dans 0 situations sur 45.
- D7, ACP (k = k70) : Ridge, écart médian 23,6 %, erreur réduite dans 1 situations sur 45 ; Forêt, écart médian 25,1 %, erreur réduite dans 0 situations sur 45.

## 3. Effets sur les cellules non modifiées

### 3.1 Effet direct sur les cellules observées

Écart maximal sur toutes les exécutions, en écarts types de la variable. Une cellule est comptée comme modifiée au-delà de 1,0e-09 écart type.

| méthode | écart max. (apprentissage) | écart max. (test) | % modifiées (apprentissage) | % modifiées (test) |
|---|---|---|---|---|
| Médiane | 0,0e+00 | 0,0e+00 | 0,00 | 0,00 |
| kNN | 3,3e-15 | 3,0e-15 | 0,00 | 0,00 |
| missForest-like | 0,0e+00 | 0,0e+00 | 0,00 | 0,00 |
| ACP itér. | 0,0e+00 | 0,0e+00 | 0,00 | 0,00 |
| ACP itér. rég. | 0,0e+00 | 0,0e+00 | 0,00 | 0,00 |

**Aucune méthode ne modifie les cellules observées** ; les écarts non nuls relèvent de l'arrondi numérique.

### 3.2 Effet indirect : repère statistique et ACP

Les mêmes lignes de test, dans leur version vraie, sont projetées sur l'ACP des vraies données puis sur celle des données imputées (après alignement par rotation). Le déplacement est rapporté à la norme moyenne des scores : 0 = aucun effet.

| jeu | méthode | taux | décalage des moyennes (en σ) | σ imputé / σ vrai | décalage des cellules observées standardisées | déplacement des scores ACP |
|---|---|---|---|---|---|---|
| D1 | ACP itér. | 30 % | 0,109 | 0,981 | 0,139 | 0,210 |
| D1 | ACP itér. rég. | 30 % | 0,056 | 0,923 | 0,093 | 0,125 |
| D1 | kNN | 30 % | 0,065 | 0,927 | 0,095 | 0,129 |
| D1 | Médiane | 30 % | 0,109 | 0,848 | 0,174 | 0,245 |
| D1 | missForest-like | 30 % | 0,045 | 0,936 | 0,070 | 0,099 |
| D2 | ACP itér. | 30 % | 0,152 | 1,046 | 0,169 | 0,319 |
| D2 | ACP itér. rég. | 30 % | 0,098 | 0,956 | 0,114 | 0,283 |
| D2 | kNN | 30 % | 0,099 | 0,946 | 0,115 | 0,304 |
| D2 | Médiane | 30 % | 0,145 | 0,844 | 0,216 | 0,338 |
| D2 | missForest-like | 30 % | 0,052 | 0,925 | 0,082 | 0,211 |
| D7 | ACP itér. | 30 % | 0,011 | 1,007 | 0,016 | 0,025 |
| D7 | ACP itér. rég. | 30 % | 0,010 | 0,996 | 0,013 | 0,021 |
| D7 | kNN | 30 % | 0,017 | 0,977 | 0,021 | 0,046 |
| D7 | Médiane | 30 % | 0,149 | 0,850 | 0,198 | 0,323 |
| D7 | missForest-like | 30 % | 0,013 | 0,977 | 0,020 | 0,036 |

### 3.3 Lignes de test peu ou très masquées

Hausse de la RMSE (%) par rapport au modèle des données complètes **sur les mêmes lignes**, sans ACP. « Peu » : nombre de cellules masquées au plus égal à la médiane ; « très » : au-dessus. Médiane des exécutions.

| jeu | méthode | Ridge, peu | Ridge, très | Forêt, peu | Forêt, très |
|---|---|---|---|---|---|
| D1 | ACP itér. | 0,8 | 3,1 | 1,8 | 7,0 |
| D1 | ACP itér. rég. | 0,4 | 2,1 | 1,3 | 6,4 |
| D1 | kNN | 0,3 | 2,6 | 1,4 | 5,9 |
| D1 | Médiane | 0,8 | 3,6 | 2,2 | 7,1 |
| D1 | missForest-like | 0,3 | 1,5 | 1,4 | 5,2 |
| D2 | ACP itér. | 4,6 | 22,0 | 24,2 | 104,7 |
| D2 | ACP itér. rég. | 1,3 | 13,3 | 20,3 | 88,1 |
| D2 | kNN | 3,4 | 15,2 | 26,4 | 110,9 |
| D2 | Médiane | 6,7 | 22,8 | 23,2 | 93,2 |
| D2 | missForest-like | 2,3 | 10,8 | 17,0 | 91,0 |
| D7 | ACP itér. | 4,1 | 8,3 | 5,6 | 9,7 |
| D7 | ACP itér. rég. | 3,9 | 7,8 | 6,0 | 10,2 |
| D7 | kNN | 4,9 | 8,6 | 1,8 | 4,4 |
| D7 | Médiane | 13,9 | 20,9 | 9,2 | 17,1 |
| D7 | missForest-like | 3,0 | 5,4 | 2,4 | 4,5 |

## 4. Cas d'échec

Situations les plus dégradées, extraites automatiquement (moyenne sur les graines). « Pire variable » : variable de test la moins bien imputée, sur la graine la plus défavorable.

- **Prédiction** – D1, kNN, MNAR à 30 % : RMSE en hausse de 9,5 % par rapport aux données complètes (médiane, même situation : 5,7 %). NRMSE test 1,03 (médiane : 1,00) ; 0,0 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `alcohol` (NRMSE 1,41, asymétrie 0,56).
- **Structure** – D1, ACP itér., MAR à 30 % : distance entre sous-espaces (k70) de 0,209 (médiane, même situation : 0,149). NRMSE test 1,83 (médiane : 0,98) ; 10,4 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `citric acid` (NRMSE 9,47, asymétrie 0,48).
- **Prédiction** – D2, kNN, MNAR à 30 % : RMSE en hausse de 82,5 % par rapport aux données complètes (médiane, même situation : 60,6 %). NRMSE test 1,21 (médiane : 1,18) ; 0,0 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `age_jours` (NRMSE 1,95, asymétrie 3,06).
- **Structure** – D2, ACP itér., MAR à 30 % : distance entre sous-espaces (k70) de 0,447 (médiane, même situation : 0,372). NRMSE test 2,07 (médiane : 1,08) ; 18,8 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `superplastifiant_kg_m3` (NRMSE 4,28, asymétrie 0,91).
- **Prédiction** – D7, ACP itér., MAR à 30 % : RMSE en hausse de 43,8 % par rapport aux données complètes (médiane, même situation : 31,4 %). NRMSE test 1,78 (médiane : 0,87) ; 6,8 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `wtd_range_ThermalConductivity` (NRMSE 9,24, asymétrie 1,49).
- **Structure** – D7, Médiane, MAR à 30 % : distance entre sous-espaces (k70) de 0,296 (médiane, même situation : 0,296). NRMSE test 0,87 (médiane : 0,87) ; 0,0 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `range_ThermalConductivity` (NRMSE 1,59, asymétrie -0,23).
- **Projection** – D2, missForest-like, MAR à 5 % : la projection à k70 augmente la RMSE de 56,7 % par rapport à la régression sans ACP. NRMSE test 0,46 (médiane : 1,06) ; 0,0 % des imputations hors de l'intervalle observé à l'apprentissage ; pire variable : `eau_kg_m3` (NRMSE 0,90, asymétrie 0,08).

## 5. Limites

- Les graines changent la partition et le masque, mais les jeux de test se recouvrent : les écarts types entre graines ne sont pas des intervalles de confiance.
- k70 est calculé sur les vraies valeurs d'apprentissage ; il serait inconnu en pratique (voir `k70_impute` dans les résultats bruts).
- `predire_cible` standardise ses entrées : les scores ACP ont tous la même variance avant Ridge.
- Les cas d'échec sont choisis parce qu'ils sont les pires observés : ils illustrent un risque, pas un comportement moyen.

## 6. Fichiers

- `regression_avec_sans_acp.csv`, `effets_cellules_non_modifiees.csv`, `cas_echec.csv`
- `rmse_avec_sans_acp.png`, `effets_non_modifies.png`, `cas_echec.png`
