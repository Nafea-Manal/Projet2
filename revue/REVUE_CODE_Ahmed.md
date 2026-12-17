# Revue de code – Ahmed

Relecteur : Ahmed Yassine Metkoul. Date : 17 décembre 2026. Version du dépôt relue (commit) : ced7f7b

Consigne : réponds avec tes mots, sans recopier le code. Une ligne par point suffit. Les points non compris
sont aussi utiles que les erreurs trouvées. Ne modifie pas le code : écris tes remarques ici.

## 1. code/run_experiences.py

1. En quelques phrases : que fait ce script, étape par étape ?
Il charge un jeu de données (avec sous-échantillonnage par groupes si `--max-lignes` est fixé), enregistre les paramètres et versions dans `journal_traitements.json`, puis calcule d'abord la référence `donnees_completes` (Ridge et forêt aléatoire sans masquage). Ensuite, pour chaque combinaison (méthode, mécanisme, taux, graine), il sépare train/test, masque des cellules, règle les hyperparamètres sur le train, impute le train (transductif) puis le test (inductif), calcule les erreurs, la déformation de structure, les distances entre sous-espaces ACP et la prédiction de la cible, et sauvegarde au fur et à mesure dans `resultats_bruts.csv`.

2. Pourquoi la séparation apprentissage / test est-elle faite avant le masquage et l'imputation ?
Pour éviter toute fuite de données (*data leakage*) : les statistiques d'imputation, la standardisation, les hyperparamètres et les axes ACP doivent être estimés uniquement sur l'apprentissage, sans jamais voir les individus du test.

3. Pourquoi sépare-t-on par groupes (GroupShuffleSplit) ? Qu'est-ce qui pourrait arriver sans cela ?
Parce que D1 et D2 contiennent des lignes en double exact et D7 contient plusieurs observations d'un même matériau. Sans séparation par groupes, des individus identiques ou quasi identiques se retrouveraient à la fois en apprentissage et en test, ce qui surestimerait artificiellement les performances.

4. Les mêmes masques sont-ils utilisés pour toutes les méthodes ? Où le vois-tu dans le code ?
Oui : dans `une_execution` (lignes 82–86), la partition `separer(groupes, seed)` et les masques `m_tr` (`seed + 1000`) et `m_te` (`seed + 2000`) ne dépendent que du mécanisme, du taux et de la graine, et jamais de la méthode.

5. Quels hyperparamètres sont réglés, sur quelles données, et lesquels ne le sont pas ?
Sur le train seul (via 5 % de cellules observées masquées en plus) : `k` pour `knn` et `ncp` pour `acp_iterative` / `acp_iterative_reg`. Pour la prédiction aval (`predire_cible`), `alpha` de Ridge (par validation croisée interne) et `min_samples_leaf` de la forêt aléatoire (sur 20 % du train). En revanche, `median` n'a pas d'hyperparamètre, et `missforest_like` garde des valeurs fixes (`n_arbres`, `max_iter=5`, `min_samples_leaf=1`).

6. Points que tu ne comprends pas ou qui te semblent risqués :
Dans `predire_cible` (lignes 55–58), la validation de `min_samples_leaf` utilise une permutation aléatoire simple de 20 % du train au lieu de `GroupShuffleSplit`, ce qui peut laisser des doublons entre le sous-train et la validation. Par ailleurs, les warnings sont globalement désactivés (ligne 40).

## 2. code/outils_imputation.py

1. Mécanismes de masquage : décris en une phrase MCAR, MAR et MNAR tels qu'ils sont codés. Les taux réels sont-ils proches des taux visés ?
En MCAR, chaque cellule est masquée indépendamment avec probabilité `taux` ; en MAR, la probabilité par ligne augmente via une sigmoïde avec la valeur standardisée d'une variable pilote observée et est recalibrée par `p / (p - 1)` ; en MNAR, la probabilité de chaque cellule augmente via une sigmoïde quand sa propre valeur standardisée est faible (`-1.5 * Z`), puis est recalibrée par colonne. Oui, les taux réels restent proches des taux visés (et sont sauvegardés dans le CSV).

2. Dans MAR, la variable pilote est-elle toujours observée ? Comment le vérifies-tu ?
Oui : la ligne 50 (`m[:, j] = False`) force toutes les cellules de la colonne pilote `j` à rester non masquées.

3. ACP itérative : à quoi sert la régularisation ? Quelle ligne l'applique ?
Elle réduit l'effet du bruit (surapprentissage sur les axes retenus quand il y a beaucoup de valeurs manquantes ou peu d'observations) en rétrécissant les valeurs singulières selon le bruit résiduel `sigma2`. Elle est appliquée dans `_svd_reduite` à la ligne 93 (`d_ret_reg = np.maximum(d_ret ** 2 - sigma2, 0.0) / np.maximum(d_ret, 1e-12)`).

4. Imputation du test pour l'ACP (méthode transform) : explique l'idée. Les valeurs vraies du test sont-elles utilisées ? (réponse attendue : non, justifie)
Non, les valeurs vraies manquantes du test ne sont jamais utilisées : `transform` (lignes 122–144) réutilise uniquement `mu_`, `sd_`, `V_`, `lam_` et `sigma2_` appris sur le train, puis estime le score latent `t` de chaque ligne du test uniquement à partir de ses colonnes observées (`obs = ~miss`) pour prédire ses colonnes manquantes.

5. NRMSE : par quoi l'erreur est-elle divisée, et sur quelles cellules est-elle calculée ?
Dans `erreur_cellules_masquees` (lignes 245–252), l'erreur sur chaque variable est divisée par l'écart-type de cette variable sur les vraies données (`X_vrai.std(axis=0)`), et le calcul ne porte que sur les cellules artificiellement masquées (`[masque]`).

6. Distance entre sous-espaces : pourquoi compare-t-on des sous-espaces plutôt que des axes ?
Parce qu'un axe principal n'est défini qu'au signe près ($\pm v$) et que deux axes ayant des valeurs propres proches peuvent permuter ou tourner dans le même plan ; comparer des sous-espaces via les angles principaux et la distance entre projecteurs élimine cette ambiguïté.

7. Points que tu ne comprends pas ou qui te semblent risqués :
Dans `choisir_k` (ligne 208), une nouvelle graine est tirée à chaque valeur candidate de `k`, contrairement à `choisir_ncp` (lignes 216–218) qui fige la graine avant la boucle : les différents `k` ne sont donc pas testés sur le même masque de validation. De plus, dans `_erreur_validation` (ligne 202), l'écart-type est estimé sur `X_obs` (qui peut être biaisé en MNAR).

## 3. code/sensibilite.py

1. Que mesure chacune des trois parties (k, ncp, correlation) ?
`k` mesure si le classement des méthodes selon `dist_projecteurs` change avec la dimension $k$ ($1 \dots k_{\max}$) du sous-espace comparé ; `ncp` mesure l'impact du nombre de dimensions fixé `ncp` sur `nrmse_test`, `corr_frobenius` et `dist_proj_k70` pour l'ACP itérative ; `correlation` compare les 5 méthodes à taille égale (10 variables sur D7) entre un sous-ensemble faiblement corrélé et un fortement corrélé.

2. Dans la partie « correlation », comment les variables « à corrélations faibles » et « fortes » sont-elles choisies ? Ce choix est-il raisonnable ?
Par un algorithme glouton (`sous_ensemble`, lignes 72–82) sur les corrélations absolues : il choisit la variable de corrélation moyenne minimale (ou maximale), puis ajoute une à une celle qui minimise (ou maximise) la corrélation moyenne avec les variables déjà sélectionnées. C'est un choix raisonnable et reproductible (sur D7 il produit deux groupes bien contrastés), même s'il ne garantit pas l'optimum global.

3. Le résultat peut-il dépendre du sous-échantillon de 2 000 lignes ?
Oui, les corrélations estimées, la sélection des 10 variables et `k70` peuvent varier légèrement selon les 2 000 lignes tirées, même si le tirage par groupes est rendu reproductible par `GRAINE_ECHANTILLON = 12345`.

4. Points que tu ne comprends pas ou qui te semblent risqués :
Dans `partie_k`, `partie_ncp` et `partie_correlation`, `nrmse_test` est évaluée sur le jeu test (inductif), mais `corr_frobenius` et `dist_projecteurs` sont calculées sur `Xtr` (transductif). Aussi, le mode `--rapide` utilise un taux de 30 % ici contre 15 % dans `run_experiences.py`.

## 4. Bilan

* Erreurs ou bugs probables (avec fichier et ligne) :
  - `code/outils_imputation.py`, ligne 208 (`choisir_k`) : `rng.integers(1 << 31)` est appelé dans la boucle, ce qui change le masque de validation pour chaque `k` candidat (à corriger comme dans `choisir_ncp` lignes 216–218).
* Choix méthodologiques que tu discuterais :
  - `MissForestLike` (`code/outils_imputation.py`, l. 178–186) n'a aucun hyperparamètre réglé sur validation (`max_iter=5`, `n_arbres` fixe), contrairement à `knn` et `acp_iterative`, ce qui donne un budget de réglage différent entre méthodes.
  - `predire_cible` (`code/run_experiences.py`, l. 55–58) devrait idéalement utiliser `GroupShuffleSplit` au lieu d'une permutation simple pour la validation interne de la forêt aléatoire.
* Ce qui est clair et bien fait :
  - Le protocole est très rigoureux : aucune modification des fichiers originaux, séparation par groupes avant tout traitement, mêmes masques/graines entre méthodes, journal complet des traitements et évaluation multi-critères (erreur cellule par cellule + structure + sous-espaces + prédiction).
* Questions à poser au professeur :
  - Faut-il harmoniser le budget de réglage des hyperparamètres pour `missforest_like` (par exemple régler `max_depth` ou `min_samples_leaf` sur validation) ou le garder avec les paramètres par défaut ?
  - Dans l'étude de sensibilité, faut-il aussi rapporter la déformation des corrélations et des sous-espaces sur le jeu de test (inductif) en plus du train ?