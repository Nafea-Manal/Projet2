# Revue critique bibliographique – partie apprentissage automatique (Tâche 4)

Auteur : Ahmed Yassine Metkoul. Relectrice : Manal. Projet 01 – Imputation des valeurs manquantes et préservation de la structure multivariée.

**Objet.** Ce document contient quatre fiches critiques (missForest, kNN, régression Ridge, forêts aléatoires) qui suivent les huit rubriques du cahier des charges, puis le tableau comparatif au format de la section 3.4 du rapport et la liste de références.

**Sources.** Chaque affirmation est rattachée à une source, signalée ainsi :

| Marque | Source |
|---|---|
| [R03] | `Articles/R03.pdf` (Stekhoven et Bühlmann, version *Advance Access* 2011) |
| [HK70] | Hoerl et Kennard (1970), texte intégral de l'article (PDF de la revue, hors dépôt) |
| [T01] | Troyanskaya et al. (2001), texte intégral de l'article (PDF de la revue, hors dépôt) |
| [B01] | Breiman (2001), version rapport technique de l'auteur (UC Berkeley, janvier 2001), recoupée avec la lecture du PDF par Ahmed |
| [Code] | `code/outils_imputation.py`, `code/run_experiences.py`, `code/donnees.py` |
| [Résultats] | `resultats/experiences/<jeu>/resultats_bruts.csv` et `journal_traitements.json` |
| [Rapport] | `rapport/Rapport_Projet_01_Complet apres acp.docx` |
| [DOI] | métadonnées confirmées par Crossref, DataCite ou le site de la revue |
| *Notre interprétation* | lecture ou rapprochement proposé par le binôme, qui ne figure pas dans l'article |

---

## Fiche 1 – R03 : missForest (Stekhoven et Bühlmann, 2012)

**1. Référence complète et question traitée**
Stekhoven, D. J. et Bühlmann, P. (2012). MissForest – non-parametric missing value imputation for mixed-type data. *Bioinformatics*, 28(1), 112–118. doi:10.1093/bioinformatics/btr597 [DOI ; mise en ligne le 28 octobre 2011].
Question : comment imputer des données qui mêlent variables continues et catégorielles, sans spécifier de modèle paramétrique, tout en captant interactions et relations non linéaires ? [R03, résumé et §1]

**2. Hypothèses de la méthode**
- *Ce qui n'est pas imposé.* Aucun modèle paramétrique ni modèle joint explicite. MICE, au contraire, suppose l'existence d'une loi multivariée dont dérivent les lois conditionnelles [R03, §1, §3].
- *Ce sur quoi la méthode repose.* L'absence de modèle paramétrique ne signifie pas absence d'hypothèse. La méthode suppose que chaque variable est prévisible à partir des autres, et que les relations apprises par une forêt sur les lignes observées valent aussi pour les lignes où la variable manque (Algorithme 1) [R03, §2].
- *Mécanisme.* Il n'est pas posé comme hypothèse dans le texte. Seul MCAR est simulé [R03, §3].

**3. Unité d'analyse / de détection**
- La cellule manquante. Pour chaque variable $X_s$, prise par nombre croissant de valeurs manquantes, une forêt est entraînée sur $y^{(s)}_{obs} \sim x^{(s)}_{obs}$, puis appliquée à $x^{(s)}_{mis}$ [R03, §2].
- L'erreur est agrégée par type de variable [R03, §2].
- L'imputation est transductive : elle complète un tableau donné. Le texte ne prévoit pas d'imputer de nouvelles lignes avec des forêts déjà ajustées.

**4. Données utilisées dans l'article** [R03, §4]
- *Continues* : Isoprenoid (n = 118, p = 39), Parkinson (195 × 22), Musk (476 × 166), Insulin (110 × 12 626).
- *Catégorielles* : SPECT (267 × 22), Promoter (106 séquences de 57 bases), Lymphography (148 × 19).
- *Mixtes* : Musk avec sa réponse, Gaucher (40 × 590), GFOP (595 × 18), Children's Hospital (55 × 124 : 48 continues, 76 catégorielles).
- *Protocole général* : valeurs supprimées en MCAR à 10, 20 et 30 %, sur 50 simulations indépendantes [R03, §3].
- *Particularités de protocole.*
  - **Insulin.** Seulement 10 simulations au lieu de 50, à cause du temps de calcul. Pas de résultat MissPALasso, la dimension rendant le calcul infaisable. Environ 2 h par imputation missForest sur un ordinateur de bureau [R03, §4.1].
  - **Children's Hospital.** Les motifs de valeurs manquantes ont été tirés jusqu'à obtenir 50 simulations exploitables par MICE, donc plus de 50 tirages au total. Les variables presque dépendantes ont été retirées après chaque masquage, 7 en moyenne. En raison de ces manipulations, les auteurs ne donnent pas de test de significativité sur ce jeu [R03, §4.3].

**5. Indicateurs d'évaluation**
- *NRMSE* [R03, §2] : $\text{NRMSE}=\sqrt{\text{mean}\big((X^{true}-X^{imp})^2\big)/\text{var}(X^{true})}$, d'après Oba et al. (2003).
  - La MSE est divisée par la variance **sous la racine**, ce qui revient à diviser la RMSE par l'écart type.
  - La moyenne et la variance portent sur **l'ensemble des valeurs manquantes continues**, toutes variables confondues.
  - Une valeur proche de 0 indique une bonne imputation, une valeur proche de 1 une mauvaise.
- *PFC* (proportion d'erreurs de classement) pour les variables catégorielles [R03, §2].
- Test de Wilcoxon apparié de chaque méthode contre missForest [R03, §3].
- Comparaison entre l'erreur vraie et l'estimation OOB (Figure 4) [R03, §4.4].
- Temps de calcul (Tableau 1) et effet de ntree et mtry sur GFOP (Tableau 2) [R03, §4.5].

**6. Code / implémentation disponible**
- Package R `missForest` sur le CRAN [R03, résumé].
- Notre projet n'utilise pas ce package. Il en reprend le principe avec `IterativeImputer` et `RandomForestRegressor` de scikit-learn (classe `MissForestLike`) [Code ; Rapport §5.3].

**7. Limites de l'article**
- *Mécanismes.* MCAR seulement, de 10 à 30 % [R03, §3].
- *Structure multivariée / ACP.* Évaluation cellule par cellule (NRMSE, PFC). Ni les corrélations, ni les variances, ni le sous-espace principal du tableau imputé ne sont examinés.
- *Imputation simple ou incertitude.*
  - Les auteurs disent que la forêt « constitue intrinsèquement un schéma d'imputation multiple » [R03, résumé], mais la méthode renvoie une seule valeur par cellule.
  - L'erreur OOB est une estimation globale par type de variable, qualifiée de « contrôle informel de fiabilité » [R03, §5]. Les estimations OOB tendent à sous-estimer l'erreur quand le taux de valeurs manquantes augmente sur les données catégorielles [R03, §4.4].
- *Résultats non uniformément favorables.* Selon les auteurs :
  - MissPALasso fait légèrement mieux que missForest sur les données d'expression génique [R03, §4.1]. Les symboles # de la Figure 1 vont dans ce sens pour Isoprenoid.
  - Pour Insulin, la Figure 1 porte aussi des symboles #, qui signalent une erreur moyenne de KNNimpute inférieure à celle de missForest. C'est notre lecture du graphique : le texte ne commente pas ce cas.
  - Sur GFOP, KNNimpute a une NRMSE légèrement plus faible que missForest, mais commet deux fois plus d'erreurs sur les variables catégorielles [R03, §4.3].
- *Coût.*
  - missForest est environ 10 fois plus lent que kNN validé sur données continues (avec K ∈ {1, …, 15}) et environ 5 fois sur données catégorielles [R03, §4.1, §4.2].
  - Il reste plus rapide que MICE et MissPALasso [R03, §4.5, Tableau 1].
  - Le temps est à peu près linéaire en nombre d'arbres [R03, §4.5].
- *Réglage.* La méthode n'exige **aucun réglage préalable** : les auteurs l'utilisent avec des valeurs par défaut, 100 arbres et mtry = ⌊√p⌋ [R03, §1, §4.5]. Elle possède pourtant deux **hyperparamètres**, ntree et mtry. Sur GFOP, ntree influence nettement l'erreur, alors que mtry a un effet limité, sauf mtry = 1 [R03, Tableau 2].
- *Concurrents.* MICE est utilisé comme imputation simple, alors que les auteurs reconnaissent qu'il n'est « pas principalement conçu » pour cela [R03, §3].

**8. Ce que notre projet reprend, modifie ou met à l'épreuve**

Le tableau distingue la méthode originale de notre implémentation, vérifiée dans le code et les journaux d'exécution.

| Propriété | missForest original [R03] | `MissForestLike` (notre projet) [Code ; Résultats] |
|---|---|---|
| Logiciel | Package R `missForest` | `IterativeImputer` + `RandomForestRegressor` (scikit-learn) |
| Initialisation | Moyenne (ou autre méthode) | Moyenne (`initial_strategy="mean"`) |
| Ordre des variables | Nombre croissant de valeurs manquantes | Idem (`imputation_order="ascending"`) |
| Nombre d'arbres | 100 | 50 sur D1 et D2 ; 20 sur D7 (`n_arbres_missforest_like` dans les journaux) |
| mtry | ⌊√p⌋ | `max_features="sqrt"` ; `min_samples_leaf=1` |
| Arrêt | Première augmentation de la différence Δ entre deux itérations | Tolérance de scikit-learn (`tol=1e-3`), au plus 5 itérations |
| Estimation OOB de l'erreur | Oui | Non |
| Types de variables | Continues, catégorielles, mixtes | Continues uniquement |
| Nouvelles lignes (test) | Non prévu (transductif) | Imputation inductive avec les forêts apprises sur l'apprentissage (`transform`) |
| Réglage | Aucun (valeurs par défaut) | Aucun (non réglé, Rapport Tableau 4) |

- *NRMSE non comparable.* Notre NRMSE vaut $\sqrt{\frac{1}{|M|}\sum_{(i,j)\in M}\big((\hat x_{ij}-x_{ij})/s_j\big)^2}$, où $M$ est l'ensemble des cellules masquées et $s_j$ l'écart type (ddof = 0) de la variable $j$ calculé sur **toutes** les valeurs vraies de l'ensemble évalué (`erreur_cellules_masquees`) [Code]. R03 normalise globalement, par la variance des seules valeurs manquantes. Les ordres de grandeur ne sont donc pas directement comparables.
- *Mis à l'épreuve.* On ajoute MAR et MNAR, et l'on mesure la déformation des corrélations et des variances, la distance entre sous-espaces principaux et l'utilité prédictive (sur D1 et D2 seulement). On teste ainsi empiriquement la mise en garde de Josse et Husson (2016) contre une ACP faite sur un tableau complété par forêts [Rapport §3.2, §3.5].
- *Nos résultats.* NRMSE moyenne du test (45 exécutions par méthode) : 0,633 sur D1, 0,619 sur D2, 0,268 sur D7. C'est la plus faible des cinq méthodes sur chacun des trois jeux [Résultats ; Rapport Tableau 5].
- *Point à discuter (notre interprétation).* Une forêt prédit des moyennes de valeurs observées, donc elle ne sort pas de l'intervalle vu à l'apprentissage. Sous notre MNAR, où les faibles valeurs disparaissent plus souvent, on peut s'attendre à des imputations tirées vers le haut. C'est à vérifier dans nos résultats par mécanisme.

---

## Fiche 2 – kNN imputation / KNNimpute (Troyanskaya et al., 2001)

**1. Référence complète et question traitée**
Troyanskaya, O., Cantor, M., Sherlock, G., Brown, P., Hastie, T., Tibshirani, R., Botstein, D. et Altman, R. B. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics*, 17(6), 520–525. doi:10.1093/bioinformatics/17.6.520 [DOI].
Question : les puces à ADN produisent des matrices gènes (lignes) × conditions (colonnes) incomplètes, alors que la classification hiérarchique, les k-moyennes ou l'ACP/SVD exigent des matrices complètes. Remplacer par 0 ou par la moyenne de ligne ignore les corrélations entre gènes. Quelle méthode d'estimation choisir ? [T01]

**2. Hypothèses de la méthode** [T01]
- *KNNimpute.* Une valeur manquante du gène A dans une expérience est estimée par la moyenne, pondérée par la similarité, des K gènes les plus proches de A sur les autres expériences, parmi ceux dont la valeur est présente dans cette expérience. Après comparaison avec la corrélation de Pearson et la minimisation de variance, les auteurs retiennent la distance euclidienne ; la transformation logarithmique des données semble réduire suffisamment l'effet des valeurs extrêmes. L'hypothèse est une structure **locale** : des gènes aux profils proches ont des valeurs proches.
- *SVDimpute.* Initialisation par la moyenne de ligne, extraction des k principaux « eigengenes » par SVD, régression de chaque gène sur ces eigengenes, et itération de type EM jusqu'à un changement total inférieur à 0,01. L'hypothèse est une structure **globale de faible rang**.
- *Échelle.* L'article ne mentionne pas de standardisation des variables. R03 juge cela acceptable pour des profils d'expression à échelles voisines, mais pas pour des variables d'échelles différentes [R03, §3].

**3. Unité d'analyse / de détection**
- La cellule (gène × condition). Les voisins sont des **gènes**, c'est-à-dire des lignes [T01].
- Dans notre projet, les voisins sont aussi des lignes : des **individus**, comparés sur variables standardisées [Code : `KNNStandardise`].

**4. Données utilisées dans l'article** [T01]
- Trois jeux réels de levure *S. cerevisiae* : deux séries temporelles (Spellman et al., 1998 ; DeRisi et al., 1997), dont l'une est moins bruitée que l'autre, et un sous-ensemble non temporel de Gasch et al. (2000).
- Les lignes et colonnes qui contenaient déjà des manquants ont été retirées pour obtenir des matrices complètes. Entre 1 % et 20 % des valeurs ont ensuite été supprimées au hasard, ce qui correspond à un mécanisme MCAR (le terme est de nous).

**5. Indicateurs d'évaluation** [T01]
- Erreur RMS normalisée : RMS de l'écart entre matrice imputée et matrice originale, divisée par la **moyenne globale** des valeurs du jeu complet.
- Sensibilité aux paramètres (K, nombre d'eigengenes, nombre de colonnes) et temps de calcul.
- *Notre interprétation.* Trois normalisations différentes de l'erreur RMS coexistent. Troyanskaya divise par la moyenne globale, R03 par l'écart type des valeurs manquantes, notre projet par l'écart type de chaque variable. Les valeurs ne sont pas comparables d'un article à l'autre.

**6. Code / implémentation disponible**
- Logiciel C++ diffusé à l'époque sur le site Stanford des auteurs [T01]. L'adresse indiquée dans le résumé ne répondait plus lors de notre vérification (décembre 2026).
- Notre projet utilise `KNNImputer` de scikit-learn (Pedregosa et al., 2011), avec `weights="distance"`, dans une enveloppe qui standardise avant d'imputer et revient à l'échelle d'origine après (`KNNStandardise`) [Code].
- *Distance.*
  - T01 utilise la distance euclidienne classique, calculée sur les expériences autres que celle à imputer.
  - `KNNImputer` utilise par défaut la distance `nan_euclidean` : $d(x,y)=\sqrt{w\cdot\sum_{j\in O}(x_j-y_j)^2}$, où $O$ est l'ensemble des coordonnées observées dans les deux lignes et $w$ le nombre total de coordonnées divisé par $|O|$ (documentation de scikit-learn).
  - Les coordonnées manquantes ne sont donc pas pré-imputées : la distance est extrapolée à partir des coordonnées communes.

**7. Limites de l'article**
- *Résultats rapportés* [T01] :
  - KNNimpute est plus robuste que SVDimpute au type de données et au taux de manquants. Il est meilleur sur les données bruitées ou non temporelles.
  - **SVDimpute fait mieux que KNNimpute sur la série temporelle peu bruitée**, à condition de choisir le bon nombre d'eigengenes (Figure 6).
  - KNNimpute est relativement peu sensible à K entre 10 et 20 (Figure 1, série temporelle bruitée). L'erreur augmente pour des K plus petits ou plus grands. Il reste précis dès 6 colonnes et est déconseillé sous 4.
  - SVDimpute n'a pas pu être appliqué à moins de 8 colonnes. Il est très sensible au nombre d'eigengenes (optimum vers 20 %).
  - Les deux dépassent la moyenne de ligne et le remplissage par 0.
  - Ces constats valent pour des données d'expression de levure. **Rien ne garantit** qu'ils se transposent à nos jeux, dont les variables ont des unités hétérogènes. Les auteurs notent eux-mêmes que le K optimal dépend probablement de la taille moyenne des groupes de gènes.
- *Mécanismes.* Suppression au hasard uniquement (1–20 %). Ni MAR ni MNAR ne sont simulés, alors que les auteurs signalent que des valeurs peuvent aussi manquer de façon systématique [T01].
- *Structure multivariée / ACP.* Évaluation cellule par cellule, sans mesure de la préservation des corrélations ou de l'ACP, ni de l'effet sur une prédiction en aval [T01].
- *Imputation simple.* Une valeur par cellule, sans quantification de l'incertitude. Les auteurs recommandent de signaler les valeurs estimées et d'évaluer leur effet sur les conclusions [T01].
- *Échelle et valeurs extrêmes.* La distance euclidienne est souvent sensible aux valeurs extrêmes [T01] et dépend de l'échelle des variables, ce qui conduit R03 à standardiser [R03, §3].
- *Coût.* KNNimpute est en O(m²n), SVDimpute en O(n²mi). Le temps de 3,23 min pour une matrice 6 153 × 14 à 10 % de manquants a été mesuré sur un Pentium III à 500 MHz [T01] : c'est un ordre de grandeur historique, pas une référence pour du matériel actuel.

**8. Ce que notre projet reprend, modifie ou met à l'épreuve**
- *Repris.* Moyenne pondérée par la distance, et choix de K parmi plusieurs candidats [Code].
- *Modifié* [Code : `KNNStandardise`, `choisir_k`, `_erreur_validation`] :
  - standardisation avant imputation, comme R03 et contrairement à T01, nos variables ayant des unités différentes ;
  - distance `nan_euclidean` sans pré-imputation ;
  - K choisi dans {3, 5, 10, 20} en masquant 5 % des cellules observées de l'apprentissage, avec une erreur normalisée par l'écart type de chaque variable ;
  - imputation inductive du test à partir des lignes de l'apprentissage.
- *Nos résultats.*
  - Le K retenu varie selon les jeux. Sur D1, la borne haute de la grille (K = 20) est choisie dans 30 exécutions sur 45, ce qui suggère d'élargir la grille. Sur D7, K = 5 ou K = 3 est choisi dans 43 exécutions sur 45. [Résultats]
  - Ces choix ne mesurent pas la sensibilité de l'erreur à K et ne permettent donc ni de confirmer ni d'infirmer le constat de T01. De plus, dans `choisir_k`, chaque candidat est évalué sur un masque de validation différent : une partie de la variation vient du tirage du masque [Code].
  - La NRMSE moyenne passe de 0,275 (apprentissage) à 0,371 (test) sur D7 [Résultats ; Rapport §6].
- *Lien avec la partie ACP (notre interprétation).* SVDimpute est très proche de l'ACP itérative non régularisée de notre projet (Kiers, 1997 ; Josse et Husson, 2016). Sa sensibilité au nombre de composantes et ses performances moindres sur données bruitées, rapportées par T01, sont cohérentes avec le sur-ajustement que la version régularisée cherche à corriger.
- *Mis à l'épreuve.* On teste MAR et MNAR, que T01 n'aborde pas, et l'on vérifie si le lissage par moyenne de K voisins réduit les variances et affaiblit les corrélations.

---

## Fiche 3 – Régression Ridge (Hoerl et Kennard, 1970)

**1. Référence complète et question traitée**
Hoerl, A. E. et Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. doi:10.1080/00401706.1970.10488634 [DOI].
Question [HK70] :
- Le modèle est $Y = X\beta + \varepsilon$, avec $X$ de taille $n\times p$ et de rang $p$.
- Quand les prédicteurs ne sont pas orthogonaux, $X^\top X$ a de petites valeurs propres $\lambda_i$.
- L'estimateur des moindres carrés $\hat\beta=(X^\top X)^{-1}X^\top Y$ reste sans biais, mais sa variance totale $\sigma^2\sum_i 1/\lambda_i$ devient très grande.
- Les coefficients estimés sont alors trop grands en valeur absolue, parfois de signe erroné.

**2. Hypothèses de la méthode** [HK70]
- *Modèle linéaire.* $E[\varepsilon]=0$ et $\text{Var}(\varepsilon)=\sigma^2 I_n$ (erreurs centrées, homoscédastiques, non corrélées). $X$ est complète, de rang plein. Le modèle est linéaire en $\beta$ : les prédicteurs peuvent être des fonctions connues des facteurs (§0).
- *Estimateur.* $\hat\beta^*(k)=(X^\top X+kI_p)^{-1}X^\top Y$ avec $k\ge 0$. Une forme généralisée utilise $K=\text{diag}(k_i)$.
- *Interprétation sous contrainte.* Minimisation de la somme des carrés résiduels sous la contrainte $\lVert\beta\rVert^2\le R^2$.
- *Interprétation bayésienne (§6).* L'article présente chaque estimateur ridge comme une moyenne a posteriori sous un a priori gaussien centré sur $\beta$. Précisément, $\hat\beta^*(k)$ est la moyenne a posteriori de $\beta$ si l'on suppose **en plus** des erreurs gaussiennes, $\varepsilon\sim\mathcal N(0,\sigma^2 I)$, et un a priori gaussien centré, $\beta\sim\mathcal N(0,(\sigma^2/k)I)$. Les seules hypothèses $E[\varepsilon]=0$ et $\text{Var}(\varepsilon)=\sigma^2I$ ne suffisent pas pour cette lecture.
- *Échelle.* Sauf mention contraire, l'article met $X^\top X$ sous forme de matrice de corrélation (§1). Notre pipeline `StandardScaler` puis `RidgeCV` joue le même rôle [Code]. *Notre interprétation* : après `StandardScaler`, $X^\top X$ vaut $n$ fois la matrice de corrélation, donc $\alpha = n\,k$. Notre grille de $\alpha$ ne se compare pas directement à l'intervalle $k\in[0,1]$ de l'article.

**3. Unité d'analyse / de détection**
- Le vecteur de coefficients, et l'individu, à qui l'on attribue une prédiction.
- Dans notre projet, Ridge **n'impute pas** : c'est un modèle de prédiction **en aval**, entraîné sur l'apprentissage imputé et évalué sur le test imputé (`predire_cible`) [Code].

**4. Données utilisées dans l'article**
- **Aucun jeu de données n'est analysé** : l'article est théorique. La Figure 1 montre seulement, de façon qualitative, la variance, le biais au carré et leur somme en fonction de $k$ [HK70, §4].
- Pour l'étude détaillée de deux problèmes non orthogonaux, les auteurs renvoient à leur article compagnon, « Ridge Regression. Applications to non-orthogonal problems » (*Technometrics*, 1970), que nous n'avons pas lu [HK70, §3, réf. 12].

**5. Indicateurs d'évaluation** [HK70]
- *Erreur quadratique moyenne de l'estimateur* : $E[L_1^2(k)]=\gamma_1(k)+\gamma_2(k)$.
  - $\gamma_1(k)=\sigma^2\sum_i\lambda_i/(\lambda_i+k)^2$ est la variance totale, décroissante en $k$.
  - $\gamma_2(k)=k^2\beta^\top(X^\top X+kI)^{-2}\beta$ est le biais au carré, croissant en $k$, de dérivée nulle en $k=0^+$.
- *Théorème 4.3 (existence)* : il existe toujours un $k>0$, plus précisément $k<\sigma^2/\alpha^2_{\max}$, pour lequel cette erreur est strictement inférieure à celle des moindres carrés.
- *Choix de k (§7)* : la méthode recommandée est la « trace ridge », c'est-à-dire le tracé de $\hat\beta^*(k)$ et de la somme des carrés résiduels pour $k$ entre 0 et 1. On retient un $k$ où le système se stabilise, où les coefficients ont une valeur et un signe plausibles, et où la somme des carrés résiduels reste raisonnable. Pour la forme généralisée, les valeurs optimales $k_i=\sigma^2/\alpha_i^2$ sont estimées de façon itérative.
- *Dans notre projet* : MAE et RMSE de prédiction de la cible sur le test indépendant [Code ; Rapport §5.4].

**6. Code / implémentation disponible**
- L'article ne mentionne aucun code.
- Notre projet utilise `make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))` : 12 valeurs de $\alpha$ régulièrement espacées en échelle logarithmique entre $10^{-2}$ et $10^{3}$ [Code].
- `cv` n'est pas précisé, donc `RidgeCV` choisit $\alpha$ par validation croisée leave-one-out efficace sur l'apprentissage seul (documentation de scikit-learn). Le standardiseur est lui aussi ajusté sur l'apprentissage seul.

**7. Limites de l'article (pour notre usage)**
- *Biais.* Estimateur biaisé. Son intérêt suppose implicitement que $\lVert\beta\rVert$ est borné [HK70].
- *Choix de k.* Les auteurs indiquent qu'on ne peut pas construire de procédure entièrement automatique pour choisir $k$ (§7) [HK70]. La validation croisée que nous utilisons ne figure pas dans l'article.
- *Linéarité.* Dans **notre configuration**, Ridge porte sur les variables d'origine standardisées, sans transformation non linéaire ni terme d'interaction explicite. Il ne peut donc représenter qu'une relation linéaire en ces variables. La méthode elle-même accepte de telles variables construites (§0) [HK70].
  - Le fichier `Concrete_Readme.txt` décrit la résistance du béton (D2) comme « une fonction hautement non linéaire de l'âge et des ingrédients ».
  - Sur D2 complet, la RMSE moyenne sur 5 graines vaut 10,82 pour Ridge contre 5,25 pour la forêt [Résultats ; Rapport §5.4].
- *Mécanismes MCAR/MAR/MNAR.* Hors sujet : l'article suppose un tableau complet. Toute conclusion sur Ridge dans notre projet dépend donc de l'imputation qui précède.
- *Structure multivariée (notre interprétation).* L'estimateur dépend directement de $X^\top X$. Une imputation qui modifie les variances ou les corrélations modifie les $\lambda_i$, donc les coefficients et le $\alpha$ retenu.
- *Incertitude.* L'estimateur est ponctuel. Lorsqu'on l'ajuste sur des données imputées une seule fois, les valeurs imputées sont traitées comme observées. Cela **peut** conduire à sous-estimer l'incertitude des estimations ultérieures (Little et Rubin, 1987 ; Josse et Husson, 2016, ces derniers cités au Rapport §1 et §7). L'ampleur de cet effet dépend du taux de valeurs manquantes et de la méthode ; nous ne l'avons pas mesurée.
- *Coût (notre interprétation).* Très faible. L'article ne donne pas de temps de calcul.

**8. Ce que notre projet reprend, modifie ou met à l'épreuve**
- *Repris.* Le compromis biais–variance, avec standardisation préalable.
- *Modifié.* $k$ (noté $\alpha$ dans scikit-learn) est choisi automatiquement par validation croisée, pas par trace ridge.
- *Usage propre au projet.* Ridge mesure l'**utilité prédictive** d'un tableau imputé (moyenne des RMSE de Ridge et de la forêt, puis regret du critère de sélection), sur D1 et D2 seulement [Rapport §5.5 ; Résultats].
- *Lien avec la partie ACP (notre interprétation).*
  - Dans la base des vecteurs propres de $X^\top X$, la composante $i$ de l'estimateur Ridge est celle des moindres carrés multipliée par le **facteur de rétrécissement** $\lambda_i/(\lambda_i+k)$.
  - Ce facteur ne doit pas être confondu avec la **contribution de la direction $i$ à la variance totale**, $\sigma^2\lambda_i/(\lambda_i+k)^2$, qui est le terme général de $\gamma_1(k)$.
  - L'ACP itérative régularisée rétrécit de façon analogue les valeurs singulières retenues, $d_s\to(d_s^2-\sigma^2)/d_s$ [Code : `_svd_reduite`].
  - Dans les deux cas, ce sont les directions de faible variance, où le bruit domine, qui sont le plus atténuées.
- *Mis à l'épreuve.* Une imputation qui préserve mieux la structure rapproche-t-elle Ridge du plafond obtenu sur données complètes ?
- *Piste non réalisée.* L'estimateur par défaut d'`IterativeImputer` est `BayesianRidge` (documentation de scikit-learn). Ce serait une variante linéaire de missForest-like, non implémentée dans le dépôt.

---

## Fiche 4 – Forêts aléatoires / Random Forests (Breiman, 2001)

**1. Référence complète et question traitée**
Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. doi:10.1023/A:1010933404324 [DOI].
Question : construire un ensemble d'arbres, pour la classification et la régression, au moins aussi précis qu'AdaBoost mais plus robuste au bruit, et qui donne des estimations internes de son erreur sans jeu de test séparé [B01].

**2. Hypothèses de la méthode** [B01]
- *Arbres.* Ensemble d'arbres CART non élagués $\{h(x,\Theta_k)\}$, avec des vecteurs aléatoires $\Theta_k$ i.i.d.
- *Sources d'aléa.* Le bagging (échantillons bootstrap) et le tirage aléatoire de variables à chaque nœud.
  - Forest-RI : $F=1$ ou $F=\text{int}(\log_2 M+1)$ variables d'origine.
  - Forest-RC : $F$ combinaisons linéaires aléatoires de $L$ variables.
- *Régression (§11).* La prédiction est la moyenne des arbres. Les échantillons sont supposés tirés indépendamment selon la loi de $(Y,X)$.
- *Forme des relations.* Aucune hypothèse paramétrique : non-linéarités et interactions sont captées.

**3. Unité d'analyse / de détection** [B01]
- L'individu, à qui l'on attribue une classe ou une valeur prédite.
- Les variables, pour l'importance : augmentation de l'erreur OOB après permutation des valeurs d'une variable dans les observations hors sac (§10).

**4. Données utilisées dans l'article** [B01]
- *Classification.*
  - 13 petits jeux UCI, 3 grands jeux (letters, sat-images, zip-code) et 4 jeux synthétiques (Tableau 1).
  - Une expérience de robustesse remplace 5 % des étiquettes par d'autres étiquettes tirées au hasard, sur les 9 plus petits jeux (§8).
- *Régression (Tableau 5 et §12).*

  | Jeu | Entrées | Effectif | Test |
  |---|---|---|---|
  | Boston Housing | 12 | 506 | 10 % |
  | Ozone | 8 | 330 | 10 % |
  | Servo | 4 | 167 | 10 % |
  | Abalone | 8 | 4 177 | 25 % |
  | Robot Arm | 12 | 15 000 (apprentissage) | 5 000 |
  | Friedman #1 | 10 | 200 (apprentissage) | 2 000 |
  | Friedman #2 | 4 | 200 (apprentissage) | 2 000 |
  | Friedman #3 | 4 | 200 (apprentissage) | 2 000 |

  - Pour Boston, Ozone et Servo, on retire 10 % au hasard et l'on répète 100 fois. Pour Abalone, on retire 25 % au hasard et l'on répète 10 fois.
  - Chaque forêt combine 100 arbres. Un nœud de moins de 5 individus n'est plus coupé. La comparaison porte sur le bagging et le bagging adaptatif.
- Toutes ces données sont **complètes**.

**5. Indicateurs d'évaluation** [B01]
- *Erreur de test.* Taux d'erreur en classification, erreur quadratique moyenne en régression (Tableaux 6 et 8).
- *Estimations OOB.* Dans chaque échantillon bootstrap, environ un tiers des observations est laissé de côté. Ces observations servent à estimer l'erreur de généralisation, la force, la corrélation et l'importance des variables (§3.1, §10).
  - En régression, les erreurs OOB sont « systématiquement élevées » par rapport à l'erreur de test.
  - **Exception : Robot Arm**, où l'erreur OOB (3,7) est inférieure à l'erreur de test (4,2). L'auteur l'attribue à un artefact des ensembles d'apprentissage et de test séparés (Tableau 7).
- *Résultats théoriques.*
  - Quand le nombre d'arbres augmente, l'erreur de généralisation converge presque sûrement vers une limite, par la loi des grands nombres (Théorèmes 1.2 et 11.1). L'auteur en conclut que les forêts « ne surapprennent pas » (§13).
  - *Nuance (notre interprétation).* Cette convergence signifie seulement qu'**ajouter des arbres** ne dégrade pas l'erreur limite. Elle ne garantit pas l'absence de surapprentissage en général : chaque arbre, non élagué, peut s'ajuster au bruit, et l'erreur limite dépend de la force et de la corrélation des arbres, donc de réglages comme $F$ ou la taille minimale des nœuds.
  - Bornes : $PE^*\le\bar\rho(1-s^2)/s^2$ en classification, où $s$ est la force et $\bar\rho$ la corrélation moyenne (Théorème 2.3, borne jugée « probablement lâche »), et $PE^*(\text{forêt})\le\bar\rho\,PE^*(\text{arbre})$ en régression (Théorème 11.2).

**6. Code / implémentation disponible**
- L'article ne fournit pas de code.
- Notre projet utilise `RandomForestRegressor` de scikit-learn (Pedregosa et al., 2011) à deux endroits [Code ; Résultats] :
  - (a) dans `MissForestLike` : 50 arbres sur D1 et D2, 20 sur D7, `max_features="sqrt"`, `min_samples_leaf=1` ;
  - (b) dans `predire_cible` : 100 arbres, `max_features=0.5`, `min_samples_leaf` choisi dans {1, 3, 5} sur une partie de validation de 20 % de l'apprentissage, puis forêt réajustée sur tout l'apprentissage.

**7. Limites de l'article (pour notre usage)**
- *Interprétabilité.* L'auteur qualifie la forêt d'« impénétrable » (§10). L'importance par permutation peut induire en erreur quand des variables portent la même information. Dans l'exemple diabetes, la variable 8 paraît importante mais n'apporte presque rien une fois la variable 2 incluse. [B01]
- *Régression moins favorable.* Les résultats en régression sont « mitigés » (Tableau 6), et il faut davantage de variables candidates par nœud pour réduire l'erreur des arbres individuels (§12). L'aléa donne de bons résultats en classification, « moins en régression » (§13).
- *Variante différente de la nôtre.* Les expériences de régression utilisent 25 combinaisons linéaires aléatoires de deux variables (Forest-RC). Notre `RandomForestRegressor` tire des variables d'origine, comme Forest-RI. Les chiffres de l'article ne sont pas transposables tels quels.
- *Mécanismes MCAR/MAR/MNAR.* Non traités : toutes les expériences portent sur des données complètes. C'est ce que R03 contourne en appliquant la forêt variable par variable [R03, §2].
- *Structure multivariée et incertitude.* Hors sujet. L'OOB estime une erreur globale, pas un intervalle par individu.
- *Coût (notre interprétation).* Il croît avec n, p et le nombre d'arbres. L'article met surtout en avant la rapidité de Forest-RI face à AdaBoost (§4).

**8. Ce que notre projet reprend, modifie ou met à l'épreuve**
- *Repris.* L'agrégation d'arbres non élagués, avec bootstrap et tirage aléatoire de variables. Elle sert à la fois de moteur d'imputation (missForest-like) et de modèle non linéaire en aval.
- *Modifié.* Pas d'estimation OOB : la taille minimale des feuilles est choisie sur une validation interne de 20 %, et l'évaluation finale se fait sur un test indépendant séparé par groupes (`GroupShuffleSplit`, 25 % des groupes) [Code].
- *Point critique (notre interprétation).* La même famille de modèles sert à imputer (missForest-like) et à juger l'utilité (forêt en aval), ce qui pourrait favoriser l'imputation par forêt. Garder Ridge comme second juge, linéaire, limite ce biais possible. C'est une hypothèse, pas un résultat mesuré.
- *Mis à l'épreuve.* L'écart entre forêt et Ridge en aval montre si la non-linéarité compense ou amplifie les défauts d'imputation selon le mécanisme et le taux. Sur D7, l'utilité prédictive n'a pas été évaluée : le journal indique `"prediction": false`, sur un sous-échantillon de 2 000 lignes tirées par groupes entiers [Résultats ; Rapport §6.6].

---

## Tableau comparatif (format de la section 3.4 du rapport)

À fusionner avec le tableau de Manal (colonnes R01, R02). Dans la ligne « Valeurs manquantes », **Évalué** désigne ce qui a été testé expérimentalement dans l'article, et **Hypothèse** ce que la méthode suppose.

| Critère | kNN (Troyanskaya et al., 2001) | Régression Ridge (Hoerl et Kennard, 1970) | Forêts aléatoires (Breiman, 2001) | missForest (Stekhoven et Bühlmann, 2012) |
|---|---|---|---|---|
| **Rôle** | Imputation | Prédiction ; dans le projet, mesure de l'utilité en aval | Prédiction ; dans le projet, utilité en aval et moteur de missForest-like | Imputation |
| **Hypothèse de structure** | Structure locale : profils proches, valeurs proches | Relation linéaire ; prédicteurs corrélés | Aucune forme paramétrique ; non-linéarités et interactions | Aucun modèle paramétrique ni joint ; relations apprises sur les valeurs observées |
| **Valeurs manquantes** | Évalué : MCAR, 1–20 %. Hypothèse : non explicitée | Évalué : aucune. Hypothèse : tableau complet | Évalué : aucune. Hypothèse : tableau complet | Évalué : MCAR, 10–30 %. Hypothèse : non explicitée |
| **Données** | Continues ; expression génique (levure) | Aucun jeu analysé (article théorique) | Classification et régression (UCI, synthétiques) | Continues, catégorielles, mixtes ; p ≫ n possible |
| **Réglage** | K ; peu sensible entre 10 et 20 sur les données de l'article | k par trace ridge ou procédure itérative | Nombre d'arbres, F variables par nœud | Pas de réglage obligatoire ; hyperparamètres ntree et mtry |
| **Incertitude** | Non (imputation simple) | Non (estimation ponctuelle) | Erreur OOB globale ; pas d'intervalle individuel | Erreur OOB par type de variable ; imputation simple |
| **Critère d'évaluation** | RMS normalisée par la moyenne globale | Erreur quadratique moyenne de β̂ (variance + biais²) | Erreur de test ; EQM en régression ; OOB | NRMSE (RMSE / écart type des valeurs manquantes) ; PFC |
| **Coût** | Faible : O(m²n) | Très faible | Croît avec n, p et le nombre d'arbres | ≈ 5 à 10 fois kNN ; moins que MICE et MissPALasso |
| **Limite principale** | Sensible à l'échelle ; évaluation cellule par cellule | Linéaire sans termes construits ; biaisé | Peu interprétable ; plus mitigé en régression | Structure multivariée non évaluée ; MCAR seul |

**Relecture critique de la colonne missForest du rapport actuel (section 3.4).**
1. « Peu de paramètres (nombre d'arbres, mtry) » : préciser « pas de réglage obligatoire, mais hyperparamètres ntree et mtry, dont l'effet est visible dans le Tableau 2 de R03 ».
2. « Aucune hypothèse de distribution » : préciser « aucun modèle paramétrique ni joint ; relations apprises sur les valeurs observées ».
3. « Plus élevé que kNN » : préciser « ≈ 5 à 10 fois kNN validé ; moins que MICE et MissPALasso » (R03, §4.1, §4.2, Tableau 1).
4. Données : ajouter « p ≫ n possible » (Insulin : p = 12 626, n = 110).
5. Section 3.3 du rapport : la NRMSE de R03 est normalisée globalement par la variance des valeurs manquantes, sous la racine, alors que la nôtre l'est variable par variable. Le signaler pour éviter toute comparaison directe des valeurs.
6. Section 3.3 du rapport : mentionner que missForest n'est pas meilleur partout. MissPALasso fait mieux sur les données d'expression génique, et KNNimpute a une NRMSE plus faible sur GFOP.

---

## Références

Le rapport (section 8) contient 9 entrées. La liste ci-dessous les reprend toutes, sépare les jeux de données de leurs articles et ajoute les références mobilisées dans les fiches et le rapport, soit **20 références**. Chaque ligne indique où la référence est utilisée.

**Jeux de données (UCI) et articles associés**
1. Cortez P, Cerdeira A, Almeida F, Matos T, Reis J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, 47(4), 547–553. doi:10.1016/j.dss.2009.05.016 [DOI ; déjà dans le rapport ; citation demandée par `winequality.names`]
2. Cortez P, Cerdeira A, et al. (2009). Wine Quality [jeu de données]. UCI Machine Learning Repository. doi:10.24432/C56S3T [DOI ; D1 ; déjà dans le rapport, à séparer de l'entrée 1]
3. Yeh I-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808. doi:10.1016/S0008-8846(98)00165-3 [DOI ; à ajouter ; article principal cité par `Concrete_Readme.txt`]
4. Yeh I-C. (1998). Concrete Compressive Strength [jeu de données]. UCI Machine Learning Repository. doi:10.24432/C5PK67 [DOI ; D2 ; déjà dans le rapport]
5. Hamidieh K. (2018). A data-driven statistical model for predicting the critical temperature of a superconductor. *Computational Materials Science*, 154, 346–354. doi:10.1016/j.commatsci.2018.07.052 [DOI ; à ajouter]
6. Hamidieh K. (2018). Superconductivty Data [jeu de données ; orthographe du dépôt UCI]. UCI Machine Learning Repository. doi:10.24432/C53P47 [DOI ; D7 ; déjà dans le rapport]

**ACP et ACP avec valeurs manquantes (partie de Manal, déjà dans le rapport)**

7. Jolliffe IT, Cadima J. (2016). Principal component analysis: a review and recent developments. *Philosophical Transactions of the Royal Society A*, 374, 20150202. doi:10.1098/rsta.2015.0202
8. Josse J, Husson F. (2016). missMDA: A Package for Handling Missing Values in Multivariate Data Analysis. *Journal of Statistical Software*, 70(1), 1–31. doi:10.18637/jss.v070.i01
9. Josse J, Pagès J, Husson F. (2009). Gestion des données manquantes en analyse en composantes principales. *Journal de la Société Française de Statistique*, 150(2), 28–51.
10. Kiers HAL. (1997). Weighted least squares fitting using ordinary least squares algorithms. *Psychometrika*, 62(2), 251–266. [DOI non vérifié : ne pas en ajouter]
11. Tipping ME, Bishop CM. (1999). Probabilistic principal component analysis. *Journal of the Royal Statistical Society, Series B*, 61(3), 611–622. doi:10.1111/1467-9868.00196 [DOI ; à ajouter ; justifie l'imputation du test par l'ACP probabiliste, Rapport §5.3]

**Imputation par apprentissage et modèles de prédiction**

12. Stekhoven DJ, Bühlmann P. (2012). MissForest – non-parametric missing value imputation for mixed-type data. *Bioinformatics*, 28(1), 112–118. doi:10.1093/bioinformatics/btr597 [DOI ; déjà dans le rapport]
13. Troyanskaya O, Cantor M, Sherlock G, Brown P, Hastie T, Tibshirani R, Botstein D, Altman RB. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics*, 17(6), 520–525. doi:10.1093/bioinformatics/17.6.520 [DOI ; à ajouter ; méthode kNN]
14. Breiman L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. doi:10.1023/A:1010933404324 [DOI ; à ajouter ; forêt en aval et moteur de missForest-like]
15. Hoerl AE, Kennard RW. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. doi:10.1080/00401706.1970.10488634 [DOI ; à ajouter ; Ridge en aval]
16. Oba S, Sato M, Takemasa I, Monden M, Matsubara K, Ishii S. (2003). A Bayesian missing value estimation method for gene expression profile data. *Bioinformatics*, 19(16), 2088–2096. doi:10.1093/bioinformatics/btg287 [DOI ; à ajouter ; origine de la NRMSE de R03]
17. Pedregosa F et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. [déjà dans le rapport ; DOI non vérifié]

**Cadre des données manquantes**

18. Rubin DB. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592. doi:10.1093/biomet/63.3.581 [DOI ; à ajouter ; définitions MCAR, MAR, MNAR, Rapport §1 et §5.2]
19. Little RJA, Rubin DB. (1987). *Statistical Analysis with Missing Data*. New York : Wiley. [édition citée par R03 et T01 ; à ajouter ; si une autre édition est consultée, corriger l'année]
20. Van Buuren S, Groothuis-Oudshoorn K. (2011). mice: Multivariate Imputation by Chained Equations in R. *Journal of Statistical Software*, 45(3), 1–67. doi:10.18637/jss.v045.i03 [DOI ; à ajouter ; R03 utilise une version antérieure de MICE, Van Buuren et Oudshoorn, 1999]

**Contrôle des doublons et du nombre.**
- Les entrées 1 et 2 correspondent à une seule ligne actuelle du rapport (article et jeu D1), à séparer.
- Aucun autre doublon.
- La liste compte **20 références**, dans l'objectif de 15 à 25.
