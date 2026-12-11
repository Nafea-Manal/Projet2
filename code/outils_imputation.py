"""Methodes d'imputation, mecanismes de masquage et indicateurs d'evaluation.

Methodes comparees (cahier des charges, Projet 01) :
  median              mediane par variable (reference)
  knn                 k plus proches voisins sur variables standardisees, k choisi sur validation
  missforest_like     imputation iterative par forets aleatoires (principe de Stekhoven et Buhlmann, 2012)
  acp_iterative       ACP iterative non regularisee (EM-PCA, Kiers 1997)
  acp_iterative_reg   ACP iterative regularisee (Josse et Husson, 2016 ; Josse et al., 2009)
"""
from __future__ import annotations
import math
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

METHODES = ["median", "knn", "missforest_like", "acp_iterative", "acp_iterative_reg"]
MECANISMES = ["MCAR", "MAR", "MNAR"]


# --------------------------------------------------------------------------------------
# Mecanismes de masquage (True = valeur masquee)
# --------------------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def faire_masque(X: np.ndarray, taux: float, mecanisme: str, rng: np.random.Generator,
                 noms: list[str], pilote: str | None = None) -> np.ndarray:
    """Masque de valeurs manquantes sur les cellules de X (aucune cellule deja manquante n'est supposee).

    MCAR : chaque cellule est masquee avec la probabilite `taux`.
    MAR  : la probabilite de masquage d'une ligne depend d'une variable observee `pilote`
           (jamais masquee) : plus la valeur du pilote est elevee, plus la ligne perd de valeurs.
    MNAR : la probabilite de masquage d'une cellule depend de sa propre valeur
           (les valeurs faibles de chaque variable disparaissent plus souvent).
    Dans MAR et MNAR, les probabilites sont recalibrees pour que le taux moyen reste proche de `taux`.
    """
    n, p = X.shape
    if mecanisme == "MCAR":
        return rng.random((n, p)) < taux
    if mecanisme == "MAR":
        j = noms.index(pilote) if pilote in noms else 0
        z = (X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-12)
        pr = _sigmoid(2.0 * z + math.log(taux / (1 - taux)))
        pr = np.clip(pr / pr.mean() * taux * p / (p - 1), 0.0, 0.95)
        m = rng.random((n, p)) < pr[:, None]
        m[:, j] = False
        return m
    if mecanisme == "MNAR":
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        pr = _sigmoid(-1.5 * Z + math.log(taux / (1 - taux)))
        pr = np.clip(pr / pr.mean(0, keepdims=True) * taux, 0.0, 0.95)
        return rng.random((n, p)) < pr
    raise ValueError(f"Mecanisme inconnu : {mecanisme}")


# --------------------------------------------------------------------------------------
# ACP iterative (regularisee ou non)
# --------------------------------------------------------------------------------------
class ACPIterative:
    """ACP iterative avec valeurs manquantes (Kiers 1997), version regularisee de Josse et Husson (2016).

    Principe : (1) remplacer les valeurs manquantes par la moyenne ; (2) recalculer moyennes et ecarts
    types (la standardisation fait partie de l'analyse, pas d'un pretraitement) ; (3) faire une ACP
    (SVD) ; (4) remplacer les valeurs manquantes par les valeurs ajustees sur `ncp` dimensions ;
    repeter jusqu'a convergence.
    Version regularisee : les valeurs singulieres retenues sont retrecies :
        d_s  ->  (d_s^2 - sigma2) / d_s,
    ou sigma2 est la variance du bruit estimee a partir des dimensions non retenues.
    """

    def __init__(self, ncp=2, regularise=True, standardise=True, seuil=1e-6, max_iter=500):
        self.ncp, self.regularise, self.standardise = ncp, regularise, standardise
        self.seuil, self.max_iter = seuil, max_iter

    # -- ajustement de la reconstruction sur une matrice standardisee complete
    def _svd_reduite(self, Z):
        n, p = Z.shape
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        d = s / math.sqrt(n)                 # d^2 = valeurs propres de la matrice de covariance
        S = min(self.ncp, len(d))
        if self.regularise and S < len(d):
            reste = float((d[S:] ** 2).sum())
            denom = (n - S) * (p - S)
            sigma2 = n * p * reste / (min(p, n - 1) * denom) if denom > 0 else 0.0
            sigma2 = min(sigma2, float(d[S] ** 2))
        else:
            sigma2 = 0.0
        d_ret = d[:S]
        d_ret_reg = np.maximum(d_ret ** 2 - sigma2, 0.0) / np.maximum(d_ret, 1e-12)
        ajuste = math.sqrt(n) * (U[:, :S] * d_ret_reg) @ Vt[:S]
        return ajuste, Vt[:S].T, d_ret ** 2, sigma2

    def fit_transform(self, X):
        X = np.asarray(X, float)
        m = np.isnan(X)
        mu0 = np.nanmean(X, axis=0)
        Xc = np.where(m, mu0, X)
        self.n_iter_ = 0
        for it in range(self.max_iter):
            mu = Xc.mean(0)
            sd = Xc.std(0) if self.standardise else np.ones(X.shape[1])
            sd = np.where(sd < 1e-12, 1.0, sd)
            ajuste, V, lam, sigma2 = self._svd_reduite((Xc - mu) / sd)
            Xn = np.where(m, ajuste * sd + mu, X)
            denom = float((((Xc - mu) / sd)[m] ** 2).sum()) + 1e-12
            delta = float((((Xn - Xc) / sd)[m] ** 2).sum()) / denom
            Xc = Xn
            self.n_iter_ = it + 1
            if delta < self.seuil:
                break
        # parametres finaux (pour imputer de nouvelles lignes)
        self.mu_ = Xc.mean(0)
        self.sd_ = Xc.std(0) if self.standardise else np.ones(X.shape[1])
        self.sd_ = np.where(self.sd_ < 1e-12, 1.0, self.sd_)
        _, self.V_, self.lam_, self.sigma2_ = self._svd_reduite((Xc - self.mu_) / self.sd_)
        return Xc

    def transform(self, X):
        """Imputation inductive de nouvelles lignes : moyenne a posteriori du modele a facteurs
        (ACP probabiliste) estimee sur les seules valeurs observees de chaque ligne."""
        X = np.asarray(X, float)
        Z = (X - self.mu_) / self.sd_
        sigma2 = max(self.sigma2_, 1e-6)
        tau = np.sqrt(np.maximum(self.lam_ - self.sigma2_, 1e-8)) if self.regularise else np.sqrt(self.lam_)
        W = self.V_ * tau                         # p x S
        S = W.shape[1]
        out = X.copy()
        for i in range(X.shape[0]):
            miss = np.isnan(X[i])
            if not miss.any():
                continue
            obs = ~miss
            if not obs.any():
                out[i] = self.mu_
                continue
            Wo = W[obs]
            A = Wo.T @ Wo / sigma2 + np.eye(S)
            t = np.linalg.solve(A, Wo.T @ Z[i, obs] / sigma2)
            out[i, miss] = (W[miss] @ t) * self.sd_[miss] + self.mu_[miss]
        return out


# --------------------------------------------------------------------------------------
# Enveloppes d'imputation avec une interface commune : fit_transform(train) / transform(test)
# --------------------------------------------------------------------------------------
class Mediane:
    def fit_transform(self, X):
        self.imp = SimpleImputer(strategy="median")
        return self.imp.fit_transform(X)

    def transform(self, X):
        return self.imp.transform(X)


class KNNStandardise:
    def __init__(self, k=5):
        self.k = k

    def fit_transform(self, X):
        self.sc = StandardScaler()
        Z = self.sc.fit_transform(X)
        self.imp = KNNImputer(n_neighbors=self.k, weights="distance")
        return self.sc.inverse_transform(self.imp.fit_transform(Z))

    def transform(self, X):
        return self.sc.inverse_transform(self.imp.transform(self.sc.transform(X)))


class MissForestLike:
    """Imputation iterative par forets aleatoires : chaque variable est predite a partir des autres,
    en commencant par celle qui a le moins de valeurs manquantes (Stekhoven et Buhlmann, 2012).
    Implementation avec IterativeImputer de scikit-learn ; ce n'est pas le package R missForest."""

    def __init__(self, n_arbres=50, max_iter=5, seed=0, n_jobs=-1):
        self.n_arbres, self.max_iter, self.seed, self.n_jobs = n_arbres, max_iter, seed, n_jobs

    def fit_transform(self, X):
        est = RandomForestRegressor(n_estimators=self.n_arbres, max_features="sqrt",
                                    min_samples_leaf=1, random_state=self.seed, n_jobs=self.n_jobs)
        self.imp = IterativeImputer(estimator=est, max_iter=self.max_iter, initial_strategy="mean",
                                    imputation_order="ascending", tol=1e-3, random_state=self.seed,
                                    skip_complete=True)
        return self.imp.fit_transform(X)

    def transform(self, X):
        return self.imp.transform(X)


# --------------------------------------------------------------------------------------
# Reglage des hyperparametres d'imputation sur cellules observees puis cachees (validation)
# --------------------------------------------------------------------------------------
def _erreur_validation(X_obs, creer, rng, frac=0.05):
    obs = ~np.isnan(X_obs)
    cache = (rng.random(X_obs.shape) < frac) & obs
    X_val = X_obs.copy()
    X_val[cache] = np.nan
    Xi = creer().fit_transform(X_val)
    sd = np.nanstd(X_obs, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return float(np.sqrt((((Xi - X_obs) / sd)[cache] ** 2).mean()))


def choisir_k(X_obs, rng, candidats=(3, 5, 10, 20)):
    errs = {k: _erreur_validation(X_obs, lambda k=k: KNNStandardise(k), np.random.default_rng(rng.integers(1 << 31))) for k in candidats}
    return min(errs, key=errs.get), errs


def choisir_ncp(X_obs, rng, candidats=None, regularise=True):
    p = X_obs.shape[1]
    if candidats is None:
        candidats = [s for s in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20) if s < p]
    graine = int(rng.integers(1 << 31))
    errs = {s: _erreur_validation(X_obs, lambda s=s: ACPIterative(s, regularise=regularise),
                                  np.random.default_rng(graine)) for s in candidats}
    return min(errs, key=errs.get), errs


def creer_imputeur(nom, X_train_obs, seed, config):
    """Retourne (imputeur, hyperparametres_choisis). Les hyperparametres sont regles sur le seul
    jeu d'apprentissage, par masquage supplementaire de 5 % des cellules observees."""
    rng = np.random.default_rng(seed + 7)
    if nom == "median":
        return Mediane(), {}
    if nom == "knn":
        k, errs = choisir_k(X_train_obs, rng)
        return KNNStandardise(k), {"k": k}
    if nom == "missforest_like":
        return MissForestLike(config.get("n_arbres", 50), config.get("max_iter_mf", 5), seed), {}
    if nom == "acp_iterative":
        s, _ = choisir_ncp(X_train_obs, rng, regularise=False)
        return ACPIterative(s, regularise=False), {"ncp": s}
    if nom == "acp_iterative_reg":
        s, _ = choisir_ncp(X_train_obs, rng, regularise=True)
        return ACPIterative(s, regularise=True), {"ncp": s}
    raise ValueError(f"Methode inconnue : {nom}")


# --------------------------------------------------------------------------------------
# Indicateurs
# --------------------------------------------------------------------------------------
def erreur_cellules_masquees(X_vrai, X_imp, masque):
    """NRMSE et NMAE : erreurs divisees par l'ecart type de la variable, calculees sur les cellules masquees."""
    sd = X_vrai.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    d = ((X_imp - X_vrai) / sd)[masque]
    if d.size == 0:
        return {"nrmse": float("nan"), "nmae": float("nan")}
    return {"nrmse": float(np.sqrt((d ** 2).mean())), "nmae": float(np.abs(d).mean())}


def deformation_structure(X_vrai, X_imp):
    C0 = np.nan_to_num(np.corrcoef(X_vrai, rowvar=False))
    C1 = np.nan_to_num(np.corrcoef(X_imp, rowvar=False))
    D = C1 - C0
    iu = np.triu_indices_from(D, k=1)
    v_vrai, v_imp = X_vrai.var(0), X_imp.var(0)
    den = np.where(v_vrai < 1e-12, 1.0, v_vrai)
    return {"corr_frobenius": float(np.linalg.norm(D, "fro")),
            "corr_abs_moyen": float(np.abs(D[iu]).mean()),
            "biais_variance_relatif": float(np.mean((v_imp - v_vrai) / den)),
            "ecart_variance_abs": float(np.mean(np.abs(v_imp - v_vrai) / den))}


def k_variance(X_vrai, seuil=0.70):
    """Plus petit nombre de composantes (au moins 2) qui expliquent `seuil` de la variance (ACP sur correlations)."""
    Z = StandardScaler().fit_transform(X_vrai)
    r = np.cumsum(PCA().fit(Z).explained_variance_ratio_)
    return int(max(2, np.searchsorted(r, seuil) + 1))


def distance_sous_espaces(X_vrai, X_imp, ks):
    """Compare le sous-espace principal (ACP sur correlations) des donnees vraies et des donnees imputees.
    Angles principaux (degres) et distance entre projecteurs normalisee dans [0, 1], pour chaque k de `ks`.
    L'ambiguite de signe des axes est sans effet : on compare des sous-espaces."""
    Z0 = StandardScaler().fit_transform(X_vrai)
    Z1 = StandardScaler().fit_transform(X_imp)
    p0 = PCA().fit(Z0).components_
    p1 = PCA().fit(Z1).components_
    out = {}
    for k in ks:
        V0, V1 = p0[:k].T, p1[:k].T
        s = np.clip(np.linalg.svd(V0.T @ V1, compute_uv=False), -1.0, 1.0)
        ang = np.degrees(np.arccos(s))
        P0, P1 = V0 @ V0.T, V1 @ V1.T
        out[f"angle_max_k{k}"] = float(ang.max())
        out[f"angle_moyen_k{k}"] = float(ang.mean())
        out[f"dist_projecteurs_k{k}"] = float(np.linalg.norm(P0 - P1, "fro") / math.sqrt(2 * k))
    return out
