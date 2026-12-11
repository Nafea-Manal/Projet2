from __future__ import annotations
import json, math, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Donnees" / "D1_Wine_Quality" / "fichiers_originaux"
OUT = ROOT / "resultats" / "d1_baselines"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_SEEDS = [0, 1, 2]  # quick pass; extend to 5 for final
RATES = [0.05, 0.15, 0.30]
MECHANISMS = ["MCAR", "MAR", "MNAR"]


def load_d1() -> Tuple[pd.DataFrame, List[str], str]:
    red = pd.read_csv(DATA / "winequality-red.csv", sep=";")
    white = pd.read_csv(DATA / "winequality-white.csv", sep=";")
    red["wine_type"] = "red"
    white["wine_type"] = "white"
    df = pd.concat([red, white], ignore_index=True)
    target = "quality"
    features = [c for c in df.columns if c not in [target, "wine_type"]]
    return df, features, target


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_mask(X: np.ndarray, rate: float, mechanism: str, rng: np.random.Generator,
              col_names: List[str]) -> np.ndarray:
    """Return boolean mask True=missing. Only on X (n,p)."""
    n, p = X.shape
    if mechanism == "MCAR":
        return rng.random((n, p)) < rate
    if mechanism == "MAR":
        driver_name = "alcohol" if "alcohol" in col_names else col_names[0]
        j = col_names.index(driver_name)
        driver = X[:, j]
        z = (driver - np.nanmean(driver)) / (np.nanstd(driver) + 1e-8)
        b = np.log(rate / (1 - rate + 1e-8))
        probs = _sigmoid(2.0 * z + b)
        probs = probs / (probs.mean() + 1e-8) * rate
        probs = np.clip(probs, 0.01, 0.95)
        mask = rng.random((n, p)) < probs[:, None]
        mask[:, j] = False
        return mask
    if mechanism == "MNAR":
        Z = (X - np.nanmean(X, axis=0)) / (np.nanstd(X, axis=0) + 1e-8)
        b = np.log(rate / (1 - rate + 1e-8))
        probs = _sigmoid(-1.5 * Z + b)
        probs = probs / (probs.mean(axis=0, keepdims=True) + 1e-8) * rate
        probs = np.clip(probs, 0.01, 0.95)
        return rng.random((n, p)) < probs
    raise ValueError(mechanism)


def nrmse_mae(X_true: np.ndarray, X_imp: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    std = X_true.std(axis=0, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    errs = []
    abs_errs = []
    for j in range(X_true.shape[1]):
        m = mask[:, j]
        if m.sum() == 0:
            continue
        diff = X_imp[m, j] - X_true[m, j]
        abs_errs.append(np.abs(diff) / std[j])
        errs.append((diff / std[j]) ** 2)
    if not errs:
        return {"nrmse": float("nan"), "nmae": float("nan")}
    return {"nrmse": float(np.sqrt(np.concatenate(errs).mean())),
            "nmae": float(np.concatenate(abs_errs).mean())}


def corr_distortion(X_true: np.ndarray, X_imp: np.ndarray) -> Dict[str, float]:
    C0 = np.corrcoef(X_true, rowvar=False)
    C1 = np.corrcoef(X_imp, rowvar=False)
    C0 = np.nan_to_num(C0, nan=0.0)
    C1 = np.nan_to_num(C1, nan=0.0)
    diff = C1 - C0
    fro = float(np.linalg.norm(diff, ord="fro"))
    mean_abs = float(np.abs(diff[np.triu_indices_from(diff, k=1)]).mean())
    return {"corr_frobenius": fro, "corr_mean_abs": corr_mean_abs if False else mean_abs}


def variance_bias(X_true: np.ndarray, X_imp: np.ndarray) -> float:
    v0 = X_true.var(axis=0, ddof=0)
    v1 = X_imp.var(axis=0, ddof=0)
    denom = np.where(v0 < 1e-12, 1.0, v0)
    return float(np.mean(np.abs(v1 - v0) / denom))


def subspace_distance(X_true: np.ndarray, X_imp: np.ndarray, k: int = 2) -> Dict[str, float]:
    scaler0 = StandardScaler()
    scaler1 = StandardScaler()
    Z0 = scaler0.fit_transform(X_true)
    Z1 = scaler1.fit_transform(X_imp)
    pca0 = PCA(n_components=k).fit(Z0)
    pca1 = PCA(n_components=k).fit(Z1)
    V0 = pca0.components_.T
    V1 = pca1.components_.T
    s = np.linalg.svd(V0.T @ V1, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles = np.arccos(s)
    P0 = V0 @ V0.T
    P1 = V1 @ V1.T
    proj_dist = float(np.linalg.norm(P0 - P1, ord="fro") / math.sqrt(2 * k))
    return {"subspace_max_angle_deg": float(np.degrees(angles.max())),
            "subspace_mean_angle_deg": float(np.degrees(angles.mean())),
            "projector_distance": proj_dist}


def fit_predictive(X_train_imp: np.ndarray, y_train: np.ndarray,
                   X_test_imp: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    out = {}
    for name, model in [("ridge", Ridge(alpha=1.0, random_state=0)),
                        ("rf", RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1))]:
        model.fit(X_train_imp, y_train)
        pred = model.predict(X_test_imp)
        out[f"{name}_mae"] = float(mean_absolute_error(y_test, pred))
        out[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(y_test, pred)))
    return out


def impute(X_train_obs: np.ndarray, X_test_obs: np.ndarray, method: str, rng_seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if method == "median":
        imp = SimpleImputer(strategy="median")
    elif method == "knn":
        imp = KNNImputer(n_neighbors=5, weights="distance")
    elif method == "iterative_pca_like":
        imp = IterativeImputer(random_state=rng_seed, max_iter=15, sample_posterior=False)
    else:
        raise ValueError(method)
    Xtr = imp.fit_transform(X_train_obs)
    Xte = imp.transform(X_test_obs)
    return Xtr, Xte


def evaluate_one(X: np.ndarray, y: np.ndarray, col_names: List[str], method: str,
                 mechanism: str, rate: float, seed: int) -> Dict:
    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=0.25, random_state=seed)
    Xtr, Xte = X[tr_idx].copy(), X[te_idx].copy()
    ytr, yte = y[tr_idx].copy(), y[te_idx].copy()
    mask_tr = make_mask(Xtr, rate, mechanism, np.random.default_rng(seed + 1000), col_names)
    mask_te = make_mask(Xte, rate, mechanism, np.random.default_rng(seed + 2000), col_names)
    Xtr_obs = Xtr.copy(); Xtr_obs[mask_tr] = np.nan
    Xte_obs = Xte.copy(); Xte_obs[mask_te] = np.nan
    Xtr_imp, Xte_imp = impute(Xtr_obs, Xte_obs, method, seed)
    rec_tr = nrmse_mae(Xtr, Xtr_imp, mask_tr)
    rec_te = nrmse_mae(Xte, Xte_imp, mask_te)
    struct = corr_distortion(Xtr, Xtr_imp)
    struct["variance_bias"] = variance_bias(Xtr, Xtr_imp)
    struct.update(subspace_distance(Xtr, Xtr_imp, k=2))
    pred = fit_predictive(Xtr_imp, ytr, Xte_imp, yte)
    row = {
        "dataset": "D1_Wine_Quality", "method": method, "mechanism": mechanism,
        "rate": rate, "seed": seed, "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
        "missing_rate_actual_train": float(mask_tr.mean()),
        "missing_rate_actual_test": float(mask_te.mean()),
        "nrmse_train_masked": rec_tr["nrmse"], "nmae_train_masked": rec_tr["nmae"],
        "nrmse_test_masked": rec_te["nrmse"], "nmae_test_masked": rec_te["nmae"],
    }
    row.update(struct); row.update(pred)
    return row


def main():
    df, features, target = load_d1()
    X = df[features].astype(float).to_numpy()
    y = df[target].astype(float).to_numpy()
    rows = []
    methods = ["median", "knn", "iterative_pca_like"]
    total = len(methods) * len(MECHANISMS) * len(RATES) * len(RANDOM_SEEDS)
    done = 0
    raw_path = OUT / "baseline_results_raw.csv"
    for method in methods:
        for mech in MECHANISMS:
            for rate in RATES:
                for seed in RANDOM_SEEDS:
                    row = evaluate_one(X, y, features, method, mech, rate, seed)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    done += 1
                    print(f"[{done}/{total}] {method} {mech} {rate} seed={seed} nrmse_test={row['nrmse_test_masked']:.4f}")
    res = pd.DataFrame(rows)
    agg = (res.groupby(["dataset","method","mechanism","rate"])
             .agg(["mean","std"]).reset_index())
    agg.columns = ["_".join([c for c in col if c]).rstrip("_") for col in agg.columns.to_flat_index()]
    agg.to_csv(OUT / "baseline_results_agg.csv", index=False)
    compact = res.groupby(["method","mechanism","rate"]).agg(
        nrmse_test=("nrmse_test_masked","mean"),
        corr_fro=("corr_frobenius","mean"),
        proj_dist=("projector_distance","mean"),
        ridge_rmse=("ridge_rmse","mean"),
        rf_rmse=("rf_rmse","mean"),
    ).reset_index()
    compact.to_csv(OUT / "baseline_results_compact.csv", index=False)
    print("saved", OUT)
    print(compact.to_string(index=False))

if __name__ == "__main__":
    main()
