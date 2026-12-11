from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Donnees" / "D1_Wine_Quality" / "fichiers_originaux"
OUT = ROOT / "resultats" / "d1_reference"
OUT.mkdir(parents=True, exist_ok=True)

def load():
    red = pd.read_csv(DATA / "winequality-red.csv", sep=";")
    white = pd.read_csv(DATA / "winequality-white.csv", sep=";")
    red["wine_type"] = "red"
    white["wine_type"] = "white"
    df = pd.concat([red, white], ignore_index=True)
    return df

def main():
    df = load()
    target = "quality"
    meta = ["wine_type"]
    features = [c for c in df.columns if c not in meta + [target]]
    X = df[features].astype(float)
    summary = {
        "n_rows": int(len(df)),
        "n_red": int((df.wine_type == "red").sum()),
        "n_white": int((df.wine_type == "white").sum()),
        "n_features": len(features),
        "features": features,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_by_col": df.isna().sum().to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    desc = X.describe().T
    desc.to_csv(OUT / "descriptive_stats.csv")
    corr = X.corr()
    corr.to_csv(OUT / "correlation.csv")

    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    pca = PCA()
    pca.fit(Z)
    evr = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(features))],
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_),
    })
    evr.to_csv(OUT / "pca_explained_variance.csv", index=False)
    loadings = pd.DataFrame(pca.components_.T, index=features,
                            columns=[f"PC{i+1}" for i in range(len(features))])
    loadings.to_csv(OUT / "pca_loadings.csv")
    # reference structure for later comparison (correlation + principal subspace)
    np.save(OUT / "corr_matrix.npy", corr.to_numpy())
    np.save(OUT / "pca_components.npy", pca.components_)  # rows = PCs
    print(json.dumps({"rows": len(df), "features": len(features), "missing": int(df.isna().sum().sum()),
                      "pc1_2_ratio": float(evr.loc[1, "cumulative_ratio"])}, indent=2))

if __name__ == "__main__":
    main()
