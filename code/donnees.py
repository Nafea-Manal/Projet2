"""Chargement et audit des trois jeux de donnees (D1, D2, D7).

Les fichiers originaux ne sont JAMAIS modifies : ils sont lus puis copies en memoire.
Chaque chargeur renvoie :
  X       DataFrame des variables explicatives numeriques (utilisees dans l'ACP et l'imputation)
  y       Series de la cible (jamais utilisee dans l'ACP ni dans l'imputation)
  groupes tableau d'entiers : les lignes d'un meme groupe ne sont jamais separees entre
          apprentissage et test (doublons exacts ; materiaux identiques pour D7)
  meta    DataFrame de metadonnees (ex. type de vin), hors ACP
  audit   dictionnaire de controle qualite, ecrit ensuite dans le journal des traitements
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "Donnees"

DOSSIERS = {
    "D1": DONNEES / "D1_Wine_Quality" / "fichiers_originaux",
    "D2": DONNEES / "D2_Concrete_Strength" / "fichiers_originaux",
    "D7": DONNEES / "D7_Superconductivity" / "fichiers_originaux",
}
NOMS = {"D1": "D1_Wine_Quality", "D2": "D2_Concrete_Strength", "D7": "D7_Superconductivity"}


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def _groupes_par_ligne(df: pd.DataFrame) -> np.ndarray:
    """Un identifiant de groupe par ligne : deux lignes identiques ont le meme identifiant."""
    h = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return pd.factorize(h)[0]


def _audit(nom, fichiers, X, y, groupes, extra=None):
    a = {
        "jeu": nom,
        "fichiers_sources": {f.name: _sha256(f) for f in fichiers},
        "n_lignes": int(len(X)),
        "n_variables_explicatives": int(X.shape[1]),
        "variables_explicatives": list(X.columns),
        "cible": y.name,
        "valeurs_manquantes_reelles": int(X.isna().sum().sum() + y.isna().sum()),
        "lignes_doublons_exacts": int(X.assign(_y=y.values).duplicated().sum()),
        "n_groupes_(unites_de_separation)": int(len(np.unique(groupes))),
        "variables_constantes": [c for c in X.columns if X[c].nunique() <= 1],
        "variables_non_numeriques": [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])],
    }
    if extra:
        a.update(extra)
    return a


def charger_d1():
    d = DOSSIERS["D1"]
    rouge = pd.read_csv(d / "winequality-red.csv", sep=";")
    blanc = pd.read_csv(d / "winequality-white.csv", sep=";")
    rouge["wine_type"] = "red"
    blanc["wine_type"] = "white"
    df = pd.concat([rouge, blanc], ignore_index=True)
    cible = "quality"
    X = df[[c for c in df.columns if c not in (cible, "wine_type")]].astype(float)
    y = df[cible].astype(float)
    meta = df[["wine_type"]].copy()
    groupes = _groupes_par_ligne(pd.concat([X, meta], axis=1))
    fichiers = [d / "winequality-red.csv", d / "winequality-white.csv"]
    return X, y, groupes, meta, _audit("D1", fichiers, X, y, groupes,
                                       {"n_rouges": int((df.wine_type == "red").sum()),
                                        "n_blancs": int((df.wine_type == "white").sum()),
                                        "remarque": "wine_type = metadonnee, exclue de l'ACP ; la cible quality est exclue de l'ACP"})


def charger_d2():
    d = DOSSIERS["D2"]
    df = pd.read_excel(d / "Concrete_Data.xls")
    # 8 colonnes explicatives + resistance en derniere colonne (noms raccourcis, unites conservees dans le journal)
    noms = ["ciment_kg_m3", "laitier_kg_m3", "cendres_kg_m3", "eau_kg_m3",
            "superplastifiant_kg_m3", "gravier_kg_m3", "sable_kg_m3", "age_jours", "resistance_MPa"]
    originaux = list(df.columns)
    df.columns = noms
    X = df[noms[:-1]].astype(float)
    y = df[noms[-1]].astype(float)
    meta = pd.DataFrame(index=X.index)
    groupes = _groupes_par_ligne(X)
    return X, y, groupes, meta, _audit("D2", [d / "Concrete_Data.xls"], X, y, groupes,
                                       {"noms_originaux_des_colonnes": originaux})


def charger_d7():
    d = DOSSIERS["D7"]
    df = pd.read_csv(d / "train.csv")
    cible = "critical_temp"
    X = df[[c for c in df.columns if c != cible]].astype(float)
    y = df[cible].astype(float)
    meta = pd.DataFrame(index=X.index)
    extra = {}
    groupes = None
    fichiers = [d / "train.csv"]
    chemin_u = d / "unique_m.csv"
    if chemin_u.exists():
        u = pd.read_csv(chemin_u)
        fichiers.append(chemin_u)
        if len(u) == len(df) and np.allclose(u[cible].to_numpy(), y.to_numpy()) and "material" in u.columns:
            groupes = pd.factorize(u["material"])[0]
            extra["groupes"] = "colonne 'material' de unique_m.csv (meme formule chimique = meme groupe)"
            meta["material"] = u["material"].values
    if groupes is None:
        groupes = _groupes_par_ligne(X)
        extra["groupes"] = "doublons exacts (unique_m.csv absent ou non aligne)"
    return X, y, groupes, meta, _audit("D7", fichiers, X, y, groupes, extra)


CHARGEURS = {"D1": charger_d1, "D2": charger_d2, "D7": charger_d7}


def charger(code: str):
    if code not in CHARGEURS:
        raise ValueError(f"Jeu inconnu : {code} (choix : {list(CHARGEURS)})")
    return CHARGEURS[code]()


if __name__ == "__main__":
    import json
    for c in CHARGEURS:
        *_, audit = charger(c)
        print(json.dumps({k: v for k, v in audit.items() if k != "fichiers_sources"}, indent=1, ensure_ascii=False)[:900])
