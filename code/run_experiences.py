"""Experiences d'imputation : masquage, imputation, evaluation (Projet 01).

Exemples (a lancer depuis la racine du depot) :
  python code/run_experiences.py --jeu D1                      # D1 complet : 5 graines
  python code/run_experiences.py --jeu D2
  python code/run_experiences.py --jeu D7 --max-lignes 3000    # D7 est volumineux : sous-echantillon
  python code/run_experiences.py --jeu D1 --rapide             # test rapide (1 graine, 15 %, MCAR)
  python code/run_experiences.py --jeu D1 --reprendre          # reprend apres une interruption

Protocole (conforme au cahier des charges) :
  1. separation apprentissage / test AVANT tout nettoyage, standardisation ou ACP, par groupes
     (les doublons exacts, et pour D7 les memes materiaux, ne sont jamais separes) ;
  2. masquage de 5 %, 15 %, 30 % des cellules (MCAR, MAR, MNAR) sur apprentissage et test ;
  3. memes partitions, memes masques et memes graines pour toutes les methodes ;
  4. hyperparametres regles sur l'apprentissage seul (cellules observees puis cachees) ;
  5. imputation de l'apprentissage (transductive), puis du test avec les parametres appris sur
     l'apprentissage (inductive) ;
  6. evaluation : cellules masquees, structure (correlations, variances), sous-espace principal,
     utilite predictive de la cible (Ridge, foret aleatoire) sur le test independant.
"""
from __future__ import annotations
import argparse, json, platform, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donnees
from outils_imputation import (METHODES, MECANISMES, faire_masque, creer_imputeur,
                               erreur_cellules_masquees, deformation_structure, k_variance,
                               distance_sous_espaces)

warnings.filterwarnings("ignore")
RACINE = Path(__file__).resolve().parents[1]
TAUX = [0.05, 0.15, 0.30]
PILOTE_MAR = {"D1": "alcohol", "D2": "age_jours", "D7": None}
GRAINE_ECHANTILLON = 12345


def predire_cible(X_tr, y_tr, X_te, y_te, seed):
    """Ridge (alpha choisi par validation croisee interne) et foret aleatoire (taille minimale des
    feuilles choisie sur 20 % de l'apprentissage) ; evaluation sur le test independant."""
    sortie = {}
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(X_tr, y_tr)
    p = ridge.predict(X_te)
    sortie["ridge_mae"] = float(mean_absolute_error(y_te, p))
    sortie["ridge_rmse"] = float(np.sqrt(mean_squared_error(y_te, p)))
    rng = np.random.default_rng(seed + 99)
    idx = rng.permutation(len(X_tr))
    nv = max(1, int(0.2 * len(idx)))
    va, tr = idx[:nv], idx[nv:]
    meilleur, err = None, np.inf
    for leaf in (1, 3, 5):
        rf = RandomForestRegressor(100, min_samples_leaf=leaf, max_features=0.5, random_state=seed, n_jobs=-1)
        rf.fit(X_tr[tr], y_tr[tr])
        e = mean_squared_error(y_tr[va], rf.predict(X_tr[va]))
        if e < err:
            meilleur, err = leaf, e
    rf = RandomForestRegressor(100, min_samples_leaf=meilleur, max_features=0.5, random_state=seed, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    p = rf.predict(X_te)
    sortie["rf_mae"] = float(mean_absolute_error(y_te, p))
    sortie["rf_rmse"] = float(np.sqrt(mean_squared_error(y_te, p)))
    sortie["rf_min_samples_leaf"] = meilleur
    return sortie


def separer(groupes, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr, te = next(gss.split(np.zeros(len(groupes)), groups=groupes))
    return tr, te


def une_execution(jeu, X, y, noms, groupes, methode, meca, taux, seed, cfg):
    tr, te = separer(groupes, seed)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    pilote = PILOTE_MAR.get(jeu)
    m_tr = faire_masque(Xtr, taux, meca, np.random.default_rng(seed + 1000), noms, pilote)
    m_te = faire_masque(Xte, taux, meca, np.random.default_rng(seed + 2000), noms, pilote)
    Xtr_o, Xte_o = Xtr.copy(), Xte.copy()
    Xtr_o[m_tr] = np.nan
    Xte_o[m_te] = np.nan
    t0 = time.time()
    imp, hyper = creer_imputeur(methode, Xtr_o, seed, cfg)
    Xtr_i = imp.fit_transform(Xtr_o)
    Xte_i = imp.transform(Xte_o)
    duree = time.time() - t0
    ks = sorted({2, k_variance(Xtr)})
    ligne = {"jeu": jeu, "methode": methode, "mecanisme": meca, "taux": taux, "graine": seed,
             "n_train": len(tr), "n_test": len(te),
             "taux_reel_train": float(m_tr.mean()), "taux_reel_test": float(m_te.mean()),
             "k_variance70": ks[-1], "duree_imputation_s": round(duree, 2)}
    ligne.update({f"hyper_{k}": v for k, v in hyper.items()})
    e_tr = erreur_cellules_masquees(Xtr, Xtr_i, m_tr)
    e_te = erreur_cellules_masquees(Xte, Xte_i, m_te)
    ligne.update({"nrmse_train": e_tr["nrmse"], "nmae_train": e_tr["nmae"],
                  "nrmse_test": e_te["nrmse"], "nmae_test": e_te["nmae"]})
    ligne.update(deformation_structure(Xtr, Xtr_i))
    ligne.update(distance_sous_espaces(Xtr, Xtr_i, ks))
    if not cfg.get("sans_prediction"):
        ligne.update(predire_cible(Xtr_i, ytr, Xte_i, yte, seed))
    return ligne


def reference_complete(jeu, X, y, groupes, seed):
    """Plafond de performance : prediction de la cible sur donnees completes (aucun masquage)."""
    tr, te = separer(groupes, seed)
    ligne = {"jeu": jeu, "methode": "donnees_completes", "mecanisme": "aucun", "taux": 0.0, "graine": seed}
    ligne.update(predire_cible(X[tr], y[tr], X[te], y[te], seed))
    return ligne


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeu", required=True, choices=list(donnees.CHARGEURS))
    ap.add_argument("--graines", type=int, default=5, help="nombre de graines (minimum 5 pour le rendu final)")
    ap.add_argument("--methodes", nargs="+", default=METHODES, choices=METHODES)
    ap.add_argument("--mecanismes", nargs="+", default=MECANISMES, choices=MECANISMES)
    ap.add_argument("--taux", nargs="+", type=float, default=TAUX)
    ap.add_argument("--max-lignes", type=int, default=None, help="sous-echantillon par groupes (utile pour D7)")
    ap.add_argument("--n-arbres", type=int, default=50, help="arbres de missforest_like")
    ap.add_argument("--sans-prediction", action="store_true")
    ap.add_argument("--rapide", action="store_true", help="1 graine, taux 15 %%, MCAR : test de bon fonctionnement")
    ap.add_argument("--reprendre", action="store_true")
    ap.add_argument("--sortie", default=None)
    a = ap.parse_args()
    if a.rapide:
        a.graines, a.taux, a.mecanismes = 1, [0.15], ["MCAR"]

    Xdf, ydf, groupes, meta, audit = donnees.charger(a.jeu)
    if a.max_lignes and a.max_lignes < len(Xdf):
        rng = np.random.default_rng(GRAINE_ECHANTILLON)
        ug = np.unique(groupes)
        rng.shuffle(ug)
        gardes, n = [], 0
        tailles = pd.Series(groupes).value_counts()
        for g in ug:
            gardes.append(g)
            n += int(tailles[g])
            if n >= a.max_lignes:
                break
        sel = np.isin(groupes, gardes)
        audit["sous_echantillon"] = {"lignes_gardees": int(sel.sum()), "graine": GRAINE_ECHANTILLON,
                                     "methode": "tirage de groupes entiers"}
        Xdf, ydf, groupes = Xdf[sel].reset_index(drop=True), ydf[sel].reset_index(drop=True), groupes[sel]
    noms = list(Xdf.columns)
    X, y = Xdf.to_numpy(float), ydf.to_numpy(float)

    sortie = Path(a.sortie) if a.sortie else RACINE / "resultats" / "experiences" / donnees.NOMS[a.jeu]
    sortie.mkdir(parents=True, exist_ok=True)
    chemin = sortie / "resultats_bruts.csv"
    graines = list(range(a.graines))
    cfg = {"n_arbres": a.n_arbres, "sans_prediction": a.sans_prediction}

    deja, lignes = set(), []
    if a.reprendre and chemin.exists():
        ancien = pd.read_csv(chemin)
        lignes = ancien.to_dict("records")
        deja = set(zip(ancien.methode, ancien.mecanisme, ancien.taux.round(4), ancien.graine))

    journal = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "audit": audit,
               "parametres": {"graines": graines, "taux": a.taux, "mecanismes": a.mecanismes,
                              "methodes": a.methodes, "test_size": 0.25, "separation": "GroupShuffleSplit",
                              "pilote_MAR": PILOTE_MAR.get(a.jeu), "n_arbres_missforest_like": a.n_arbres,
                              "prediction": not a.sans_prediction},
               "traitements": ["Aucune modification des fichiers originaux (lecture seule).",
                               "Cible exclue de l'ACP et de l'imputation (utilisee seulement pour la prediction).",
                               "Masquage applique apres la separation apprentissage/test, sur les cellules numeriques.",
                               "Valeurs vraies conservees uniquement pour l'evaluation."],
               "environnement": {"python": platform.python_version(), "numpy": np.__version__,
                                 "pandas": pd.__version__, "scikit-learn": sklearn.__version__}}
    (sortie / "journal_traitements.json").write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    if not any(l.get("methode") == "donnees_completes" for l in lignes) and not a.sans_prediction:
        for s in graines:
            lignes.append(reference_complete(a.jeu, X, y, groupes, s))
        pd.DataFrame(lignes).to_csv(chemin, index=False)

    total = len(a.methodes) * len(a.mecanismes) * len(a.taux) * len(graines)
    fait = 0
    for methode in a.methodes:
        for meca in a.mecanismes:
            for taux in a.taux:
                for s in graines:
                    fait += 1
                    if (methode, meca, round(taux, 4), s) in deja:
                        continue
                    t = time.time()
                    ligne = une_execution(a.jeu, X, y, noms, groupes, methode, meca, taux, s, cfg)
                    lignes.append(ligne)
                    pd.DataFrame(lignes).to_csv(chemin, index=False)
                    print(f"[{fait}/{total}] {methode:18s} {meca:5s} {taux:.2f} graine={s} "
                          f"nrmse_test={ligne['nrmse_test']:.3f} corr={ligne['corr_frobenius']:.3f} "
                          f"({time.time() - t:.0f}s)", flush=True)
    print("Resultats :", chemin)


if __name__ == "__main__":
    main()
