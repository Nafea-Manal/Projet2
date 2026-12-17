"""Sensibilite au nombre de composantes et correlations faibles puis fortes (Projet 01).

Trois parties (option --partie) :

  k            Le classement des methodes selon la distance entre sous-espaces depend-il de la dimension k
               comparee ? Chaque methode est appliquee une fois par situation et la distance entre
               projecteurs est calculee pour k = 1, 2, ..., kmax.
  ncp          Les resultats de l'ACP iterative dependent-ils du nombre de dimensions ncp utilise pour
               imputer ? ncp est fixe (sans validation) sur une grille ; NRMSE, ecart de correlation et
               distance entre sous-espaces sont mesures pour chaque valeur.
  correlation  Plan controle sur D7 : deux sous-ensembles de 10 variables, l'un choisi pour avoir des
               correlations faibles (D7_faible), l'autre des correlations fortes (D7_fort). Meme nombre de
               variables, memes lignes : seule la force des correlations change.

Exemples (a lancer depuis la racine du depot) :
  python code/sensibilite.py --jeu D2 --partie toutes --rapide        # test de bon fonctionnement
  python code/sensibilite.py --jeu D1 --partie k
  python code/sensibilite.py --jeu D1 --partie ncp
  python code/sensibilite.py --jeu D2 --partie toutes
  python code/sensibilite.py --jeu D7 --partie toutes --max-lignes 2000 --n-arbres 20
  python code/sensibilite.py --analyse                                # tableaux et figures (resultats/sensibilite/)

Si un calcul est interrompu : relancer la meme commande avec --reprendre.
Le protocole (separation par groupes avant tout traitement, masques, graines, indicateurs) est celui de
code/run_experiences.py ; les fonctions sont reutilisees.
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donnees
from outils_imputation import (METHODES, MECANISMES, faire_masque, creer_imputeur, ACPIterative,
                               erreur_cellules_masquees, deformation_structure, k_variance, distance_sous_espaces)
from run_experiences import separer, PILOTE_MAR, GRAINE_ECHANTILLON

warnings.filterwarnings("ignore")
RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "resultats" / "sensibilite"
TAUX = [0.15, 0.30]
GRILLE_NCP = {"D1": [1, 2, 3, 4, 5, 6, 8, 10], "D2": [1, 2, 3, 4, 5, 6, 7],
              "D7": [1, 2, 3, 5, 8, 12, 20], "D7_faible": [1, 2, 3, 5, 7, 9], "D7_fort": [1, 2, 3, 5, 7, 9]}


# ------------------------------------------------------------------------------------------
def charger_jeu(jeu, max_lignes):
    """Retourne X (array), noms, groupes. Gere le sous-echantillon par groupes (comme run_experiences)."""
    base = "D7" if jeu.startswith("D7") else jeu
    Xdf, ydf, groupes, meta, audit = donnees.charger(base)
    if max_lignes and max_lignes < len(Xdf):
        rng = np.random.default_rng(GRAINE_ECHANTILLON)
        ug = np.unique(groupes); rng.shuffle(ug)
        tailles = pd.Series(groupes).value_counts()
        gardes, n = [], 0
        for g in ug:
            gardes.append(g); n += int(tailles[g])
            if n >= max_lignes:
                break
        sel = np.isin(groupes, gardes)
        Xdf, groupes = Xdf[sel].reset_index(drop=True), groupes[sel]
    return Xdf, groupes


def correlation_moyenne(X):
    C = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    iu = np.triu_indices_from(C, k=1)
    return float(C[iu].mean())


def sous_ensemble(X, p, mode):
    """Choix glouton de p variables : correlations moyennes les plus fortes (mode 'fort') ou les plus faibles ('faible')."""
    C = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    np.fill_diagonal(C, 0.0)
    m = C.shape[0]
    f = np.argmax if mode == "fort" else np.argmin
    sel = [int(f(C.mean(1)))]
    while len(sel) < p:
        reste = [j for j in range(m) if j not in sel]
        sel.append(reste[int(f([C[j, sel].mean() for j in reste]))])
    return sel


def preparer(jeu, max_lignes):
    Xdf, groupes = charger_jeu(jeu, max_lignes)
    info = {}
    if jeu in ("D7_faible", "D7_fort"):
        mode = jeu.split("_")[1]
        sel = sous_ensemble(Xdf.to_numpy(float), 10, mode)
        Xdf = Xdf.iloc[:, sel]
        info["variables"] = list(Xdf.columns)
    A = Xdf.to_numpy(float)
    info["correlation_absolue_moyenne"] = correlation_moyenne(A)
    info["n_lignes"], info["p"] = A.shape
    return A, list(Xdf.columns), groupes, info


def contexte(A, noms, groupes, jeu, meca, taux, seed):
    tr, te = separer(groupes, seed)
    Xtr, Xte = A[tr], A[te]
    pilote = PILOTE_MAR.get(jeu.split("_")[0])
    m_tr = faire_masque(Xtr, taux, meca, np.random.default_rng(seed + 1000), noms, pilote)
    m_te = faire_masque(Xte, taux, meca, np.random.default_rng(seed + 2000), noms, pilote)
    Xtr_o, Xte_o = Xtr.copy(), Xte.copy()
    Xtr_o[m_tr] = np.nan; Xte_o[m_te] = np.nan
    return Xtr, Xte, Xtr_o, Xte_o, m_tr, m_te


def lancer_boucle(chemin, cles_deja, taches, executer, reprendre):
    lignes = pd.read_csv(chemin).to_dict("records") if (reprendre and chemin.exists()) else []
    deja = {tuple(l[c] for c in cles_deja) for l in lignes}
    total = len(taches)
    for i, tache in enumerate(taches, 1):
        cle = tuple(tache[c] for c in cles_deja)
        if cle in deja:
            continue
        t = time.time()
        res = executer(tache)
        lignes.extend(res)
        pd.DataFrame(lignes).to_csv(chemin, index=False)
        print(f"[{i}/{total}] " + " ".join(f"{k}={v}" for k, v in tache.items()) + f" ({time.time() - t:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------
def partie_k(jeu, A, noms, groupes, a, dossier):
    p = A.shape[1]
    kmax = min(p - 1, 10)
    ks = list(range(1, kmax + 1))

    def executer(t):
        Xtr, Xte, Xtr_o, Xte_o, m_tr, m_te = contexte(A, noms, groupes, jeu, t["mecanisme"], t["taux"], t["graine"])
        imp, _ = creer_imputeur(t["methode"], Xtr_o, t["graine"], {"n_arbres": a.n_arbres})
        Xtr_i = imp.fit_transform(Xtr_o); Xte_i = imp.transform(Xte_o)
        ligne = dict(t, jeu=jeu, k70=k_variance(Xtr), nrmse_test=erreur_cellules_masquees(Xte, Xte_i, m_te)["nrmse"])
        ligne.update(distance_sous_espaces(Xtr, Xtr_i, ks))
        return [ligne]

    taches = [dict(methode=m, mecanisme=me, taux=ta, graine=s) for m in a.methodes for me in a.mecanismes
              for ta in a.taux for s in range(a.graines)]
    lancer_boucle(dossier / "sensibilite_k.csv", ["methode", "mecanisme", "taux", "graine"], taches, executer, a.reprendre)


def partie_ncp(jeu, A, noms, groupes, a, dossier):
    grille = [s for s in GRILLE_NCP[jeu] if s < A.shape[1]]

    def executer(t):
        Xtr, Xte, Xtr_o, Xte_o, m_tr, m_te = contexte(A, noms, groupes, jeu, t["mecanisme"], t["taux"], t["graine"])
        imp = ACPIterative(t["ncp"], regularise=(t["methode"] == "acp_iterative_reg"))
        Xtr_i = imp.fit_transform(Xtr_o); Xte_i = imp.transform(Xte_o)
        k70 = k_variance(Xtr)
        ligne = dict(t, jeu=jeu, k70=k70, nrmse_test=erreur_cellules_masquees(Xte, Xte_i, m_te)["nrmse"],
                     corr_frobenius=deformation_structure(Xtr, Xtr_i)["corr_frobenius"],
                     dist_proj_k70=distance_sous_espaces(Xtr, Xtr_i, [k70])[f"dist_projecteurs_k{k70}"])
        return [ligne]

    taches = [dict(methode=m, ncp=s, mecanisme=me, taux=ta, graine=g) for m in ("acp_iterative_reg", "acp_iterative")
              for s in grille for me in a.mecanismes for ta in a.taux for g in range(a.graines)]
    lancer_boucle(dossier / "sensibilite_ncp.csv", ["methode", "ncp", "mecanisme", "taux", "graine"], taches, executer, a.reprendre)


def partie_correlation(jeu, A, noms, groupes, a, dossier):
    def executer(t):
        Xtr, Xte, Xtr_o, Xte_o, m_tr, m_te = contexte(A, noms, groupes, jeu, t["mecanisme"], t["taux"], t["graine"])
        imp, _ = creer_imputeur(t["methode"], Xtr_o, t["graine"], {"n_arbres": a.n_arbres})
        Xtr_i = imp.fit_transform(Xtr_o); Xte_i = imp.transform(Xte_o)
        k70 = k_variance(Xtr)
        ligne = dict(t, jeu=jeu, k70=k70, nrmse_test=erreur_cellules_masquees(Xte, Xte_i, m_te)["nrmse"],
                     corr_frobenius=deformation_structure(Xtr, Xtr_i)["corr_frobenius"],
                     dist_proj_k70=distance_sous_espaces(Xtr, Xtr_i, [k70])[f"dist_projecteurs_k{k70}"])
        return [ligne]

    taches = [dict(methode=m, mecanisme=me, taux=ta, graine=s) for m in a.methodes for me in a.mecanismes
              for ta in a.taux for s in range(a.graines)]
    lancer_boucle(dossier / "resultats_bruts.csv", ["methode", "mecanisme", "taux", "graine"], taches, executer, a.reprendre)


# ------------------------------------------------------------------------------------------
def analyser():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    L = {"median": "Médiane", "knn": "kNN", "missforest_like": "missForest-like", "acp_iterative": "ACP itér.", "acp_iterative_reg": "ACP itér. rég."}
    col = {"median": "#7f7f7f", "knn": "#2ca02c", "missforest_like": "#1f4e79", "acp_iterative": "#d62728", "acp_iterative_reg": "#ff7f0e"}
    out = SORTIE
    # ---- partie k
    fk = sorted(out.glob("*/sensibilite_k.csv"))
    if fk:
        d = pd.concat([pd.read_csv(f) for f in fk], ignore_index=True)
        kcols = sorted([c for c in d.columns if c.startswith("dist_projecteurs_k")], key=lambda c: int(c.split("_k")[1]))
        jeux = sorted(d.jeu.unique())
        fig, ax = plt.subplots(1, len(jeux), figsize=(2.4 * len(jeux) + 1, 2.6), squeeze=False)
        lignes = []
        for i, j in enumerate(jeux):
            dj = d[d.jeu == j]
            kcols_j = [c for c in kcols if dj[c].notna().any()]      # chaque jeu a sa propre dimension maximale
            moy = dj.groupby("methode")[kcols_j].mean()
            for m in moy.index:
                ax[0][i].plot([int(c.split("_k")[1]) for c in kcols_j], moy.loc[m].values, marker="o", ms=3, color=col[m], label=L[m], lw=1.1)
            ax[0][i].set_title(j); ax[0][i].set_xlabel("dimension k du sous-espace comparé"); ax[0][i].set_yscale("log")
            k70 = int(dj.k70.iloc[0]); ax[0][i].axvline(k70, color="k", ls=":", lw=0.8)
            # meilleure methode selon k, par situation
            g = dj.groupby(["mecanisme", "taux", "methode"])[kcols_j].mean()
            for (me, ta), gg in g.groupby(level=[0, 1]):
                gg = gg.droplevel([0, 1])
                gagnants = {int(c.split("_k")[1]): gg[c].idxmin() for c in kcols_j}
                ref = gagnants[k70] if k70 in gagnants else None
                lignes.append({"jeu": j, "mecanisme": me, "taux": ta, "k70": k70, "gagnant_k70": ref,
                               "gagnants_par_k": json.dumps(gagnants), "meme_gagnant_pour_tous_k": len(set(gagnants.values())) == 1,
                               "part_des_k_avec_meme_gagnant_que_k70": float(np.mean([v == ref for v in gagnants.values()]))})
        ax[0][0].set_ylabel("distance entre sous-espaces"); ax[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(out / "sensibilite_k.png", dpi=200); plt.close(fig)
        t = pd.DataFrame(lignes); t.to_csv(out / "sensibilite_k_gagnants.csv", index=False)
        print("\n== Sensibilité à la dimension k du sous-espace comparé")
        print(t.groupby("jeu")[["meme_gagnant_pour_tous_k", "part_des_k_avec_meme_gagnant_que_k70"]].mean().round(2).to_string())
    # ---- partie ncp
    fn = sorted(out.glob("*/sensibilite_ncp.csv"))
    if fn:
        d = pd.concat([pd.read_csv(f) for f in fn], ignore_index=True)
        jeux = sorted(d.jeu.unique())
        fig, ax = plt.subplots(3, len(jeux), figsize=(2.4 * len(jeux) + 1, 6.2), squeeze=False)
        res = d.groupby(["jeu", "methode", "ncp"])[["nrmse_test", "corr_frobenius", "dist_proj_k70"]].mean().reset_index()
        res.to_csv(out / "sensibilite_ncp_resume.csv", index=False)
        ref = None
        try:
            ref = pd.read_csv(RACINE / "resultats" / "analyse" / "tableau_agrege.csv")
        except Exception:
            pass
        noms = {"nrmse_test": "NRMSE (test)", "corr_frobenius": "écart de corrélation", "dist_proj_k70": "distance sous-espaces (k70)"}
        for i, j in enumerate(jeux):
            for r, c in enumerate(noms):
                for m in ("acp_iterative_reg", "acp_iterative"):
                    x = res[(res.jeu == j) & (res.methode == m)]
                    ax[r][i].plot(x.ncp, x[c], marker="o", ms=3, color=col[m], label=L[m], lw=1.1)
                if ref is not None and j in ref.jeu.values:
                    rr = ref[(ref.jeu == j) & (ref.methode == "missforest_like") & (ref.taux.isin(sorted(d.taux.unique())))]
                    cm = {"nrmse_test": "nrmse_test_mean", "corr_frobenius": "corr_frobenius_mean", "dist_proj_k70": "dist_proj_k70_mean"}[c]
                    if len(rr):
                        ax[r][i].axhline(rr[cm].mean(), color=col["missforest_like"], ls="--", lw=1, label="missForest-like")
                ax[r][i].set_yscale("log" if c != "nrmse_test" else "linear")
                if r == 0: ax[r][i].set_title(j)
                if i == 0: ax[r][i].set_ylabel(noms[c])
                if r == 2: ax[r][i].set_xlabel("nombre de dimensions ncp")
        ax[0][0].legend(fontsize=6)
        fig.tight_layout(); fig.savefig(out / "sensibilite_ncp.png", dpi=200); plt.close(fig)
        print("\n== Sensibilité au nombre de dimensions ncp de l'ACP itérative (moyenne sur les situations)")
        for j in jeux:
            for m in ("acp_iterative_reg", "acp_iterative"):
                x = res[(res.jeu == j) & (res.methode == m)].sort_values("nrmse_test")
                print(f"  {j} {m}: meilleur ncp pour la NRMSE = {int(x.iloc[0].ncp)} (NRMSE {x.iloc[0].nrmse_test:.3f}) ; pire = {int(x.iloc[-1].ncp)} ({x.iloc[-1].nrmse_test:.3f})")
    # ---- partie correlation
    fc = [out / j / "resultats_bruts.csv" for j in ("D7_faible", "D7_fort") if (out / j / "resultats_bruts.csv").exists()]
    if fc:
        d = pd.concat([pd.read_csv(f) for f in fc], ignore_index=True)
        infos = {j: json.loads((out / j / "journal_sensibilite.json").read_text(encoding="utf-8")) for j in ("D7_faible", "D7_fort") if (out / j / "journal_sensibilite.json").exists()}
        t = d.groupby(["jeu", "methode"])[["nrmse_test", "corr_frobenius", "dist_proj_k70"]].mean().round(3)
        t.to_csv(out / "correlation_faible_forte.csv")
        print("\n== Corrélations faibles puis fortes (D7, 10 variables)")
        for j, inf in infos.items():
            print(f"  {j}: corrélation absolue moyenne = {inf['correlation_absolue_moyenne']:.3f}")
        print(t.unstack(0).round(3).to_string())
    print("\nFichiers ecrits dans", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeu", choices=["D1", "D2", "D7"])
    ap.add_argument("--partie", choices=["k", "ncp", "correlation", "toutes"], default="toutes")
    ap.add_argument("--graines", type=int, default=5)
    ap.add_argument("--methodes", nargs="+", default=METHODES, choices=METHODES)
    ap.add_argument("--mecanismes", nargs="+", default=MECANISMES, choices=MECANISMES)
    ap.add_argument("--taux", nargs="+", type=float, default=TAUX)
    ap.add_argument("--max-lignes", type=int, default=None)
    ap.add_argument("--n-arbres", type=int, default=50)
    ap.add_argument("--rapide", action="store_true", help="1 graine, taux 30 %%, MCAR")
    ap.add_argument("--reprendre", action="store_true")
    ap.add_argument("--analyse", action="store_true", help="tableaux et figures a partir des resultats existants")
    a = ap.parse_args()
    if a.analyse:
        analyser(); return
    if not a.jeu:
        ap.error("--jeu est requis (sauf avec --analyse)")
    if a.rapide:
        a.graines, a.taux, a.mecanismes = 1, [0.30], ["MCAR"]
    parties = ["k", "ncp"] + (["correlation"] if a.jeu == "D7" else []) if a.partie == "toutes" else [a.partie]
    if "correlation" in parties and a.jeu != "D7":
        ap.error("la partie 'correlation' se lance avec --jeu D7")
    for partie in parties:
        cibles = ["D7_faible", "D7_fort"] if partie == "correlation" else [a.jeu]
        for jeu in cibles:
            A, noms, groupes, info = preparer(jeu, a.max_lignes)
            dossier = SORTIE / jeu
            dossier.mkdir(parents=True, exist_ok=True)
            (dossier / "journal_sensibilite.json").write_text(json.dumps(dict(info, partie=partie, graines=a.graines, taux=a.taux,
                                                              mecanismes=a.mecanismes, max_lignes=a.max_lignes), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n=== {jeu} : partie {partie} (p = {A.shape[1]}, n = {A.shape[0]}, corrélation absolue moyenne = {info['correlation_absolue_moyenne']:.3f})")
            {"k": partie_k, "ncp": partie_ncp, "correlation": partie_correlation}[partie](jeu, A, noms, groupes, a, dossier)


if __name__ == "__main__":
    main()