"""Agregation des resultats et comparaison de criteres de selection de la methode d'imputation.

Lit  resultats/experiences/<jeu>/resultats_bruts.csv  (produit par run_experiences.py) et ecrit,
dans  resultats/analyse/ :
  tableau_agrege.csv         moyenne et ecart type sur les graines, par (jeu, methode, mecanisme, taux)
  selection_criteres.csv     methode choisie par chaque critere, dans chaque situation
  regret_criteres.csv        perte d'utilite predictive (en %) de chaque critere par rapport au meilleur choix
  figures/<jeu>.png          indicateurs en fonction du taux de valeurs manquantes

Criteres compares (une situation = un jeu, un mecanisme, un taux) :
  erreur      methode de plus faible NRMSE sur les cellules masquees (test)
  structure   methode qui deforme le moins les correlations et le sous-espace principal
  combine     moyenne ponderee des deux (poids alpha pour l'erreur) : critere propose par le projet
Chaque indicateur est d'abord ramene entre 0 (meilleure methode de la situation) et 1 (pire).
L'utilite predictive de reference est la moyenne des RMSE Ridge et foret aleatoire sur la cible.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
CLES = ["jeu", "mecanisme", "taux"]
INDICATEURS = ["nrmse_test", "corr_frobenius", "dist_proj_k70", "ecart_variance_abs", "ridge_rmse", "rf_rmse"]


def lire(entree: Path) -> pd.DataFrame:
    fichiers = sorted(entree.glob("*/resultats_bruts.csv"))
    if not fichiers:
        raise SystemExit(f"Aucun resultats_bruts.csv dans {entree}")
    df = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    colonnes = [c for c in df.columns if c.startswith("dist_projecteurs_k")]
    def dist70(r):
        c = f"dist_projecteurs_k{int(r['k_variance70'])}" if pd.notna(r.get("k_variance70")) else None
        return r[c] if c in df.columns else np.nan
    df["dist_proj_k70"] = df.apply(dist70, axis=1)
    return df


def normaliser(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn) if mx > mn else s * 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entree", default=str(RACINE / "resultats" / "experiences"))
    ap.add_argument("--sortie", default=str(RACINE / "resultats" / "analyse"))
    ap.add_argument("--alpha", type=float, default=0.5, help="poids de l'erreur dans le critere combine")
    ap.add_argument("--sans-figures", action="store_true")
    a = ap.parse_args()
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    df = lire(Path(a.entree))
    ref = df[df.methode == "donnees_completes"]
    df = df[df.methode != "donnees_completes"]

    present = [c for c in INDICATEURS if c in df.columns]
    agg = df.groupby(CLES + ["methode"])[present].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.reset_index()
    agg["n_graines"] = df.groupby(CLES + ["methode"]).graine.nunique().values
    agg.to_csv(sortie / "tableau_agrege.csv", index=False)
    if len(ref):
        ref.groupby("jeu")[[c for c in ("ridge_rmse", "rf_rmse") if c in ref.columns]].mean().to_csv(
            sortie / "reference_donnees_completes.csv")

    lignes, regrets = [], []
    for cle, g in agg.groupby(CLES):
        g = g.set_index("methode")
        if len(g) < 2:
            continue
        err = normaliser(g["nrmse_test_mean"])
        struct = (normaliser(g["corr_frobenius_mean"]) + normaliser(g["dist_proj_k70_mean"])) / 2
        comb = a.alpha * err + (1 - a.alpha) * struct
        choix = {"erreur": err.idxmin(), "structure": struct.idxmin(), "combine": comb.idxmin()}
        util = None
        if {"ridge_rmse_mean", "rf_rmse_mean"} <= set(g.columns):
            util = (g["ridge_rmse_mean"] + g["rf_rmse_mean"]) / 2
            if util.notna().any():
                choix["meilleure_utilite_predictive"] = util.idxmin()
            else:
                util = None   # jeu lance avec --sans-prediction (ex. D7) : pas de critere predictif
        lignes.append(dict(zip(CLES, cle), **choix))
        if util is not None:
            best = util.min()
            for crit in ("erreur", "structure", "combine"):
                regrets.append(dict(zip(CLES, cle), critere=crit, methode_choisie=choix[crit],
                                    regret_pct=100 * (util[choix[crit]] - best) / best))
            regrets.append(dict(zip(CLES, cle), critere="choix_au_hasard", methode_choisie="(moyenne)",
                                regret_pct=100 * (util.mean() - best) / best))
    sel = pd.DataFrame(lignes)
    sel.to_csv(sortie / "selection_criteres.csv", index=False)
    if regrets:
        reg = pd.DataFrame(regrets)
        reg.to_csv(sortie / "regret_criteres.csv", index=False)
        resume = reg.groupby(["jeu", "critere"]).regret_pct.agg(["mean", "max", "count"]).round(3)
        print("\nPerte d'utilite predictive (%) par rapport au meilleur choix, moyenne sur les situations :")
        print(resume.to_string())
    if len(sel):
        print("\nSelections par critere :")
        print(sel.to_string(index=False))

    if not a.sans_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        (sortie / "figures").mkdir(exist_ok=True)
        titres = {"nrmse_test_mean": "NRMSE (cellules masquees, test)", "corr_frobenius_mean": "Ecart de correlation (Frobenius)",
                  "dist_proj_k70_mean": "Distance entre sous-espaces (k70)", "rf_rmse_mean": "RMSE cible (foret aleatoire)"}
        for jeu, gj in agg.groupby("jeu"):
            meca = sorted(gj.mecanisme.unique())
            cols = [c for c in titres if c in gj.columns]
            fig, axes = plt.subplots(len(cols), len(meca), figsize=(3.6 * len(meca), 2.6 * len(cols)), squeeze=False, sharex=True)
            for i, c in enumerate(cols):
                for j, m in enumerate(meca):
                    ax = axes[i][j]
                    for methode, gm in gj[gj.mecanisme == m].groupby("methode"):
                        gm = gm.sort_values("taux")
                        ax.errorbar(gm.taux * 100, gm[c], yerr=gm[c.replace("_mean", "_std")].fillna(0), marker="o", ms=3, lw=1, capsize=2, label=methode)
                    if i == 0:
                        ax.set_title(m)
                    if j == 0:
                        ax.set_ylabel(titres[c], fontsize=7)
                    if i == len(cols) - 1:
                        ax.set_xlabel("% de valeurs manquantes")
                    ax.grid(alpha=0.3)
            axes[0][0].legend(fontsize=6)
            fig.suptitle(jeu)
            fig.tight_layout()
            fig.savefig(sortie / "figures" / f"{jeu}.png", dpi=130)
            plt.close(fig)
    print("\nFichiers ecrits dans", sortie)


if __name__ == "__main__":
    main()