"""Regression avec et sans projection ACP ; effets sur les cellules non modifiees ; cas d'echec (Projet 01).

Volet 1  La cible est predite (Ridge et foret aleatoire, fonction predire_cible de run_experiences.py)
         a partir de trois representations des donnees imputees :
           sans_acp   variables imputees, sans projection
           acp_k2     scores des 2 premieres composantes principales
           acp_k70    scores des k70 premieres composantes (70 % de variance)
Volet 2  Effets de l'imputation sur ce qui n'a pas ete masque :
           - les cellules observees sont-elles modifiees (effet direct) ?
           - moyennes, ecarts types et axes de l'ACP changent-ils (effet indirect) ? Les memes lignes de test,
             dans leur version vraie, sont projetees sur l'ACP des vraies donnees puis sur celle des donnees
             imputees : seul le repere change, pas les individus ;
           - les lignes de test tres masquees sont-elles moins bien predites que les lignes peu masquees ?

Exemples (a lancer depuis la racine du depot) :
  python code/regression_acp.py --jeu D2 --rapide          # test de bon fonctionnement (dossier D2_rapide)
  python code/regression_acp.py --jeu D2
  python code/regression_acp.py --jeu D1
  python code/regression_acp.py --jeu D7 --max-lignes 2000 --n-arbres 20
  python code/regression_acp.py --analyse                  # tableaux, figures et synthese

Si un calcul est interrompu : relancer la meme commande avec --reprendre.

Protocole : partitions, masques, graines et imputeurs de run_experiences.py. StandardScaler et PCA sont ajustes
sur l'apprentissage impute seul, puis appliques au test. Deux points a connaitre :
  - k70 vient de k_variance(Xtr), donc des vraies valeurs d'apprentissage (jamais du test), comme dans le reste du
    projet. En pratique ces valeurs seraient inconnues ; k70_impute donne la valeur obtenue apres imputation.
  - predire_cible standardise ses entrees avant Ridge : les scores de l'ACP sont donc ramenes a la meme variance.
"""
from __future__ import annotations
import argparse, functools, json, platform, sys, time, warnings
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
import sklearn
from scipy.linalg import orthogonal_procrustes
from scipy.stats import skew
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donnees
import run_experiences as rx
from outils_imputation import (METHODES, MECANISMES, creer_imputeur, erreur_cellules_masquees,
                               deformation_structure, k_variance, distance_sous_espaces)
from sensibilite import contexte, lancer_boucle

warnings.filterwarnings("ignore")
RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "resultats" / "regression_acp"
COMPLET = "donnees_completes"
REPRESENTATIONS = ["sans_acp", "acp_k2", "acp_k70"]
MESURES = ["ridge_mae", "ridge_rmse", "rf_mae", "rf_rmse"]
CLES = ["methode", "mecanisme", "taux", "graine"]
SEUIL_MODIF = 1e-9      # en ecarts types : en dessous, l'ecart releve de l'arrondi numerique


# ------------------------------------------------------------------------------------------
# Calcul
# ------------------------------------------------------------------------------------------
def charger_jeu(jeu, max_lignes):
    """X, y, noms, groupes, audit. Meme sous-echantillon par groupes entiers que run_experiences.py."""
    Xdf, ydf, groupes, _, audit = donnees.charger(jeu)
    if max_lignes and max_lignes < len(Xdf):
        ug = np.unique(groupes)
        np.random.default_rng(rx.GRAINE_ECHANTILLON).shuffle(ug)
        cumul = np.cumsum(pd.Series(groupes).value_counts().loc[ug].to_numpy())
        sel = np.isin(groupes, ug[:np.searchsorted(cumul, max_lignes) + 1])
        Xdf, ydf, groupes = Xdf[sel], ydf[sel], groupes[sel]
        audit["sous_echantillon"] = {"lignes_gardees": int(sel.sum()), "graine": rx.GRAINE_ECHANTILLON,
                                     "methode": "tirage de groupes entiers"}
    return Xdf.to_numpy(float), ydf.to_numpy(float), list(Xdf.columns), groupes, audit


def predire(Xtr, ytr, Xte, yte, seed):
    """predire_cible sans la modifier, en recuperant aussi les predictions (Ridge, puis foret).

    predire_cible ne renvoie que des erreurs moyennes ; on intercepte l'appel a mean_absolute_error."""
    vus, mae = [], rx.mean_absolute_error

    def espion(y, p):
        vus.append(p)
        return mae(y, p)

    with mock.patch.object(rx, "mean_absolute_error", espion):
        erreurs = rx.predire_cible(Xtr, ytr, Xte, yte, seed)
    if len(vus) != 2:
        raise RuntimeError("predire_cible a change : deux predictions (Ridge, foret) attendues")
    return erreurs, {"ridge": vus[0], "rf": vus[1]}


def regressions(Xtr, ytr, Xte, yte, seed, k70):
    """Erreurs de prediction pour les trois representations, et predictions sans ACP."""
    ligne, sans = {}, None
    for rep, k in (("sans_acp", None), ("acp_k2", 2), ("acp_k70", k70)):
        A, B = Xtr, Xte
        if k:
            acp = make_pipeline(StandardScaler(), PCA(n_components=k, svd_solver="full"))
            A, B = acp.fit_transform(Xtr), acp.transform(Xte)      # ajustement sur l'apprentissage seul
        erreurs, pred = predire(A, ytr, B, yte, seed)
        ligne.update({f"{rep}__{c}": v for c, v in erreurs.items()})
        if rep == "sans_acp":
            sans = pred
    return ligne, sans


def effets_non_modifies(Xtr, Xte, Xtr_i, Xte_i, m_tr, m_te, k70):
    sd = np.where(Xtr.std(0) < 1e-12, 1.0, Xtr.std(0))
    r = {}
    # effet direct : cellules observees, avant et apres imputation
    for nom, X, Xi, m in (("train", Xtr, Xtr_i, m_tr), ("test", Xte, Xte_i, m_te)):
        D = np.abs(Xi - X)
        r[f"obs_{nom}_ecart_max"] = float(D[~m].max())
        r[f"obs_{nom}_ecart_moyen"] = float(D[~m].mean())
        r[f"obs_{nom}_ecart_max_sd"] = float((D / sd)[~m].max())
        r[f"obs_{nom}_part_modifiee"] = float(((D / sd)[~m] > SEUIL_MODIF).mean())
    # effet indirect : moyennes, ecarts types, donc valeurs standardisees des cellules observees
    mu1, sd1 = Xtr_i.mean(0), np.where(Xtr_i.std(0) < 1e-12, 1.0, Xtr_i.std(0))
    r["mu_decalage_moyen_sd"] = float((np.abs(mu1 - Xtr.mean(0)) / sd).mean())
    r["mu_decalage_max_sd"] = float((np.abs(mu1 - Xtr.mean(0)) / sd).max())
    r["sd_ratio_moyen"] = float((sd1 / sd).mean())
    r["sd_ecart_relatif_moyen"] = float(np.abs(sd1 / sd - 1).mean())
    dz = np.abs((Xtr - mu1) / sd1 - (Xtr - Xtr.mean(0)) / sd)
    r["z_observees_decalage_moyen"] = float(dz[~m_tr].mean())
    # effet indirect : coordonnees ACP des memes lignes de test, vraies, dans les deux reperes
    vrai = make_pipeline(StandardScaler(), PCA(k70, svd_solver="full")).fit(Xtr)
    impute = make_pipeline(StandardScaler(), PCA(k70, svd_solver="full")).fit(Xtr_i)
    V0, V1 = vrai[-1].components_.T, impute[-1].components_.T
    S0, S1 = vrai.transform(Xte), impute.transform(Xte)
    signes = np.where((V0 * V1).sum(0) < 0, -1.0, 1.0)
    R, _ = orthogonal_procrustes(V1, V0)
    norme = np.linalg.norm(S0, axis=1).mean()
    d_rot = np.linalg.norm(S1 @ R - S0, axis=1) / norme
    r["scores_ecart_signes"] = float((np.linalg.norm(S1 * signes - S0, axis=1) / norme).mean())
    r["scores_ecart_rotation"] = float(d_rot.mean())
    r["scores_ecart_ligne_imputee"] = float((np.linalg.norm(impute.transform(Xte_i) @ R - S0, axis=1) / norme).mean())
    intactes = ~m_te.any(1)
    r["n_test_sans_masque"] = int(intactes.sum())
    r["scores_ecart_rotation_sans_masque"] = float(d_rot[intactes].mean()) if intactes.any() else np.nan
    r["dist_proj_k70"] = distance_sous_espaces(Xtr, Xtr_i, [k70])[f"dist_projecteurs_k{k70}"]
    r["corr_frobenius"] = deformation_structure(Xtr, Xtr_i)["corr_frobenius"]
    return r


def peu_beaucoup(yte, pred, pred_ref, m_te):
    """RMSE des lignes de test peu masquees (au plus la mediane) et tres masquees (au-dessus).

    Sous MAR et MNAR, ces deux groupes n'ont pas les memes valeurs de X. On garde donc, pour les memes lignes,
    l'erreur du modele entraine et teste sur les donnees completes : c'est la reference de comparaison."""
    nb = m_te.sum(1)
    seuil = float(np.median(nb))
    r = {"seuil_cellules_masquees": seuil}
    for groupe, g in (("peu", nb <= seuil), ("beaucoup", nb > seuil)):
        r[f"n_{groupe}"] = int(g.sum())
        for mod in ("ridge", "rf"):
            for suffixe, p in (("", pred[mod]), ("_ref", pred_ref[mod])):
                r[f"{mod}_rmse_{groupe}{suffixe}"] = float(np.sqrt(((p - yte)[g] ** 2).mean())) if g.any() else np.nan
    return r


def diagnostic(Xtr, Xte, Xtr_o, Xte_i, m_te, noms):
    """Elements pour expliquer un echec : variable la moins bien imputee, imputations hors de l'intervalle observe."""
    err = [erreur_cellules_masquees(Xte[:, [j]], Xte_i[:, [j]], m_te[:, [j]])["nrmse"] for j in range(Xte.shape[1])]
    j = int(np.nanargmax(err))
    hors = (Xte_i < np.nanmin(Xtr_o, 0) - 1e-9) | (Xte_i > np.nanmax(Xtr_o, 0) + 1e-9)
    return {"nrmse_test": erreur_cellules_masquees(Xte, Xte_i, m_te)["nrmse"],
            "part_imputations_hors_intervalle": float(hors[m_te].mean()),
            "pire_variable": noms[j], "pire_variable_nrmse": float(err[j]),
            "pire_variable_asymetrie": float(skew(Xtr[:, j]))}


def calculer(a, dossier):
    X, y, noms, groupes, audit = charger_jeu(a.jeu, a.max_lignes)
    chemin, journal = dossier / "resultats_bruts.csv", dossier / "journal.json"
    fixes = {"jeu": a.jeu, "max_lignes": a.max_lignes, "n_arbres": a.n_arbres}
    if chemin.exists():
        if not a.reprendre:
            raise SystemExit(f"{chemin} existe deja : ajouter --reprendre, ou supprimer ce fichier pour tout refaire.")
        ancien = json.loads(journal.read_text(encoding="utf-8"))["parametres"]
        if any(ancien[c] != v for c, v in fixes.items()):
            raise SystemExit(f"Reprise refusee : parametres differents du premier calcul ({ {c: ancien[c] for c in fixes} }).")
    dossier.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "audit": audit,
        "parametres": dict(fixes, graines=list(range(a.graines)), taux=a.taux, mecanismes=a.mecanismes,
                           methodes=a.methodes, pilote_MAR=rx.PILOTE_MAR.get(a.jeu) or noms[0]),
        "environnement": {"python": platform.python_version(), "numpy": np.__version__,
                          "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    @functools.lru_cache(maxsize=None)
    def reference(seed):
        """Donnees completes : plafond de performance et predictions de reference."""
        tr, te = rx.separer(groupes, seed)
        k70 = k_variance(X[tr])
        ligne, pred = regressions(X[tr], y[tr], X[te], y[te], seed, k70)
        return dict(ligne, k70=k70, n_train=len(tr), n_test=len(te)), pred

    def executer(t):
        seed, debut = t["graine"], time.time()
        ref, pred_ref = reference(seed)
        if t["methode"] == COMPLET:
            return [dict(t, jeu=a.jeu, **ref)]
        tr, te = rx.separer(groupes, seed)
        Xtr, Xte, Xtr_o, Xte_o, m_tr, m_te = contexte(X, noms, groupes, a.jeu, t["mecanisme"], t["taux"], seed)
        imp, hyper = creer_imputeur(t["methode"], Xtr_o, seed, {"n_arbres": a.n_arbres})
        Xtr_i = imp.fit_transform(Xtr_o)
        Xte_i = imp.transform(Xte_o)
        ligne = dict(t, jeu=a.jeu, k70=ref["k70"], k70_impute=k_variance(Xtr_i), n_train=len(tr), n_test=len(te),
                     duree_imputation_s=round(time.time() - debut, 2), **{f"hyper_{c}": v for c, v in hyper.items()})
        erreurs, pred = regressions(Xtr_i, y[tr], Xte_i, y[te], seed, ref["k70"])
        ligne.update(erreurs)
        ligne.update(diagnostic(Xtr, Xte, Xtr_o, Xte_i, m_te, noms))
        ligne.update(effets_non_modifies(Xtr, Xte, Xtr_i, Xte_i, m_tr, m_te, ref["k70"]))
        ligne.update(peu_beaucoup(y[te], pred, pred_ref, m_te))
        return [ligne]

    taches = [dict(methode=COMPLET, mecanisme="aucun", taux=0.0, graine=s) for s in range(a.graines)]
    taches += [dict(methode=m, mecanisme=me, taux=ta, graine=s) for m in a.methodes for me in a.mecanismes
               for ta in a.taux for s in range(a.graines)]
    print(f"=== {a.jeu} : n = {X.shape[0]}, p = {X.shape[1]}, {len(taches)} executions", flush=True)
    lancer_boucle(chemin, CLES, taches, executer, a.reprendre)
    print("Resultats :", chemin)


# ------------------------------------------------------------------------------------------
# Analyse
# ------------------------------------------------------------------------------------------
NOMS = {COMPLET: "Données complètes", "median": "Médiane", "knn": "kNN", "missforest_like": "missForest-like",
        "acp_iterative": "ACP itér.", "acp_iterative_reg": "ACP itér. rég.",
        "sans_acp": "Sans ACP", "acp_k2": "ACP (k = 2)", "acp_k70": "ACP (k = k70)", "ridge": "Ridge", "rf": "Forêt"}
SITUATION = ["jeu", "methode", "mecanisme", "taux"]


def format_long(d):
    """Une ligne par execution et par representation, avec les ecarts calcules graine par graine."""
    blocs = []
    for rep in REPRESENTATIONS:
        b = d[["jeu"] + CLES].copy()
        b["representation"] = rep
        for c in MESURES:
            b[c] = d[f"{rep}__{c}"]
        for mod in ("ridge", "rf"):
            b[f"{mod}_ecart_vs_sans_acp_pct"] = 100 * (b[f"{mod}_rmse"] / d[f"sans_acp__{mod}_rmse"] - 1)
        blocs.append(b)
    L = pd.concat(blocs, ignore_index=True)
    ref = L[L.methode == COMPLET]
    plafond = ref[ref.representation == "sans_acp"].set_index(["jeu", "graine"])
    meme = ref.set_index(["jeu", "graine", "representation"])
    for mod in ("ridge", "rf"):
        c = f"{mod}_rmse"
        L[f"{mod}_ecart_vs_plafond_pct"] = 100 * (L[c] / plafond[c].reindex(pd.MultiIndex.from_frame(L[["jeu", "graine"]])).to_numpy() - 1)
        L[f"{mod}_ecart_vs_complet_meme_representation_pct"] = 100 * (
            L[c] / meme[c].reindex(pd.MultiIndex.from_frame(L[["jeu", "graine", "representation"]])).to_numpy() - 1)
    return L


def md(df, dec=2):
    """Tableau Markdown (evite la dependance a tabulate), avec la virgule decimale."""
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{dec}f}".replace(".", ",")
        return NOMS.get(v, str(v))
    lignes = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    return "\n".join(lignes + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def extraire_echecs(s):
    """Situations les plus degradees : prediction et structure (une par jeu), puis cout de la projection."""
    cas = []
    for jeu, g in s.groupby("jeu"):
        for type_, c in (("prediction", "perte_prediction_pct"), ("structure", "dist_proj_k70")):
            cas.append(dict(type_echec=type_, critere=c, valeur=g[c].max(), **g.loc[g[c].idxmax()].to_dict()))
    c = "cout_projection_k70_pct"
    cas.append(dict(type_echec="projection", critere=c, valeur=s[c].max(), **s.loc[s[c].idxmax()].to_dict()))
    e = pd.DataFrame(cas)
    med = s[s.methode == "median"].set_index(["jeu", "mecanisme", "taux"])
    cle = pd.MultiIndex.from_frame(e[["jeu", "mecanisme", "taux"]])
    for c in ("perte_prediction_pct", "nrmse_test", "dist_proj_k70"):
        e[f"{c}_mediane"] = med[c].reindex(cle).to_numpy()
    return e


def figures(L, imp, s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999"})
    jeux = sorted(imp.jeu.unique())
    presentes = [m for m in METHODES if m in set(imp.methode)]

    # 1. RMSE avec et sans ACP
    styles = {"sans_acp": ("#257de0", "o"), "acp_k2": ("#f47230", "s"), "acp_k70": ("#00b894", "^")}
    ordre = [COMPLET] + presentes
    moy = L.groupby(["jeu", "methode", "representation"])[["ridge_rmse", "rf_rmse"]].mean()
    fig, ax = plt.subplots(2, len(jeux), figsize=(3.3 * len(jeux) + 0.6, 5.6), squeeze=False, sharex=True)
    for i, mod in enumerate(("ridge", "rf")):
        for j, jeu in enumerate(jeux):
            for dx, rep in zip((-0.2, 0, 0.2), REPRESENTATIONS):
                v = [moy.loc[(jeu, m, rep), f"{mod}_rmse"] for m in ordre]
                ax[i][j].plot(np.arange(len(ordre)) + dx, v, ls="", color=styles[rep][0], marker=styles[rep][1], ms=6, label=NOMS[rep])
            ax[i][j].axhline(moy.loc[(jeu, COMPLET, "sans_acp"), f"{mod}_rmse"], color="#666666", ls="--", lw=1, label="Plafond (complet, sans ACP)")
            ax[i][j].grid(axis="x", visible=False)
            ax[i][j].set_xticks(range(len(ordre)), [NOMS[m] for m in ordre], rotation=35, ha="right")
            if i == 0:
                ax[i][j].set_title(jeu)
        ax[i][0].set_ylabel(f"RMSE test – {NOMS[mod]}")
    h, l = ax[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2 if len(jeux) == 1 else 4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(jeux) > 1 else 0.9))
    fig.savefig(out / "rmse_avec_sans_acp.png", dpi=200); plt.close(fig)

    # 2. effets sur les cellules et individus non modifies
    couleurs = dict(zip(METHODES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
    marques = dict(zip(METHODES, "os^Dv"))
    panneaux = {"sd_ecart_relatif_moyen": "écart relatif des écarts types",
                "scores_ecart_rotation": "déplacement des scores ACP\n(mêmes lignes de test, non modifiées)"}
    fig, ax = plt.subplots(2, len(jeux), figsize=(3.3 * len(jeux) + 0.6, 5.2), squeeze=False, sharex=True)
    for i, (c, titre) in enumerate(panneaux.items()):
        for j, jeu in enumerate(jeux):
            for m in presentes:
                g = imp[(imp.jeu == jeu) & (imp.methode == m)].groupby("taux")[c].mean()
                ax[i][j].plot(g.index * 100, g.values, color=couleurs[m], marker=marques[m], ms=6, lw=2, label=NOMS[m])
            ax[i][j].set_yscale("log")
            if i == 0:
                ax[i][j].set_title(jeu)
            else:
                ax[i][j].set_xlabel("% de valeurs masquées")
        ax[i][0].set_ylabel(titre)
    h, l = ax[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3 if len(jeux) == 1 else 5, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94 if len(jeux) > 1 else 0.9))
    fig.savefig(out / "effets_non_modifies.png", dpi=200); plt.close(fig)

    # 3. cas d'echec : perte de prediction par situation
    carte = LinearSegmentedColormap.from_list("bleu", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
    mecas = [m for m in MECANISMES if m in set(s.mecanisme)]
    fig, ax = plt.subplots(len(jeux), 1, figsize=(8.2, 2.1 * len(jeux) + 0.5), squeeze=False)
    for i, jeu in enumerate(jeux):
        T = s[s.jeu == jeu].pivot(index="methode", columns=["mecanisme", "taux"], values="perte_prediction_pct")
        T = T.reindex(index=presentes, columns=[c for m in mecas for c in sorted(T.columns) if c[0] == m])
        vmax = max(float(np.nanquantile(T, 0.95)), 1.0)
        ax[i][0].imshow(T, cmap=carte, vmin=0, vmax=vmax, aspect="auto")
        pire = np.unravel_index(np.nanargmax(T.to_numpy()), T.shape)
        for r in range(T.shape[0]):
            for q in range(T.shape[1]):
                v = T.iat[r, q]
                ax[i][0].text(q, r, f"{v:+.1f}".replace(".", ","), ha="center", va="center", fontsize=7,
                              color="white" if v > 0.55 * vmax else "#191919", fontweight="bold" if (r, q) == pire else "normal")
        ax[i][0].add_patch(plt.Rectangle((pire[1] - 0.5, pire[0] - 0.5), 1, 1, fill=False, ec="#dc3c3d", lw=2, clip_on=False))
        ax[i][0].set_yticks(range(len(T)), [NOMS[m] for m in T.index])
        ax[i][0].set_xticks(range(T.shape[1]), [f"{m}\n{100 * t:.0f} %" for m, t in T.columns], fontsize=7)
        ax[i][0].grid(False)
        ax[i][0].set_title(f"{jeu} – hausse de la RMSE (%) par rapport aux données complètes, sans ACP ; cadre : pire cas", loc="left")
    fig.tight_layout()
    fig.savefig(out / "cas_echec.png", dpi=200); plt.close(fig)


def analyser(out):
    fichiers = [f for f in (out / j / "resultats_bruts.csv" for j in donnees.CHARGEURS) if f.exists()]
    if not fichiers:
        raise SystemExit(f"Aucun resultat dans {out} : lancer d'abord le calcul (--jeu ...).")
    d = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    L, imp = format_long(d), d[d.methode != COMPLET].copy()

    # tableau 1 : regression avec et sans ACP
    cols = [c for c in L.columns if c.startswith(("ridge_", "rf_"))]
    gr = L.groupby(SITUATION + ["representation"])
    T = gr[cols].mean().join(gr[MESURES].std().add_suffix("_ecart_type"))
    T["n_graines"] = gr.graine.nunique()
    for mod in ("ridge", "rf"):
        T[f"{mod}_n_graines_mieux_que_sans_acp"] = gr[f"{mod}_ecart_vs_sans_acp_pct"].agg(lambda v: int((v < 0).sum()))
    T.reset_index().to_csv(out / "regression_avec_sans_acp.csv", index=False)

    # tableau 2 : effets sur les cellules non modifiees
    for mod in ("ridge", "rf"):
        for g in ("peu", "beaucoup"):
            imp[f"{mod}_surcroit_{g}_pct"] = 100 * (imp[f"{mod}_rmse_{g}"] / imp[f"{mod}_rmse_{g}_ref"] - 1)
    cols = [c for c in imp.columns if c.startswith(("obs_", "mu_", "sd_", "z_", "scores_", "n_test_sans", "n_peu", "n_beaucoup"))
            or "_surcroit_" in c or c in ("dist_proj_k70", "corr_frobenius", "nrmse_test", "seuil_cellules_masquees")]
    E = imp.groupby(SITUATION)[cols].mean()
    mx = [c for c in cols if c.startswith("obs_") and "_max" in c]
    E[mx] = imp.groupby(SITUATION)[mx].max()               # pour un maximum, le pire cas et non la moyenne
    E.reset_index().to_csv(out / "effets_cellules_non_modifiees.csv", index=False)

    # cas d'echec
    S = L[L.methode != COMPLET]
    base = S[S.representation == "sans_acp"].groupby(SITUATION)[["ridge_ecart_vs_plafond_pct", "rf_ecart_vs_plafond_pct"]].mean()
    proj = S[S.representation == "acp_k70"].groupby(SITUATION)[["ridge_ecart_vs_sans_acp_pct", "rf_ecart_vs_sans_acp_pct"]].mean()
    s = base.assign(perte_prediction_pct=base.mean(axis=1), cout_projection_k70_pct=proj.mean(axis=1))
    gi = imp.groupby(SITUATION)
    s = s.join(gi[["nrmse_test", "dist_proj_k70", "part_imputations_hors_intervalle"]].mean())
    s = s.join(gi.apply(lambda g: g.loc[g.pire_variable_nrmse.idxmax(), ["pire_variable", "pire_variable_nrmse", "pire_variable_asymetrie"]]))
    s = s.reset_index()
    echecs = extraire_echecs(s)
    echecs.to_csv(out / "cas_echec.csv", index=False)

    figures(L, imp, s, out)
    (out / "SYNTHESE_TACHE5.md").write_text(synthese(d, L, imp, echecs), encoding="utf-8")
    print("Fichiers ecrits dans", out)


def synthese(d, L, imp, echecs):
    """Texte genere a partir des seuls resultats : aucun chiffre n'est ecrit a la main."""
    n = lambda v, dec=2: ("–" if pd.isna(v) else f"{v:.{dec}f}".replace(".", ","))
    sci = lambda v: f"{v:.1e}".replace(".", ",")
    t = ["# Tâche 5 – Régression avec et sans projection ACP ; effets sur les cellules non modifiées", "",
         "Fichier généré par `python code/regression_acp.py --analyse`. Tous les chiffres viennent de "
         "`resultats/regression_acp/<jeu>/resultats_bruts.csv`.", "", "## 1. Exécutions prises en compte", ""]
    c = d[d.methode != COMPLET].groupby("jeu").agg(executions=("graine", "size"), graines=("graine", "nunique"), methodes=("methode", "nunique"),
                                                 mecanismes=("mecanisme", "nunique"), taux=("taux", "nunique"), k70=("k70", "first")).reset_index()
    t += [md(c), ""]
    incomplets = c[c.executions != 225].jeu.tolist()
    absents = [j for j in donnees.CHARGEURS if j not in set(c.jeu)]
    if incomplets or absents:
        t += ["**Attention : résultats partiels.** Protocole complet : 225 exécutions par jeu. "
              f"Jeux incomplets : {', '.join(incomplets) or 'aucun'} ; jeux absents : {', '.join(absents) or 'aucun'}.", ""]

    t += ["## 2. Régression avec et sans projection ACP", "",
          "RMSE sur le test, en moyenne sur les mécanismes, les taux et les graines.", ""]
    for mod in ("ridge", "rf"):
        m = L.groupby(["jeu", "methode", "representation"])[f"{mod}_rmse"].mean().unstack()[REPRESENTATIONS]
        m = m.reindex([(j, x) for j in sorted(L.jeu.unique()) for x in [COMPLET] + METHODES if (j, x) in m.index])
        m.columns = [NOMS[x] for x in REPRESENTATIONS]
        t += [f"**{'Ridge' if mod == 'ridge' else 'Forêt aléatoire'}**", "", md(m.reset_index(), 3), ""]
    sit = L[L.methode != COMPLET].groupby(SITUATION + ["representation"])[["ridge_ecart_vs_sans_acp_pct", "rf_ecart_vs_sans_acp_pct"]].mean().reset_index()
    t += ["Effet de la projection, situation par situation (une situation = une méthode, un mécanisme, un taux ; moyenne sur les graines). "
          "Un écart positif signifie que la projection **augmente** l'erreur.", ""]
    for jeu, g in sit.groupby("jeu"):
        for rep in ("acp_k2", "acp_k70"):
            r = g[g.representation == rep]
            t.append(f"- {jeu}, {NOMS[rep]} : " + " ; ".join(
                f"{NOMS[mod]}, écart médian {n(r[f'{mod}_ecart_vs_sans_acp_pct'].median(), 1)} %, erreur réduite dans "
                f"{int((r[f'{mod}_ecart_vs_sans_acp_pct'] < 0).sum())} situations sur {len(r)}" for mod in ("ridge", "rf")) + ".")
    t += ["", "## 3. Effets sur les cellules non modifiées", "", "### 3.1 Effet direct sur les cellules observées", "",
          f"Écart maximal sur toutes les exécutions, en écarts types de la variable. Une cellule est comptée comme modifiée au-delà de {sci(SEUIL_MODIF)} écart type.", ""]
    g = imp.groupby("methode").agg(a=("obs_train_ecart_max_sd", "max"), b=("obs_test_ecart_max_sd", "max"),
                                   c=("obs_train_part_modifiee", "max"), e=("obs_test_part_modifiee", "max")).reindex([m for m in METHODES if m in set(imp.methode)])
    direct = g.reset_index()
    direct["a"], direct["b"] = direct.a.map(sci), direct.b.map(sci)
    direct["c"], direct["e"] = 100 * direct.c, 100 * direct.e
    direct.columns = ["méthode", "écart max. (apprentissage)", "écart max. (test)", "% modifiées (apprentissage)", "% modifiées (test)"]
    intact = bool((g.c == 0).all() and (g.e == 0).all())
    t += [md(direct), "", "**Aucune méthode ne modifie les cellules observées** ; les écarts non nuls relèvent de l'arrondi numérique." if intact
          else "**Au moins une méthode modifie des cellules observées** (voir les colonnes de droite).", "",
          "### 3.2 Effet indirect : repère statistique et ACP", "",
          "Les mêmes lignes de test, dans leur version vraie, sont projetées sur l'ACP des vraies données puis sur celle des données imputées "
          "(après alignement par rotation). Le déplacement est rapporté à la norme moyenne des scores : 0 = aucun effet.", ""]
    ind = imp.groupby(["jeu", "methode", "taux"])[["mu_decalage_moyen_sd", "sd_ratio_moyen", "z_observees_decalage_moyen", "scores_ecart_rotation"]].mean().reset_index()
    ind = ind[ind.taux == ind.groupby("jeu").taux.transform("max")]
    ind["taux"] = (100 * ind.taux).round().astype(int).astype(str) + " %"
    ind.columns = ["jeu", "méthode", "taux", "décalage des moyennes (en σ)", "σ imputé / σ vrai", "décalage des cellules observées standardisées", "déplacement des scores ACP"]
    t += [md(ind, 3), "", "### 3.3 Lignes de test peu ou très masquées", "",
          "Hausse de la RMSE (%) par rapport au modèle des données complètes **sur les mêmes lignes**, sans ACP. "
          "« Peu » : nombre de cellules masquées au plus égal à la médiane ; « très » : au-dessus. Médiane des exécutions.", ""]
    pb = imp.groupby(["jeu", "methode"])[["ridge_surcroit_peu_pct", "ridge_surcroit_beaucoup_pct", "rf_surcroit_peu_pct", "rf_surcroit_beaucoup_pct"]].median().reset_index()
    pb.columns = ["jeu", "méthode", "Ridge, peu", "Ridge, très", "Forêt, peu", "Forêt, très"]
    t += [md(pb, 1), "", "## 4. Cas d'échec", "",
          "Situations les plus dégradées, extraites automatiquement (moyenne sur les graines). « Pire variable » : variable de test la moins bien "
          "imputée, sur la graine la plus défavorable.", ""]
    for e in echecs.itertuples():
        lieu = f"{e.jeu}, {NOMS[e.methode]}, {e.mecanisme} à {100 * e.taux:.0f} %"
        if e.type_echec == "prediction":
            tete = f"RMSE en hausse de {n(e.perte_prediction_pct, 1)} % par rapport aux données complètes (médiane, même situation : {n(e.perte_prediction_pct_mediane, 1)} %)"
        elif e.type_echec == "structure":
            tete = f"distance entre sous-espaces (k70) de {n(e.dist_proj_k70, 3)} (médiane, même situation : {n(e.dist_proj_k70_mediane, 3)})"
        else:
            tete = f"la projection à k70 augmente la RMSE de {n(e.cout_projection_k70_pct, 1)} % par rapport à la régression sans ACP"
        t.append(f"- **{ {'prediction': 'Prédiction', 'structure': 'Structure', 'projection': 'Projection'}[e.type_echec]}** – {lieu} : {tete}. "
                 f"NRMSE test {n(e.nrmse_test)} (médiane : {n(e.nrmse_test_mediane)}) ; {n(100 * e.part_imputations_hors_intervalle, 1)} % des imputations "
                 f"hors de l'intervalle observé à l'apprentissage ; pire variable : `{e.pire_variable}` (NRMSE {n(e.pire_variable_nrmse)}, asymétrie {n(e.pire_variable_asymetrie)}).")
    t += ["", "## 5. Limites", "",
          "- Les graines changent la partition et le masque, mais les jeux de test se recouvrent : les écarts types entre graines ne sont pas des intervalles de confiance.",
          "- k70 est calculé sur les vraies valeurs d'apprentissage ; il serait inconnu en pratique (voir `k70_impute` dans les résultats bruts).",
          "- `predire_cible` standardise ses entrées : les scores ACP ont tous la même variance avant Ridge.",
          "- Les cas d'échec sont choisis parce qu'ils sont les pires observés : ils illustrent un risque, pas un comportement moyen.", "",
          "## 6. Fichiers", "",
          "- `regression_avec_sans_acp.csv`, `effets_cellules_non_modifiees.csv`, `cas_echec.csv`",
          "- `rmse_avec_sans_acp.png`, `effets_non_modifies.png`, `cas_echec.png`", ""]
    return "\n".join(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeu", choices=list(donnees.CHARGEURS))
    ap.add_argument("--graines", type=int, default=5)
    ap.add_argument("--methodes", nargs="+", default=METHODES, choices=METHODES)
    ap.add_argument("--mecanismes", nargs="+", default=MECANISMES, choices=MECANISMES)
    ap.add_argument("--taux", nargs="+", type=float, default=rx.TAUX)
    ap.add_argument("--max-lignes", type=int, default=None, help="sous-echantillon par groupes (utile pour D7)")
    ap.add_argument("--n-arbres", type=int, default=50, help="arbres de missforest_like")
    ap.add_argument("--rapide", action="store_true", help="1 graine, taux 30 %%, MCAR ; ecrit dans <jeu>_rapide")
    ap.add_argument("--reprendre", action="store_true", help="continue un calcul interrompu")
    ap.add_argument("--analyse", action="store_true", help="tableaux, figures et synthese a partir des resultats existants")
    ap.add_argument("--sortie", type=Path, default=SORTIE)
    a = ap.parse_args()
    if a.analyse:
        return analyser(a.sortie)
    if not a.jeu:
        ap.error("--jeu est requis (sauf avec --analyse)")
    if a.rapide:
        a.graines, a.taux, a.mecanismes = 1, [0.30], ["MCAR"]
    calculer(a, a.sortie / (a.jeu + ("_rapide" if a.rapide else "")))


if __name__ == "__main__":
    main()
