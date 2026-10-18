"""
Etapa 2: ajuste, interpretação e validação externa para o k escolhido.
Uso: python run_all.py K   (depois de run_selection.py)
"""
import json
import os
import pickle
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

import core as C  # noqa: E402
import validation as V  # noqa: E402

T = C.T
CACHE = C.RESULTS_DIR / "cache"
N_BOOT = 100


def cached(name, fn):
    p = CACHE / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = fn()
    p.write_bytes(pickle.dumps(out))
    return out


def save(df, name, index=True, fmt="%.3f"):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index)
    (C.TAB_DIR / f"{name}.tex").write_text(df.to_latex(index=index, float_format=fmt, escape=True), encoding="utf-8")


def _boot_one(X, ref, m, k, seed, b):
    rng = np.random.default_rng(seed + 1000 + b)
    idx = np.unique(rng.choice(len(X), size=len(X), replace=True))
    r = T.fit_imfcm(X[idx], m, k, 5, seed + b)
    C_ = np.array([[np.sum((ref[idx] == a) & (r["labels"] == c)) for c in range(k)] for a in range(k)])
    _, perm = linear_sum_assignment(-C_)
    ind = T.imfcm2_mod.compute_interpretation_indices(r["U_list"], X[idx], r["P"], m)
    lb, r_ = r["labels"], ref[idx]
    jac = [max(((r_ == c) & (lb == j)).sum() / ((r_ == c) | (lb == j)).sum() for j in range(k)) for c in range(k)]
    return dict(A=r["A"][perm], CTR=ind["CTR_ij"][perm], ari=adjusted_rand_score(r_, lb), jac=jac)


def main(k):
    sel = pickle.loads((CACHE / f"selection_k{k}.pkl").read_bytes())
    adm = sel["adm"]
    m3 = sel["sel"]["m3"]
    ok = adm[adm["Admissible"]]
    rule_ok = bool(adm.loc[np.isclose(adm["m"], m3), "Admissible"].iloc[0])
    m = m3  # o m da regra é usado diretamente; a admissibilidade é só registrada

    df, raw = C.load()
    X = C.standardize(df)
    Xdf = pd.DataFrame(X, columns=C.FEATURES)

    fits = cached(f"fits_k{k}_m{m:g}", lambda: {
        "IMFCM": T.fit_imfcm(X, m, k, 50, T.SEED),
        **{n: T.fit_competitor(n, X, 2.0, k, 20, T.SEED) for n in T.COMPETITORS}})
    f = fits["IMFCM"]
    ind = T.imfcm2_mod.compute_interpretation_indices(f["U_list"], X, f["P"], m)

    enr = V.enrichment(f["labels"], f["memb"], df, k)
    match = V.match_groups(enr)
    names = {c: f"C{c + 1}" for c in range(k)}
    for g, c in match.items():
        names[c] = names[c] + f" ({g})"
    idx_names = [names[c] for c in range(k)]

    A = pd.DataFrame(f["A"], index=idx_names, columns=C.FEATURES)
    CTR = pd.DataFrame(ind["CTR_ij"], index=idx_names, columns=C.FEATURES)
    COR = pd.DataFrame(ind["COR_ij"], index=idx_names, columns=C.FEATURES)
    prof = pd.DataFrame(np.vstack([X[f["labels"] == c].mean(axis=0) for c in range(k)]), index=idx_names,
                        columns=C.FEATURES)
    clus = pd.DataFrame({"n": np.bincount(f["labels"], minlength=k), "T_rel": ind["T_rel"], "J_rel": ind["J_rel"],
                         "B_rel": ind["B_rel"]}, index=idx_names)
    for nm, t in (("A", A), ("CTR_ij", CTR), ("COR_ij", COR), ("profiles_z", prof), ("clusters", clus)):
        save(t.round(4), f"k{k}_interpretation_{nm}", fmt="%.4f")
    save(enr.round(4), f"k{k}_enrichment", index=False, fmt="%.4f")

    # coerência com a literatura, comparando cada grupo externo com o cluster em que se concentra
    gprof = V.group_profiles(Xdf, df)
    cprof = pd.DataFrame({g: prof.iloc[c] for g, c in match.items()}).T[C.FEATURES]
    d, homog = V.group_statistics(Xdf, df)
    Ag = pd.DataFrame({g: A.iloc[c] for g, c in match.items()}).T[C.FEATURES]
    CTRg = pd.DataFrame({g: CTR.iloc[c] for g, c in match.items()}).T[C.FEATURES]
    coh = {"signature_cluster_vs_literature": V.signature_agreement(cprof),
           "signature_group_vs_literature": V.signature_agreement(gprof),
           "rho_A_vs_homog": V.rank_agreement(Ag, homog.loc[Ag.index]).to_dict(),
           "rho_CTR_vs_d": V.rank_agreement(CTRg, d.loc[CTRg.index]).to_dict(),
           "rho_profile_cluster_vs_group": V.rank_agreement(cprof, gprof.loc[cprof.index]).to_dict()}
    save(gprof.round(3), f"k{k}_group_profiles_z")
    save(d.round(3), f"k{k}_group_cohen_d")
    save(homog.round(3), f"k{k}_group_homogeneity")

    # competidores: capacidade de concentrar cada grupo externo (melhor AUC de pertinência entre os clusters)
    comp = {}
    for name, r in fits.items():
        if r is None:
            continue
        e = V.enrichment(r["labels"], r["memb"], df, k)
        comp[name] = e.groupby("group")["AUC_membership"].max()
        comp[name]["sizes"] = str(np.bincount(r["labels"], minlength=k).tolist())
    save(pd.DataFrame(comp).T, f"k{k}_competitors_external_auc")

    boot = cached(f"boot_k{k}_m{m:g}", lambda: Parallel(n_jobs=14)(
        delayed(_boot_one)(X, f["labels"], m, k, T.SEED, b) for b in range(N_BOOT)))
    Ab, CTRb = np.array([b["A"] for b in boot]), np.array([b["CTR"] for b in boot])
    ci = lambda arr: pd.DataFrame([[f"{np.median(arr[:, i, j]):.3f} ({np.percentile(arr[:, i, j], 2.5):.3f}-"
                                    f"{np.percentile(arr[:, i, j], 97.5):.3f})" for j in range(len(C.FEATURES))]
                                   for i in range(k)], index=idx_names, columns=C.FEATURES)
    save(ci(Ab), f"k{k}_bootstrap_A_ci")
    save(ci(CTRb), f"k{k}_bootstrap_CTR_ci")
    top = pd.DataFrame({
        "Top a_ij": [C.FEATURES[int(np.argmax(f["A"][i]))] for i in range(k)],
        "P(top a_ij kept)": [float(np.mean(Ab[:, i].argmax(1) == np.argmax(f["A"][i]))) for i in range(k)],
        "Top CTR": [C.FEATURES[int(np.argmax(ind["CTR_ij"][i]))] for i in range(k)],
        "P(top CTR kept)": [float(np.mean(CTRb[:, i].argmax(1) == np.argmax(ind["CTR_ij"][i]))) for i in range(k)],
        "Jaccard": np.mean([b["jac"] for b in boot], axis=0)}, index=idx_names)
    save(top, f"k{k}_bootstrap_top")

    s = sel["sel"]
    summary = {"n": len(df), "k": k, "m": {"d1": s["m1"], "d2": s["m2"], "d3": m3, "rule_admissible": rule_ok,
                                          "used": m, "admissible": ok["m"].tolist()},
               "match": {g: names[c] for g, c in match.items()}, "coherence": coh,
               "median_boot_ARI": float(np.median([b["ari"] for b in boot]))}
    (C.RESULTS_DIR / f"summary_k{k}.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))
    print(A.round(3), CTR.round(3), prof.round(2), clus.round(3), sep="\n\n")
    print(enr.round(3).to_string())
    print(pd.DataFrame(comp).T)
    print(top)


if __name__ == "__main__":
    main(int(sys.argv[1]))
