"""Full pipeline of the BRCA application. Usage: python run_all.py"""
import json
import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score  # noqa: E402

import core as C  # noqa: E402
import figures as fg  # noqa: E402

T = C.T
CACHE = C.RESULTS_DIR / "cache"
N_JOBS, N_BOOT_M, N_BOOT = 14, 30, 200


def cached(name, fn):
    p = CACHE / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = fn()
    p.write_bytes(pickle.dumps(out))
    return out


def save(df, name, index=True, fmt="%.3f"):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index)
    (C.TAB_DIR / f"{name}.tex").write_text(df.to_latex(index=index, float_format=fmt, escape=True), encoding="utf-8")


def _J(X, idx, m, seed):
    return C.fit_imfcm(X[idx], m, C.K, 20, seed)["J"]


def select_m(X, seed=T.SEED, grid=T.M_GRID):
    rng = np.random.default_rng(seed)
    boots = [rng.choice(len(X), size=len(X), replace=True) for _ in range(N_BOOT_M)]
    J = np.array(Parallel(n_jobs=N_JOBS)(delayed(_J)(X, i, m, seed + b) for m in grid for b, i in enumerate(boots)))
    J = J.reshape(len(grid), N_BOOT_M)
    g = np.asarray(grid, float)
    Jbar = J.mean(axis=1)
    d1 = np.gradient(Jbar, g)
    d2 = np.gradient(d1, g)
    d3 = np.gradient(d2, g)
    return dict(grid=g, J=J, Jbar=Jbar, d1=d1, d2=d2, d3=d3,
                m1=T.first_peak(d1, g), m2=T.first_peak(d2, g), m3=T.first_peak(d3, g))


def _fit_m(X, m):
    r = C.fit_imfcm(X, m, C.K, 50, T.SEED)
    return m, r


def _boot_one(X, ref, m, b):
    rng = np.random.default_rng(T.SEED + 1000 + b)
    idx = np.unique(rng.choice(len(X), size=len(X), replace=True))
    r = C.fit_imfcm(X[idx], m, C.K, 20, T.SEED + b)
    k = C.K
    M = np.array([[np.sum((ref[idx] == a) & (r["labels"] == c)) for c in range(k)] for a in range(k)])
    _, perm = linear_sum_assignment(-M)
    ind = C.imfcm_mod.compute_interpretation_indices(r["U_list"], X[idx], r["P"], m)
    lb, r_ = r["labels"], ref[idx]
    jac = [max(((r_ == c) & (lb == j)).sum() / ((r_ == c) | (lb == j)).sum() for j in range(k)) for c in range(k)]
    return dict(A=r["A"][perm], CTR=ind["CTR_ij"][perm], ari=adjusted_rand_score(r_, lb), jac=jac)


def agreement(labels, y, memb=None):
    mp = C.match_subtypes(labels, y)
    pred = np.array([mp[int(l)] for l in labels])
    out = {"ARI": adjusted_rand_score(y, labels), "NMI": normalized_mutual_info_score(y, labels),
           "Accuracy (matched)": float(np.mean(pred == y))}
    if memb is not None:
        out["FR"] = float(T.FR_Index(memb, pd.factorize(y)[0]))
    return out, mp, pred


def class_statistics(Xdf, y):
    d, homog = {}, {}
    for s in C.SUBTYPES:
        a, b = Xdf[y == s], Xdf[y != s]
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        d[s] = ((a.mean() - b.mean()) / pooled).abs()
        homog[s] = 1 / a.std()
    return pd.DataFrame(d).T, pd.DataFrame(homog).T


def rank_agreement(A, B):
    rows = {i: spearmanr(A.loc[i], B.loc[i]).statistic for i in A.index}
    rows["All cells"] = spearmanr(A.to_numpy().ravel(), B.to_numpy().ravel()).statistic
    return pd.Series(rows)


def signature_agreement(profile):
    mask = C.EXPECTED.to_numpy() != 0
    return float((np.sign(profile.loc[C.SUBTYPES].to_numpy())[mask] == C.EXPECTED.to_numpy()[mask]).mean())


def main():
    C.download()
    df = C.load()
    y = df["subtype"].to_numpy()
    X = C.standardize(df)
    Xdf = pd.DataFrame(X, columns=C.FEATURES)
    desc = df.groupby("subtype")[C.FEATURES].median().reindex(C.SUBTYPES)
    desc.insert(0, "n", df["subtype"].value_counts().reindex(C.SUBTYPES))
    save(desc, "data_medians_by_subtype", fmt="%.2f")
    save(pd.crosstab(df["subtype"], df["ihc_group"]).reindex(C.SUBTYPES), "subtype_vs_ihc", fmt="%d")

    sel = cached("m_selection", lambda: select_m(X))
    m = sel["m3"]
    save(pd.DataFrame({"m": sel["grid"], "mean J": sel["Jbar"], "d1": sel["d1"], "d2": sel["d2"], "d3": sel["d3"]}),
         "m_selection", index=False)
    fg.m_selection(sel, m)
    print(f"m: d1={sel['m1']} d2={sel['m2']} d3={m}", flush=True)

    fits = cached(f"fits_m{m:g}", lambda: {
        "IMFCM": C.fit_imfcm(X, m, C.K, 100, T.SEED),
        **{n: T.fit_competitor(n, X, 2.0, C.K, 100, T.SEED) for n in T.COMPETITORS}})
    rows, maps = [], {}
    for name, f in fits.items():
        if f is None:
            continue
        a, mp, pred = agreement(f["labels"], y, f.get("memb"))
        maps[name] = (mp, pred)
        ihc = df["ihc_group"].notna().to_numpy()
        a["ARI (IHC groups)"] = adjusted_rand_score(df.loc[ihc, "ihc_group"], f["labels"][ihc])
        rows.append({"Method": name, **a})
    agree = pd.DataFrame(rows).set_index("Method")
    save(agree, "agreement")

    f, (mp, pred) = fits["IMFCM"], maps["IMFCM"]
    ind = C.imfcm_mod.compute_interpretation_indices(f["U_list"], X, f["P"], m)
    A = pd.DataFrame(C.ordered(f["A"], mp), index=C.SUBTYPES, columns=C.FEATURES)
    CTR = pd.DataFrame(C.ordered(ind["CTR_ij"], mp), index=C.SUBTYPES, columns=C.FEATURES)
    COR = pd.DataFrame(C.ordered(ind["COR_ij"], mp), index=C.SUBTYPES, columns=C.FEATURES)
    prof = pd.DataFrame(C.ordered(np.vstack([X[f["labels"] == c].mean(axis=0) for c in range(C.K)]), mp),
                        index=C.SUBTYPES, columns=C.FEATURES)
    clus = pd.DataFrame({"T_rel": C.ordered(ind["T_rel"][:, None], mp)[:, 0],
                         "J_rel": C.ordered(ind["J_rel"][:, None], mp)[:, 0],
                         "B_rel": C.ordered(ind["B_rel"][:, None], mp)[:, 0]}, index=C.SUBTYPES)
    var = pd.DataFrame({"COR_j": ind["COR_j"], "CTR_j": ind["CTR_j"]}, index=C.FEATURES)
    for nm, t in (("A", A), ("CTR_ij", CTR), ("COR_ij", COR), ("profiles_z", prof), ("clusters", clus),
                  ("variables", var)):
        save(t.round(4), f"interpretation_{nm}", fmt="%.4f")
    true_prof = Xdf.groupby(y).mean().reindex(C.SUBTYPES)
    fg.heatmaps([("(a) PAM50 subtype", true_prof), ("(b) IMFCM clusters", prof)], "profiles")
    fg.heatmaps([(r"(a) Feature weights $a_{ij}$", A), (r"(b) $\mathrm{CTR}(i,j)$", CTR)], "imfcm_weights",
                fmt="{:.3f}", cmap="Blues", center=False)

    ct = pd.crosstab(pd.Series([mp[int(l)] for l in f["labels"]], name="IMFCM cluster"),
                     pd.Series(df["ihc_group"].fillna("Not available").to_numpy(), name="IHC group")).reindex(C.SUBTYPES)
    save(ct, "clusters_vs_ihc", fmt="%d")

    d, homog = class_statistics(Xdf, y)
    rho_ctr, rho_a = rank_agreement(CTR, d), rank_agreement(A, homog)
    save(pd.DataFrame({"Spearman(CTR, |d|)": rho_ctr, "Spearman(a_ij, 1/SD)": rho_a}), "rank_agreement")
    save(d.round(3), "true_cohen_d")
    save(homog.round(3), "true_homogeneity")
    fg.coherence(CTR, d, A, homog, rho_ctr["All cells"], rho_a["All cells"])

    boot = cached(f"bootstrap_m{m:g}", lambda: Parallel(n_jobs=N_JOBS)(
        delayed(_boot_one)(X, f["labels"], m, b) for b in range(N_BOOT)))
    inv = {v: k for k, v in mp.items()}
    order = [inv[s] for s in C.SUBTYPES]
    Ab = np.array([b["A"] for b in boot])[:, order]
    CTRb = np.array([b["CTR"] for b in boot])[:, order]
    ci = lambda arr: pd.DataFrame([[f"{np.median(arr[:, i, j]):.3f} ({np.percentile(arr[:, i, j], 2.5):.3f}-"
                                    f"{np.percentile(arr[:, i, j], 97.5):.3f})" for j in range(len(C.FEATURES))]
                                   for i in range(C.K)], index=C.SUBTYPES, columns=C.FEATURES)
    save(ci(Ab), "bootstrap_A_ci")
    save(ci(CTRb), "bootstrap_CTR_ci")
    jac = np.mean([b["jac"] for b in boot], axis=0)[order]
    top = pd.DataFrame({
        "Top a_ij": [C.FEATURES[int(np.argmax(A.iloc[i]))] for i in range(C.K)],
        "P(top a_ij kept)": [float(np.mean(Ab[:, i].argmax(1) == np.argmax(A.iloc[i]))) for i in range(C.K)],
        "Lowest a_ij": [C.FEATURES[int(np.argmin(A.iloc[i]))] for i in range(C.K)],
        "P(lowest a_ij kept)": [float(np.mean(Ab[:, i].argmin(1) == np.argmin(A.iloc[i]))) for i in range(C.K)],
        "Top CTR": [C.FEATURES[int(np.argmax(CTR.iloc[i]))] for i in range(C.K)],
        "P(top CTR kept)": [float(np.mean(CTRb[:, i].argmax(1) == np.argmax(CTR.iloc[i]))) for i in range(C.K)],
        "Jaccard": jac}, index=C.SUBTYPES)
    save(top, "bootstrap_top_variable")

    rows = []
    neighbours = [g for g in sel["grid"] if abs(g - m) <= 0.55]
    for mm, r in Parallel(n_jobs=N_JOBS)(delayed(_fit_m)(X, g) for g in neighbours):
        a, mp2, _ = agreement(r["labels"], y, r["memb"])
        i2 = C.imfcm_mod.compute_interpretation_indices(r["U_list"], X, r["P"], mm)
        A2 = C.ordered(r["A"], mp2)
        CTR2 = C.ordered(i2["CTR_ij"], mp2)
        rows.append({"m": mm, **a, "median largest membership": float(np.median(r["memb"].max(1))),
                     "max a_ij": float(r["A"].max()),
                     "Spearman(a_ij, main)": spearmanr(A2.ravel(), A.to_numpy().ravel()).statistic,
                     "Spearman(CTR, main)": spearmanr(CTR2.ravel(), CTR.to_numpy().ravel()).statistic,
                     "Spearman(a_ij, 1/SD)": spearmanr(A2.ravel(), homog.to_numpy().ravel()).statistic})
    across = pd.DataFrame(rows).sort_values("m")
    save(across, "interpretation_across_m", index=False)

    top_m = f["memb"].max(axis=1)
    correct = pred == y
    mw = mannwhitneyu(top_m[correct], top_m[~correct], alternative="greater")
    auc = roc_auc_score(~correct, -top_m)
    memb_tab = pd.DataFrame({"median largest membership (concordant)": [float(np.median(top_m[correct]))],
                             "median largest membership (discordant)": [float(np.median(top_m[~correct]))],
                             "n discordant": [int((~correct).sum())], "Mann-Whitney p": [mw.pvalue], "AUC": [auc]})
    save(memb_tab, "membership_vs_subtype", index=False, fmt="%.4g")
    fg.memberships(Xdf, y, f["memb"], correct)

    summary = {"n": len(df), "m": {"d1": sel["m1"], "d2": sel["m2"], "d3": m},
               "agreement": agree.round(4).to_dict(orient="index"),
               "signature_agreement": {"IMFCM": signature_agreement(prof), "PAM50": signature_agreement(true_prof)},
               "rank_agreement": {"CTR_vs_d": rho_ctr.round(3).to_dict(), "A_vs_homog": rho_a.round(3).to_dict()},
               "median_boot_ARI": float(np.median([b["ari"] for b in boot])), "membership": memb_tab.iloc[0].to_dict()}
    (C.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))
    for t in (A, CTR, COR, prof, true_prof, clus, homog, d, top, across, ct):
        print(t.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
