"""
Full pipeline of the thyroid application. Usage: python run_all.py [--force]
"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

import core as C
import figures as fg

FORCE = "--force" in sys.argv
CACHE = C.RESULTS_DIR / "cache"
NAMES = list(C.STATES.values())


def cached(name, fn):
    p = CACHE / f"{name}.pkl"
    if p.exists() and not FORCE:
        return pickle.loads(p.read_bytes())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = fn()
    p.write_bytes(pickle.dumps(out))
    return out


def save(df, name, index=True, fmt="%.3f"):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index)
    (C.TAB_DIR / f"{name}.tex").write_text(df.to_latex(index=index, float_format=fmt, escape=True), encoding="utf-8")


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def main():
    log("data")
    C.download()
    df, raw = C.load(log=True)
    states = df["state"].to_numpy()
    X = C.standardize(df)
    Xdf = pd.DataFrame(X, columns=C.FEATURES)
    desc = raw.groupby("state")[C.FEATURES].median().reindex(NAMES)
    desc.insert(0, "n", raw["state"].value_counts().reindex(NAMES))
    save(desc, "data_medians_by_state", fmt="%.1f")

    log("k selection")
    ktab = cached("k_selection", lambda: C.select_k(X))
    save(ktab, "k_selection", index=False)

    log("m selection (third-derivative rule)")
    msel = cached("m_selection", lambda: C.select_m(X))
    adm = cached("admissibility", lambda: C.admissibility(X))
    save(pd.DataFrame({"m": msel["grid"], "mean J": msel["Jbar"], "d1": msel["d1"], "d2": msel["d2"],
                       "d3": msel["d3"]}), "m_selection", index=False)
    save(adm, "m_admissibility", index=False)
    m3 = msel["m3"]
    rule_admissible = bool(adm.loc[np.isclose(adm["m"], m3), "Admissible"].iloc[0])
    ok = adm[adm["Admissible"]]
    m_used = m3 if rule_admissible else float(ok.iloc[(ok["m"] - m3).abs().argsort().iloc[0]]["m"])
    fg.m_selection(msel, m_used)
    log(f"m: d1={msel['m1']} d2={msel['m2']} d3={m3} admissible={rule_admissible} -> used {m_used}")

    log("fitting methods")
    def fit_all():
        fits = {"IMFCM": C.fit_imfcm(X, m_used), "k-means": C.fit_kmeans(X), "PAM": C.pam(X, C.K)}
        for name in C.COMPETITORS:
            r = C.fit_competitor(name, X, m=2.0)
            if r is not None:
                fits[name] = r
        return fits
    fits = cached(f"fits_m{m_used:g}", fit_all)
    rows, maps = [], {}
    for name, f in fits.items():
        a, mp, pred = C.agreement(f["labels"], states, f.get("memb"))
        maps[name] = (mp, pred)
        rows.append({"Method": name, **a})
    agree = pd.DataFrame(rows).set_index("Method")
    save(agree, "agreement_with_diagnosis")

    log("interpretation")
    f, (mp, pred) = fits["IMFCM"], maps["IMFCM"]
    ind = C.imfcm2_mod.compute_interpretation_indices(f["U_list"], X, f["P"], m_used)
    A = pd.DataFrame(C.ordered(f["A"], mp), index=NAMES, columns=C.FEATURES)
    CTR = pd.DataFrame(C.ordered(ind["CTR_ij"], mp), index=NAMES, columns=C.FEATURES)
    COR = pd.DataFrame(C.ordered(ind["COR_ij"], mp), index=NAMES, columns=C.FEATURES)
    prof = pd.DataFrame(C.ordered(np.vstack([X[f["labels"] == c].mean(axis=0) for c in range(C.K)]), mp),
                        index=NAMES, columns=C.FEATURES)
    clus = pd.DataFrame({"T_rel": C.ordered(ind["T_rel"][:, None], mp)[:, 0],
                         "J_rel": C.ordered(ind["J_rel"][:, None], mp)[:, 0],
                         "B_rel": C.ordered(ind["B_rel"][:, None], mp)[:, 0]}, index=NAMES)
    var = pd.DataFrame({"COR_j": ind["COR_j"], "CTR_j": ind["CTR_j"]}, index=C.FEATURES)
    for nm, t in (("A", A), ("CTR_ij", CTR), ("COR_ij", COR), ("profiles_z", prof), ("clusters", clus),
                  ("variables", var)):
        save(t.round(4), f"interpretation_{nm}", fmt="%.4f")
    km_prof = pd.DataFrame(C.ordered(np.vstack([X[fits["k-means"]["labels"] == c].mean(axis=0) for c in range(C.K)]),
                                     maps["k-means"][0]), index=NAMES, columns=C.FEATURES)
    fg.heatmaps([("(a) k-means", km_prof), ("(b) IMFCM", prof)], "cluster_profiles")
    fg.heatmaps([(r"(a) Feature weights $a_{ij}$", A), (r"(b) $\mathrm{CTR}(i,j)$", CTR)], "imfcm_weights",
                fmt="{:.3f}", cmap="Blues", center=False)

    log("coherence with the clinical diagnosis and the literature")
    d, homog = C.class_statistics(Xdf, states)
    true_prof = Xdf.groupby(states).mean().reindex(NAMES)
    coh = pd.DataFrame({
        "Signature agreement (IMFCM profile vs literature)": [C.signature_agreement(prof)],
        "Signature agreement (true diagnosis vs literature)": [C.signature_agreement(true_prof)],
    })
    save(coh, "signature_agreement", index=False)
    rho_ctr = C.rank_agreement(CTR, d)
    rho_a = C.rank_agreement(A, homog)
    save(pd.DataFrame({"Spearman(CTR, |d|)": rho_ctr, "Spearman(a_ij, 1/SD)": rho_a}), "rank_agreement")
    save(d.round(3), "true_cohen_d")
    save(homog.round(3), "true_homogeneity")
    fg.coherence(CTR, d, A, homog, rho_ctr["All cells"], rho_a["All cells"])

    log("bootstrap (B=200)")
    boot = cached(f"bootstrap_m{m_used:g}", lambda: {
        "IMFCM": C.bootstrap(X, f["labels"], "IMFCM", m=m_used),
        "k-means": C.bootstrap(X, fits["k-means"]["labels"], "k-means"),
        "PAM": C.bootstrap(X, fits["PAM"]["labels"], "PAM")})
    stab = {}
    for meth, b in boot.items():
        order = [{v: k for k, v in maps[meth][0].items()}[s] for s in NAMES]
        stab[meth] = b["jaccard"][order]
    stab_tab = pd.DataFrame(stab, index=NAMES).T
    stab_tab["Median bootstrap ARI"] = [np.median(b["ari"]) for b in boot.values()]
    save(stab_tab.round(3), "stability")
    fg.stability(stab)
    inv = {v: k for k, v in mp.items()}
    order = [inv[s] for s in NAMES]
    Ab, CTRb = boot["IMFCM"]["A"][:, order], boot["IMFCM"]["CTR"][:, order]
    ci = lambda arr: pd.DataFrame([[f"{np.median(arr[:, i, j]):.3f} ({np.percentile(arr[:, i, j], 2.5):.3f}-"
                                    f"{np.percentile(arr[:, i, j], 97.5):.3f})" for j in range(len(C.FEATURES))]
                                   for i in range(C.K)], index=NAMES, columns=C.FEATURES)
    save(ci(Ab), "bootstrap_A_ci")
    save(ci(CTRb), "bootstrap_CTR_ci")
    top_keep = pd.DataFrame({
        "Top a_ij variable": [A.loc[s].idxmax() for s in NAMES],
        "P(top a_ij kept)": [np.mean(Ab[:, i].argmax(axis=1) == A.columns.get_loc(A.loc[s].idxmax()))
                             for i, s in enumerate(NAMES)],
        "Top CTR variable": [CTR.loc[s].idxmax() for s in NAMES],
        "P(top CTR kept)": [np.mean(CTRb[:, i].argmax(axis=1) == CTR.columns.get_loc(CTR.loc[s].idxmax()))
                            for i, s in enumerate(NAMES)]}, index=NAMES)
    save(top_keep.round(3), "bootstrap_top_variable")

    log("memberships vs diagnosis")
    correct = pred == states
    memb = f["memb"]
    top = memb.max(axis=1)
    ov = C.overlap_metrics(memb)
    mw = mannwhitneyu(top[correct], top[~correct], alternative="greater")
    mem_tab = pd.DataFrame({"Concordant": [correct.sum(), np.median(top[correct])],
                            "Discordant": [(~correct).sum(), np.median(top[~correct])]},
                           index=["n", "Median largest membership"]).T
    save(mem_tab, "membership_vs_diagnosis")
    auc = roc_auc_score(~correct, 1 - top) if (~correct).any() else np.nan
    fg.memberships(Xdf, states, memb, correct)

    log("interpretation across admissible m and on the raw scale")
    def across_m():
        rows = []
        for m in adm.loc[adm["Admissible"], "m"]:
            r = C.fit_imfcm(X, m)
            a_, mp_, _ = C.agreement(r["labels"], states, r["memb"])
            i_ = C.imfcm2_mod.compute_interpretation_indices(r["U_list"], X, r["P"], m)
            A_ = pd.DataFrame(C.ordered(r["A"], mp_), index=NAMES, columns=C.FEATURES)
            CTR_ = pd.DataFrame(C.ordered(i_["CTR_ij"], mp_), index=NAMES, columns=C.FEATURES)
            rows.append({"m": m, **a_, "Spearman(a_ij, main)": C.rank_agreement(A_, A)["All cells"],
                         "Spearman(CTR, main)": C.rank_agreement(CTR_, CTR)["All cells"],
                         "Spearman(CTR, |d|)": C.rank_agreement(CTR_, d)["All cells"],
                         "Spearman(a_ij, 1/SD)": C.rank_agreement(A_, homog)["All cells"]})
        return pd.DataFrame(rows)
    save(cached(f"across_m_{m_used:g}", across_m), "interpretation_across_admissible_m", index=False)

    def raw_scale():
        Xr = C.standardize(raw)
        s, a_ = C.select_m(Xr), C.admissibility(Xr)
        r = C.fit_imfcm(Xr, s["m3"])
        ag, _, _ = C.agreement(r["labels"], states, r["memb"])
        return {"m1": s["m1"], "m2": s["m2"], "m3": s["m3"],
                "m3 admissible": bool(a_.loc[np.isclose(a_["m"], s["m3"]), "Admissible"].iloc[0]),
                "max a_ij at m3": float(r["A"].max()), **ag}
    raw_res = cached("raw_scale", raw_scale)
    save(pd.DataFrame([raw_res]), "sensitivity_raw_scale", index=False)

    summary = {"n": len(df), "k": C.K, "m": {"d1": msel["m1"], "d2": msel["m2"], "d3": m3,
                                             "rule_admissible": rule_admissible, "used": m_used},
               "admissible_m": list(adm.loc[adm["Admissible"], "m"]),
               "agreement": agree.round(4).to_dict(orient="index"),
               "signature_agreement": coh.iloc[0].to_dict(),
               "rank_agreement": {"CTR_vs_d": rho_ctr.round(3).to_dict(), "A_vs_homog": rho_a.round(3).to_dict()},
               "stability": stab_tab.round(3).to_dict(orient="index"),
               "membership": {"median_max": ov["median_max"], "frac_max_below_05": ov["frac_max_below_05"],
                              "frac_ambiguous": ov["frac_ambiguous"], "n_discordant": int((~correct).sum()),
                              "mannwhitney_p": float(mw.pvalue), "auc_low_membership_for_discordance": float(auc)},
               "raw_scale": raw_res}
    (C.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
