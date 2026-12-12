"""Secondary analyses: factorial model and maps, grid (oracle, regret, gain retention,
RMFCM-Grid by Xie-Beni, non-inferiority), m-sensitivity, E08 calibration table,
fixed-prototype diagnostics. Outputs in results/summaries/ and figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

SUM = HERE / "results" / "summaries"
RAW = HERE / "results" / "raw"


# ---------------------------------------------------------------- factorial
def factorial_tables(df, man, rng):
    fac = {cid: c for cid, c in man.items() if c["family"] == "factorial"}
    d = df[df["cond"].isin(fac)].copy()
    for k in ["geometry", "a", "pmin", "D_target", "direction"]:
        d[k] = d["cond"].map(lambda c, k=k: fac[c][k])
    W = d.pivot_table(index=["cond", "rep"], columns="method", values="ARI", aggfunc="first")
    rows = []
    for cond, s in W.groupby(level=0):
        c = fac[cond]
        base = {"cond": cond, "geometry": c["geometry"], "a": c["a"], "pmin": c["pmin"], "D": c["D_target"], "dir": c["direction"]}
        for meth in A.PROP + A.COMP:
            if meth in s:
                x = s[meth].values
                rows.append({**base, "quantity": f"ARI_{meth}", "mean": np.nanmean(x), "ci_lo": A.boot_ci(x, rng, 2000)[0],
                             "ci_hi": A.boot_ci(x, rng, 2000)[1]})
        for a_, b_ in [("Auto_RMFCM", "MFCM0"), ("Auto_RMFCM", "FCM"), ("Auto_RMFCM", "FCM_WD"), ("RMFCM", "MFCM0"),
                       ("Auto_RMFCM", "RMFCM_Upper"), ("Auto_RMFCM", "GK"), ("Auto_RMFCM", "FCM_D"), ("Auto_RMFCM", "FCM_S")]:
            dd = (s[a_] - s[b_]).values
            lo, hi = A.boot_ci(dd, rng, 2000)
            rows.append({**base, "quantity": f"{a_}-{b_}", "mean": np.nanmean(dd), "ci_lo": lo, "ci_hi": hi,
                         "wins": float(np.mean(dd > 1e-12)), "losses": float(np.mean(dd < -1e-12))})
    out = pd.DataFrame(rows)
    out.to_csv(SUM / "factorial_cells.csv", index=False)
    # descriptive linear model of the paired difference with replica-cluster-robust SE
    try:
        import statsmodels.formula.api as smf
        dd = d[d["method"].isin(["Auto_RMFCM", "MFCM0"])].pivot_table(
            index=["cond", "rep", "geometry", "a", "pmin", "D_target", "direction"], columns="method", values="ARI").reset_index()
        dd["Y"] = dd["Auto_RMFCM"] - dd["MFCM0"]
        dd["loga"] = np.log10(dd["a"])
        an = dd[dd["geometry"] != "iso"]
        mod = smf.ols("Y ~ C(geometry) * loga + C(geometry) * C(pmin) + loga:C(pmin) + C(geometry) * C(direction) + C(D_target)",
                      data=an).fit(cov_type="cluster", cov_kwds={"groups": an["rep"]})
        (SUM / "factorial_model_auto_minus_mfcm0.txt").write_text(mod.summary().as_text(), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        (SUM / "factorial_model_auto_minus_mfcm0.txt").write_text(f"model not fitted: {e!r}", encoding="utf-8")
    return out


# ---------------------------------------------------------------- grid
def grid_analysis(rng, block="confirm"):
    f = RAW / f"grid_{block}.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f, low_memory=False)
    g = g[g["method"] != "ALL"]
    # main results of the block, including split files such as main_explore_F.csv
    mfiles = [RAW / f"main_{block}.csv"] + sorted(RAW.glob(f"main_{block}_*.csv"))
    m = pd.concat([pd.read_csv(x, low_memory=False) for x in mfiles if x.exists()], ignore_index=True)
    sfx = "" if block == "confirm" else f"_{block}"
    m = m[m["method"].isin(["Auto_RMFCM", "MFCM0", "RMFCM", "RMFCM_Upper"])]
    gridm = g[g["method"].str.startswith("GRID_")].copy()
    rows, ni = [], []
    for cond, gc in gridm.groupby("cond"):
        Wg = gc.pivot_table(index="rep", columns="beta", values="ARI", aggfunc="first")
        Wxb = gc.pivot_table(index="rep", columns="beta", values="XB", aggfunc="first")
        Wfs = gc.pivot_table(index="rep", columns="beta", values="FS", aggfunc="first")
        mc = m[m["cond"] == cond].pivot_table(index="rep", columns="method", values="ARI", aggfunc="first")
        reps = Wg.index.intersection(mc.index)
        if len(reps) == 0:
            continue
        Wg, Wxb, Wfs, mc = Wg.loc[reps], Wxb.loc[reps], Wfs.loc[reps], mc.loc[reps]
        best_beta_scen = Wg.mean().idxmax()                  # scenario oracle (optimistic: same replicas)
        oracle_rep = Wg.max(axis=1)                          # replica oracle
        # calibration/evaluation split for a realistic fixed choice: odd replicas choose, even evaluate
        cal_r, ev_r = reps[reps % 2 == 1], reps[reps % 2 == 0]
        beta_cal = Wg.loc[cal_r].mean().idxmax()
        # RMFCM-Grid by Xie-Beni (lower better; ties -> smallest beta), FS sensitivity (higher better)
        def pick(W, low=True):
            out = []
            for r in W.index:
                s = W.loc[r].dropna()
                if s.empty:
                    out.append(np.nan); continue
                v = s.min() if low else s.max()
                out.append(min(s.index[s == v]))
            return pd.Series(out, index=W.index)
        b_xb, b_fs = pick(Wxb, True), pick(Wfs, False)
        ari_xb = pd.Series([Wg.loc[r, b] if np.isfinite(b) else np.nan for r, b in b_xb.items()], index=reps)
        ari_fs = pd.Series([Wg.loc[r, b] if np.isfinite(b) else np.nan for r, b in b_fs.items()], index=reps)
        auto = mc["Auto_RMFCM"]
        regret = oracle_rep - auto
        regret_incl = np.maximum(oracle_rep, auto) - auto
        den = oracle_rep - mc["MFCM0"]
        valid = den > 0.01
        gr_rep = ((auto - mc["MFCM0"]) / den)[valid]
        gr_means = (auto.mean() - mc["MFCM0"].mean()) / (Wg[best_beta_scen].mean() - mc["MFCM0"].mean()) \
            if (Wg[best_beta_scen].mean() - mc["MFCM0"].mean()) > 0.01 else np.nan
        H = g[(g["cond"] == cond)].groupby("rep")["H"].first()
        rows.append({"cond": cond, "n": len(reps), "beta_oracle_scenario": best_beta_scen,
                     "ARI_oracle_scenario": Wg[best_beta_scen].mean(), "beta_oracle_calsplit": beta_cal,
                     "ARI_calsplit_eval": Wg.loc[ev_r, beta_cal].mean(), "ARI_oracle_replica": oracle_rep.mean(),
                     "ARI_auto": auto.mean(), "ARI_MFCM0": mc["MFCM0"].mean(), "ARI_fixed": mc["RMFCM"].mean(),
                     "ARI_upper": mc["RMFCM_Upper"].mean(), "ARI_grid_XB": ari_xb.mean(), "ARI_grid_FS": ari_fs.mean(),
                     "regret_mean": regret.mean(), "regret_incl_auto_mean": regret_incl.mean(),
                     "gain_ret_rep_median": float(gr_rep.median()) if len(gr_rep) else np.nan, "gain_ret_n_valid": int(valid.sum()),
                     "gain_ret_ratio_of_means": gr_means, "H_median": float(H.median()),
                     "oracle_at_edge": bool(best_beta_scen in (Wg.columns.min(), Wg.columns.max()))})
        d = (auto - ari_xb).values
        lo, hi = A.boot_ci(d, rng)
        ni.append({"cond": cond, "contrast": "Auto - Grid(XB)", "mean": np.nanmean(d), "ci_lo": lo, "ci_hi": hi,
                   "noninferior_0.02": bool(lo > -0.02)})
    res = pd.DataFrame(rows)
    res.to_csv(SUM / f"grid_oracle_regret{sfx}.csv", index=False)
    pd.DataFrame(ni).to_csv(SUM / f"noninferiority_auto_vs_grid{sfx}.csv", index=False)
    # beta curves for figure 5
    curves = gridm.groupby(["cond", "beta"])["ARI"].agg(["mean", "std", "count"]).reset_index()
    curves.to_csv(SUM / f"grid_beta_curves{sfx}.csv", index=False)
    alph = g[g["method"].str.startswith("ALPHA_")].groupby(["cond", "method"])["ARI"].mean().reset_index()
    alph.to_csv(SUM / f"alpha_sweep{sfx}.csv", index=False)
    return res


def msens_analysis(block="confirm"):
    f = RAW / f"msens_{block}.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f, low_memory=False)
    g = g[g["method"] != "ALL"]
    g["protocol"] = g["method"].str.split("_", n=1).str[1]
    out = g.groupby(["cond", "m", "protocol"]).agg(ARI=("ARI", "mean"), sd=("ARI", "std"), lam=("lam", "median"),
                                                     n=("ARI", "count")).reset_index()
    out.to_csv(SUM / "msens.csv", index=False)
    return out


def e08_table(df, man):
    d = df[df["family"] == "E08"]
    a = d[d["method"] == "Auto_RMFCM"].groupby("cond").agg(p=("p", "first"), p_raw=("p_raw", "first"),
                                                            nJplus=("nJplus", "median"), H=("H", "median"),
                                                            lam=("lam_auto", "median"), cal_status=("cal_status", "first"),
                                                            argmin=("cal_argmin", "first"), argmax=("cal_argmax", "first"))
    W = d.pivot_table(index="cond", columns="method", values="ARI", aggfunc="mean")
    occ = d[d["method"] == "Auto_RMFCM"].groupby("cond")["n_occupied"].apply(lambda x: float(np.mean(x < 2)))
    t = a.join(W[[c for c in ["MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM", "FCM", "FCM_S", "FCM_D", "GK"] if c in W]])
    t["collapse_rate_auto"] = occ
    t.to_csv(SUM / "e08_table.csv")
    return t


if __name__ == "__main__":
    block = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    SUM.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    df, man = A.load("main", block)
    if (df["family"] == "factorial").any():
        factorial_tables(df, man, rng)
    if (df["family"] == "E08").any():
        e08_table(df, man)
    grid_analysis(rng, block)
    msens_analysis(block)
    print("done")
