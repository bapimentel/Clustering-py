"""Analysis of E09 (regimes of advantage around S1/S2) following the hypotheses registered in
config/protocol.json (E09_hypotheses). D = ARI(Auto_RMFCM) - max ARI over the six
competitors, per replica (rule fixed before the results). Outputs results/summaries/e09_*.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

RAW = HERE / "results" / "raw"
SUM = HERE / "results" / "summaries"
COMP = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD"]


def load():
    parts = [pd.read_csv(f, low_memory=False) for f in [RAW / "main_explore.csv", RAW / "main_explore_F.csv"] if f.exists()]
    df = pd.concat(parts, ignore_index=True)
    return df[df["method"] != "ALL"]


def per_rep(df):
    W = df.pivot_table(index=["cond", "rep"], columns="method", values="ARI", aggfunc="first")
    W["best_comp"] = W[COMP].max(axis=1)
    W["best_comp_name"] = W[COMP].idxmax(axis=1)
    for m in ["Auto_RMFCM", "RMFCM", "RMFCM_Upper"]:
        W[f"D_{m}"] = W[m] - W["best_comp"]
    return W


def main():
    rng = np.random.default_rng(909)
    df = load()
    W = per_rep(df)
    # condition table
    t = W.groupby(level=0).mean(numeric_only=True)
    t.to_csv(SUM / "e09_condition_means.csv")
    rows = []
    # H9_1, H9_2: anchors
    for cond in ["E09_S1", "E09_S2"]:
        s = W.loc[cond]
        for m in ["Auto_RMFCM", "RMFCM"]:
            rows.append({"hyp": "H9_1", "cond": cond, "contrast": f"{m} - best competitor", **A.describe(s[m] - s["best_comp"], rng)})
            for c in ["GK", "FCM_D", "FCM_S", "FCM_WD"]:
                rows.append({"hyp": "H9_1_detail", "cond": cond, "contrast": f"{m} - {c}", **A.describe(s[m] - s[c], rng)})
            rows.append({"hyp": "H9_2", "cond": cond, "contrast": f"{m} - MFCM0", **A.describe(s[m] - s["MFCM0"], rng)})
    # H9_8: raw scale and irrelevant columns (paired with the anchor by replica)
    a = W.loc["E09_S1"]["D_Auto_RMFCM"]
    for cond in ["E09_S1_standard", "E09_S1_extra_irr"]:
        if cond in W.index.get_level_values(0):
            b = W.loc[cond]["D_Auto_RMFCM"]
            j = a.index.intersection(b.index)
            rows.append({"hyp": "H9_8", "cond": cond, "contrast": f"D({cond}) - D(E09_S1)", **A.describe((b.loc[j] - a.loc[j]).values, rng)})
    # one-factor sweeps: conditional effect of each intervention vs the anchor
    for cond in sorted(set(W.index.get_level_values(0))):
        if cond.startswith("E09_") and cond not in ("E09_S1", "E09_S2", "E09_S1_standard", "E09_S1_extra_irr"):
            b = W.loc[cond]["D_Auto_RMFCM"]
            j = a.index.intersection(b.index)
            rows.append({"hyp": "sweep", "cond": cond, "contrast": f"D({cond}) - D(E09_S1)", **A.describe((b.loc[j] - a.loc[j]).values, rng)})
    res = pd.DataFrame(rows)
    fam = res["hyp"].isin(["H9_1", "H9_2", "H9_8"])
    res.loc[fam, "p_holm"] = A.holm(res.loc[fam, "p"].values)
    # 2^5 factorial: H9_3 ... H9_7
    fac = W[W.index.get_level_values(0).str.startswith("E09F_")].reset_index()
    if len(fac):
        lv = fac["cond"].str.extract(r"pm([0-9.]+)_n(\d+)_sy([0-9.]+)_k([0-9.]+)_sx([0-9.]+)").astype(float)
        fac[["pm", "n", "sy", "k", "sx"]] = lv.values
        fac["rare"] = (fac["pm"] < 0.2).astype(int)
        fac["small_n"] = (fac["n"] == 200).astype(int)
        fac["ysep"] = (fac["sy"] > 3).astype(int)
        fac["inv"] = (fac["k"] > 2).astype(int)
        fac["xsep"] = (fac["sx"] > 0).astype(int)
        import statsmodels.formula.api as smf
        effs = []
        for resp in ["D_Auto_RMFCM", "D_RMFCM", "Auto_RMFCM", "best_comp"]:
            mod = smf.ols(f"{resp} ~ (rare + small_n + ysep + inv + xsep)**2", data=fac).fit(
                cov_type="cluster", cov_kwds={"groups": fac["rep"]})
            (SUM / f"e09_factorial_{resp}.txt").write_text(mod.summary().as_text(), encoding="utf-8")
            ci = mod.conf_int()
            for name in mod.params.index:
                effs.append({"response": resp, "term": name, "coef": mod.params[name], "ci_lo": ci.loc[name, 0],
                             "ci_hi": ci.loc[name, 1], "p": mod.pvalues[name]})
        E = pd.DataFrame(effs)
        main_terms = {"rare": "H9_3", "small_n": "H9_4", "ysep": "H9_5", "inv": "H9_6", "xsep": "H9_7"}
        sel = (E["response"] == "D_Auto_RMFCM") & E["term"].isin(main_terms)
        E.loc[sel, "hyp"] = E.loc[sel, "term"].map(main_terms)
        E.loc[sel, "p_holm"] = A.holm(E.loc[sel, "p"].values)
        E.to_csv(SUM / "e09_factorial_effects.csv", index=False)
        cells = fac.groupby(["pm", "n", "sy", "k", "sx"])[["Auto_RMFCM", "RMFCM", "MFCM0", "best_comp", "D_Auto_RMFCM", "D_RMFCM"]].mean()
        wins = fac.groupby(["pm", "n", "sy", "k", "sx"])["D_Auto_RMFCM"].apply(lambda x: float(np.mean(x > 0)))
        cells["P(Auto > best)"] = wins
        cells.to_csv(SUM / "e09_factorial_cells.csv")
    res.to_csv(SUM / "e09_hypotheses.csv", index=False)
    print(res[["hyp", "cond", "contrast", "mean", "ci_lo", "ci_hi", "wins", "p"]].round(3).to_string())


if __name__ == "__main__":
    main()
