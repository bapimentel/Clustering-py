"""Pre-registered design: every condition of the study, built before any result.

build_manifest() returns a list of condition dicts with a stable ID, family, paired
control, intervention text and the full population parameters. Duplicates are removed
only by declared mathematical equivalence (identical population parameters and
transformations), never by performance. design.json / scenario_manifest.csv are
written by `python -P design.py`.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generators import C, Cswap, DIRECTIONS, corr_cov, mean_for_separation, trace_normalized

HERE = Path(__file__).resolve().parent
N0, M0 = 500, 2.0
A_MOT = 100.0
CM, CS, CW = C(A_MOT), Cswap(A_MOT), C(10.0)           # diag(10, .1), diag(.1, 10), C(10)
MU_FIXED_Y = np.array([0.0, 3.0 * np.sqrt(0.1)])       # C01 mean, direction Y
MU_FIXED_X = np.array([3.0 * np.sqrt(10.0), 0.0])      # C06 mean, direction X


def _cond(cid, family, S1, S2, props=(0.5, 0.5), D=3.0, direction="Y", n=N0, control="", intervention="",
          mu2=None, priority=1, **extra):
    S1, S2 = np.asarray(S1, float), np.asarray(S2, float)
    if mu2 is None:
        mu2 = mean_for_separation(D, DIRECTIONS[direction], S1, S2) if D > 0 else np.zeros(S1.shape[0])
        mean_rule = "D-fixed"
    else:
        mean_rule = "absolute-fixed"
    c = {"id": cid, "family": family, "control": control, "intervention": intervention, "priority": priority,
         "n": n, "p": int(S1.shape[0]), "c": 2, "m": M0, "props": list(map(float, props)),
         "mus": [[0.0] * S1.shape[0], list(map(float, mu2))], "Sigmas": [S1.tolist(), S2.tolist()],
         "D_target": float(D), "direction": direction, "mean_rule": mean_rule}
    c.update(extra)
    return c


# ---------------------------------------------------------------- motivating paired scenarios (Section 5)
def motivating():
    out = [
        _cond("C00", "motivating", np.eye(2), np.eye(2), control="", intervention="isotropic control"),
        _cond("C01", "motivating", CM, CM, control="C00", intervention="common anisotropy, D fixed"),
        _cond("C02", "motivating", CM, CW, control="C01", intervention="different anisotropy"),
        _cond("C03", "motivating", CM, CS, control="C01", intervention="swap of dominant axes of group 2"),
        _cond("C04", "motivating", CM, CM, props=(0.9, 0.1), control="C01", intervention="imbalance only"),
        _cond("C05", "motivating", CM, CS, props=(0.9, 0.1), control="C03", intervention="imbalance only"),
        _cond("C06", "motivating", CM, CM, direction="X", control="C01", intervention="separation direction"),
        _cond("C07", "motivating", CM, CS, direction="X", control="C03", intervention="separation direction"),
        _cond("C08", "motivating", CM, CS, D=1.0, control="C03", intervention="more overlap"),
        _cond("C09", "motivating", CM, CS, D=6.0, control="C03", intervention="less overlap"),
        _cond("C10", "motivating", CS, CM, props=(0.9, 0.1), control="C05",
              intervention="swap majority/minority geometry"),
        _cond("C11", "motivating", CM, 0.25 * CM, control="C01", intervention="smaller volume of group 2"),
        _cond("C12", "motivating", CM, 4.0 * CM, control="C01", intervention="larger volume of group 2"),
        _cond("C13", "motivating", CM, CW, props=(0.9, 0.1), control="C02",
              intervention="imbalance with different anisotropies"),
        _cond("C14", "motivating", CM, np.diag([5.0, 0.4]), control="C01",
              intervention="X variance down, Y up, X still dominant (shape + volume)"),
        _cond("C14a", "motivating", CM, C(12.5), control="C01", intervention="C14 decomposition: shape only (det 1)"),
        _cond("C15", "motivating", np.eye(2), np.eye(2), D=0.0, control="C00", intervention="no group structure"),
    ]
    # same absolute means as C01 (identification panel, D not controlled)
    for base, S1, S2 in [("C00", np.eye(2), np.eye(2)), ("C02", CM, CW), ("C03", CM, CS), ("C11", CM, 0.25 * CM),
                         ("C12", CM, 4.0 * CM), ("C14", CM, np.diag([5.0, 0.4])), ("C14a", CM, C(12.5))]:
        out.append(_cond(f"F{base[1:]}", "motivating_fixedmean", S1, S2, mu2=MU_FIXED_Y, control="C01",
                         intervention=f"{base} covariances with the absolute means of C01"))
    # trace-normalized sensitivity protocol (not mixed with the det-1 estimates)
    for base, S1, S2 in [("C01", CM, CM), ("C03", CM, CS), ("C05", CM, CS)]:
        props = (0.9, 0.1) if base == "C05" else (0.5, 0.5)
        out.append(_cond(f"T{base[1:]}", "motivating_trace", trace_normalized(S1), trace_normalized(S2),
                         props=props, control=base, intervention="trace-normalized covariances", priority=2))
    return out


# ---------------------------------------------------------------- main factorial (Section 6)
def factorial():
    out = []
    geoms = {"iso": None, "common": lambda a: (C(a), C(a)), "hetero": lambda a: (C(a), C(np.sqrt(a))),
             "inverted": lambda a: (C(a), Cswap(a))}
    for g, f in geoms.items():
        alist = [1.0] if g == "iso" else [10.0, 40.0, 400.0]
        dirs = ["Y"] if g == "iso" else ["X", "Y"]   # iso X/Y equivalent in distribution (declared)
        for a in alist:
            S1, S2 = (np.eye(2), np.eye(2)) if g == "iso" else f(a)
            for pm in [0.10, 0.25, 0.50]:
                for D in [1.0, 3.0, 6.0]:
                    for d in dirs:
                        cid = f"FAC_{g}_a{a:g}_p{pm:g}_D{D:g}_{d}"
                        out.append(_cond(cid, "factorial", S1, S2, props=(1 - pm, pm), D=D, direction=d,
                                         geometry=g, a=a, pmin=pm, intervention="factorial cell"))
    # covariance swap between groups on the imbalanced subset (minority 0.10)
    for g, f in [("hetero", geoms["hetero"]), ("inverted", geoms["inverted"])]:
        for a in [10.0, 40.0, 400.0]:
            S1, S2 = f(a)
            for D in [1.0, 3.0, 6.0]:
                for d in ["X", "Y"]:
                    out.append(_cond(f"FACSW_{g}_a{a:g}_p0.1_D{D:g}_{d}", "factorial_swap", S2, S1, props=(0.9, 0.1),
                                     D=D, direction=d, geometry=g + "_swapped", a=a, pmin=0.1, priority=2,
                                     control=f"FAC_{g}_a{a:g}_p0.1_D{D:g}_{d}",
                                     intervention="covariances swapped between majority and minority"))
    return out


# ---------------------------------------------------------------- E08: positive-MAD rule (highest priority)
def e08():
    out = []
    bases = {"C01": dict(S1=CM, S2=CM, props=(0.5, 0.5)), "C05": dict(S1=CM, S2=CS, props=(0.9, 0.1))}
    for b, kw in bases.items():
        mk = lambda cid, extras, inter: _cond(cid, "E08", kw["S1"], kw["S2"], props=kw["props"], control=b,
                                             intervention=inter, extras=extras)
        out.append(mk(f"E08_{b}_const", [{"kind": "constant", "value": 7.0}], "constant column (removed before p)"))
        for pr in [0.05, 0.25, 0.49]:
            out.append(mk(f"E08_{b}_bern{pr:g}", [{"kind": "bernoulli_indep", "prob": pr}],
                          f"independent Bernoulli({pr}) column, no signal"))
        out.append(mk(f"E08_{b}_binfo", [{"kind": "bernoulli_info", "probs": [0.1, 0.6]}],
                      "informative binary (P(1)=0.1 vs 0.6)"))
        out.append(mk(f"E08_{b}_bmatch", [{"kind": "bernoulli_matched", "probs": [0.1, 0.6]}],
                      "binary with the same marginal count, no signal"))
        for tau in [0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]:
            out.append(mk(f"E08_{b}_tau{tau:g}", [{"kind": "transition", "prob": 0.3, "tau": tau}],
                          f"mostly-zero column with continuous perturbation tau={tau}"))
        for sd in [1e-3, 1e3]:
            out.append(mk(f"E08_{b}_irr{sd:g}", [{"kind": "irrelevant", "sd": sd}],
                          f"irrelevant continuous column sd={sd}"))
    return out


# ---------------------------------------------------------------- E01 sweeps
def e01():
    out = []
    for a in [1, 2, 5, 10, 20, 40, 100, 200, 400]:
        out.append(_cond(f"E01_aniso_common_a{a}", "E01", C(a), C(a), a=float(a), intervention="anisotropy sweep (common)"))
        out.append(_cond(f"E01_aniso_inv_a{a}", "E01", C(a), Cswap(a), a=float(a), intervention="anisotropy sweep (inverted)"))
    for pm in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02]:
        out.append(_cond(f"E01_imb_C01_p{pm:g}", "E01", CM, CM, props=(1 - pm, pm), pmin=pm, intervention="imbalance sweep"))
        out.append(_cond(f"E01_imb_C03_p{pm:g}", "E01", CM, CS, props=(1 - pm, pm), pmin=pm, intervention="imbalance sweep"))
    for b, S1, S2 in [("C01", CM, CM), ("C03", CM, CS)]:
        out.append(_cond(f"E01_imb_{b}_p0.02_n5000", "E01", S1, S2, props=(0.98, 0.02), n=5000, pmin=0.02,
                         reservoir=5000, intervention="2% minority with n=5000 (rarity vs scarcity)", priority=2))
    for D in [0, 0.5, 1, 2, 3, 4, 6]:
        out.append(_cond(f"E01_sep_C01_D{D:g}", "E01", CM, CM, D=float(D), intervention="separation sweep"))
        out.append(_cond(f"E01_sep_C03_D{D:g}", "E01", CM, CS, D=float(D), intervention="separation sweep"))
    out.append(_cond("E01_diag_C01", "E01", CM, CM, direction="D", intervention="diagonal direction"))
    out.append(_cond("E01_diag_C03", "E01", CM, CS, direction="D", intervention="diagonal direction"))
    return out


# ---------------------------------------------------------------- E02 correlation and rotation
def e02():
    out = []
    sd = np.sqrt(np.diag(CM))
    for r1, r2 in [(0, 0), (0.5, 0.5), (0.9, 0.9), (0.9, 0), (0.9, -0.9)]:
        out.append(_cond(f"E02_corr_{r1:g}_{r2:g}", "E02", corr_cov(sd, r1), corr_cov(sd, r2), mu2=MU_FIXED_Y,
                         control="E02_corr_0_0", intervention=f"within-group correlation ({r1},{r2}), means fixed"))
    for b, S1, S2 in [("C01", CM, CM), ("C03", CM, CS)]:
        for th in [0, 15, 30, 45, 60, 75, 90]:
            out.append(_cond(f"E02_rot_{b}_t{th}", "E02", S1, S2, control=f"E02_rot_{b}_t0",
                             intervention=f"rotation of the same points by {th} deg",
                             transforms=[{"kind": "rotate", "theta": th}], lam_from_base=True))
    return out


# ---------------------------------------------------------------- E03 dimensionality
def e03():
    out = []
    for p in [2, 3, 5, 10, 20, 50, 100]:
        I = np.eye(p)
        mu = np.full(p, 3.0 / np.sqrt(p))
        out.append(_cond(f"E03_fixed_p{p}", "E03", I, I, mu2=mu, intervention="fixed total signal D=3"))
        mu_g = np.full(p, 1.0)
        out.append(_cond(f"E03_grow_p{p}", "E03", I, I, mu2=mu_g, intervention=f"growing signal, joint D={np.sqrt(p):.2f}"))
        # heterogeneous extension: group 1 anisotropic in the first two axes, D fixed in Sbar metric
        S1 = np.eye(p); S1[0, 0], S1[1, 1] = 10.0, 0.1
        S2 = np.eye(p); S2[0, 0], S2[1, 1] = 0.1, 10.0
        e = np.zeros(p); e[1] = 1.0
        out.append(_cond(f"E03_inv_p{p}", "E03", S1, S2, mu2=mean_for_separation(3.0, e, S1, S2),
                         intervention="C03-like groups plus p-2 isotropic noise dimensions", priority=2))
    for b, S1, S2 in [("C01", CM, CM), ("C03", CM, CS)]:
        for q in [2, 5, 10]:
            out.append(_cond(f"E03_dup_{b}_q{q}", "E03", S1, S2, control=b, extras=[{"kind": "duplicate", "q": q}],
                             intervention=f"uniform exact duplication q={q}"))
        for s in [0.01, 1.0, 100.0]:
            out.append(_cond(f"E03_irr_{b}_sd{s:g}", "E03", S1, S2, control=b, extras=[{"kind": "irrelevant", "sd": s}],
                             intervention=f"irrelevant variable sd={s}"))
        out.append(_cond(f"E03_copy_{b}", "E03", S1, S2, control=b,
                         extras=[{"kind": "copy_noise", "col": 1, "sd": 0.01}], intervention="noisy copy of Y"))
    return out


# ---------------------------------------------------------------- E04, E05, E06, E07
def e04():
    out = []
    for n in [100, 200, 500, 1000, 5000]:
        out.append(_cond(f"E04_n{n}_C03", "E04", CM, CS, n=n, reservoir=max(n, 500), intervention=f"sample size n={n}"))
    for c in [2, 3, 5, 8, 10]:
        ang = 2 * np.pi * np.arange(c) / c
        rad = 4.0 / (2 * np.sin(np.pi / c)) if c > 2 else 2.0      # min distance between centres = 4
        mus = [[rad * np.cos(t), rad * np.sin(t)] for t in ang]
        covs = [(C(10.0) if i % 2 == 0 else Cswap(10.0)) * 0.1 for i in range(c)]
        cond = {"id": f"E04_c{c}", "family": "E04", "control": "", "priority": 2, "intervention": f"c={c} groups",
                "n": 100 * c, "p": 2, "c": c, "m": M0, "props": [1.0 / c] * c, "mus": mus,
                "Sigmas": [S.tolist() for S in covs], "D_target": float("nan"), "direction": "", "mean_rule": "polygon"}
        out.append(cond)
    return out


def e05():
    out = []
    for b, S1, S2, props in [("C01", CM, CM, (0.5, 0.5)), ("C05", CM, CS, (0.9, 0.1))]:
        box = [[-4 * np.sqrt(10), 4 * np.sqrt(10)], [-4 * np.sqrt(10), 4 * np.sqrt(10)]]
        for kind in ["uniform", "directional", "localized"]:
            for frac in [0.01, 0.05, 0.10, 0.20]:
                cont = {"kind": kind, "frac": frac, "box": box, "point": [3 * np.sqrt(10), 3 * np.sqrt(10)], "spread": [0.3, 0.3]}
                out.append(_cond(f"E05_{b}_{kind}_{frac:g}", "E05", S1, S2, props=props, control=b, priority=3,
                                 contamination=cont, intervention=f"{kind} contamination {frac}"))
        for shape, par in [("t", 3), ("t", 5), ("t", 10), ("laplace", None), ("uniform_ellipsoid", None), ("skew", None)]:
            out.append(_cond(f"E05_{b}_{shape}{par or ''}", "E05", S1, S2, props=props, control=b, priority=3, shape=shape,
                             shape_par=par, intervention=f"{shape} latent shape (same covariance)"))
    return out


def e06():
    out = []
    for b, S1, S2 in [("C01", CM, CM), ("C03", CM, CS)]:
        for name in ["standard", "robust", "minmax", "pca_whiten"]:
            out.append(_cond(f"E06_{b}_{name}", "E06", S1, S2, control=b, transforms=[{"kind": "preprocess", "name": name}],
                             intervention=f"{name} preprocessing", lam_from_base=True))
        for s in [0.01, 0.1, 10, 100]:
            out.append(_cond(f"E06_{b}_gs{s:g}", "E06", S1, S2, control=b, transforms=[{"kind": "scale_global", "s": s}],
                             intervention=f"global scale {s}", lam_from_base=True))
            out.append(_cond(f"E06_{b}_os{s:g}", "E06", S1, S2, control=b, transforms=[{"kind": "scale_one", "s": s, "col": 0}],
                             intervention=f"scale of X by {s}", lam_from_base=True))
        out.append(_cond(f"E06_{b}_translate", "E06", S1, S2, control=b, transforms=[{"kind": "translate", "shift": [50.0, -20.0]}],
                         intervention="translation (sanity)"))
        out.append(_cond(f"E06_{b}_permute", "E06", S1, S2, control=b, transforms=[{"kind": "permute_cols", "order": [1, 0]}],
                         intervention="attribute permutation (sanity)"))
    return out


def e07():
    out = []
    for b, S1, S2, props in [("C01", CM, CM, (0.5, 0.5)), ("C05", CM, CS, (0.9, 0.1))]:
        for mode in ["original", "positive", "negative", "permuted"]:
            out.append(_cond(f"E07_{b}_{mode}", "E07", S1, S2, props=props, control=f"E07_{b}_original",
                             dependence={"col": 1, "ref": 0, "mode": mode},
                             intervention=f"identical marginals, {mode} within-group dependence"))
    return out


def e09():
    """E09 (exploratory, added 2026-12-11 at the user's request, before running it): regimes
    of advantage around the mechanism of the previous S1/S2 scenarios -- rare group, raw
    scale, large within-group variance ratio, separation carried mainly by the
    low-variance variable, opposite order of the Y variances between groups, small n.
    One factor varies at a time around the S1 anchor. Separate seed block ('explore');
    not part of the confirmatory inference."""
    out = []
    S1 = dict(v1=(20.0, 0.05), v2=(7.0, 0.2), mu2=(8.5, 1.2), pm=18 / 200, n=200)

    def mk(cid, v1, v2, mu2, pm, n, inter, **kw):
        return _cond(cid, "E09_explore", np.diag(v1), np.diag(v2), props=(1 - pm, pm), n=n, mu2=np.asarray(mu2, float),
                     control="E09_S1", intervention=inter, reservoir=max(n, 500), **kw)
    out.append(mk("E09_S1", S1["v1"], S1["v2"], S1["mu2"], S1["pm"], 200, "S1 reproduced (previous study)"))
    out.append(mk("E09_S2", (40.0, 0.1), (8.0, 0.4), (10.0, 2.0), 0.10, 200, "S2 reproduced (previous study)"))
    for n in [500, 1000]:
        out.append(mk(f"E09_n{n}", S1["v1"], S1["v2"], S1["mu2"], S1["pm"], n, f"S1 with n={n}"))
    for pm in [0.05, 0.15, 0.25, 0.5]:
        out.append(mk(f"E09_pm{pm:g}", S1["v1"], S1["v2"], S1["mu2"], pm, 200, f"S1 with minority {pm}"))
    for a1 in [35.0, 100.0, 1600.0]:       # S1: a1 = 400 (var1_y = 20/a1), mu2_y kept at 5.37 sd of group 1 in Y
        vy = 20.0 / a1
        out.append(mk(f"E09_a{a1:g}", (20.0, vy), S1["v2"], (8.5, 1.2 * np.sqrt(vy / 0.05)), S1["pm"], 200,
                      f"S1 with group-1 variance ratio {a1:g} (Y separation fixed in sd units)"))
    for k in [0.25, 1.0, 16.0]:            # S1: var2_y / var1_y = 4
        out.append(mk(f"E09_v2y{k:g}", S1["v1"], (7.0, 0.05 * k), S1["mu2"], S1["pm"], 200,
                      f"S1 with var2_y = {k:g} x var1_y (order of Y variances)"))
    for sy in [2.0, 3.5, 8.0]:             # S1: 1.2 / sqrt(.05) = 5.37 sd
        out.append(mk(f"E09_sy{sy:g}", S1["v1"], S1["v2"], (8.5, sy * np.sqrt(0.05)), S1["pm"], 200,
                      f"S1 with Y separation {sy:g} sd of group 1"))
    for sx in [0.0, 4.0]:                  # S1: 8.5 / sqrt(20) = 1.9 sd
        out.append(mk(f"E09_sx{sx:g}", S1["v1"], S1["v2"], (sx * np.sqrt(20.0), 1.2), S1["pm"], 200,
                      f"S1 with X separation {sx:g} sd of group 1"))
    out.append(mk("E09_S1_standard", S1["v1"], S1["v2"], S1["mu2"], S1["pm"], 200, "S1 z-scored (control)",
                  transforms=[{"kind": "preprocess", "name": "standard"}], lam_from_base=True))
    out.append(mk("E09_S1_extra_irr", S1["v1"], S1["v2"], S1["mu2"], S1["pm"], 200, "S1 + 2 irrelevant N(0,1) columns",
                  extras=[{"kind": "irrelevant", "sd": 1.0, "tag": "a"}, {"kind": "irrelevant", "sd": 1.0, "tag": "b"}]))
    # 2^5 factorial of the candidate causes (registered before any E09 result was seen):
    # rarity pm {0.09, 0.5}; sample size n {200, 1000}; Y separation sy {2, 5.37} sd of group 1;
    # Y-variance order v2y/v1y {1, 4}; X separation sx {0, 1.9} sd of group 1. Other parameters as S1.
    import itertools
    for pm, n, sy, k, sx in itertools.product([0.09, 0.5], [200, 1000], [2.0, 5.37], [1.0, 4.0], [0.0, 1.9]):
        out.append(mk(f"E09F_pm{pm:g}_n{n}_sy{sy:g}_k{k:g}_sx{sx:g}", (20.0, 0.05), (7.0, 0.05 * k),
                      (sx * np.sqrt(20.0), sy * np.sqrt(0.05)), pm, n, "E09 cause factorial cell",
                      e9={"pm": pm, "n": n, "sy": sy, "k": k, "sx": sx}))
    return out


def _key(c):
    keys = ["n", "props", "mus", "Sigmas", "extras", "transforms", "contamination", "dependence", "shape", "shape_par", "c"]
    blob = json.dumps({k: c.get(k) for k in keys}, sort_keys=True, default=float)
    return hashlib.md5(blob.encode()).hexdigest()


def build_manifest():
    allc = motivating() + factorial() + e08() + e01() + e02() + e03() + e04() + e05() + e06() + e07() + e09()
    seen, out = {}, []
    for c in allc:
        k = _key(c)
        c["param_hash"] = k
        if k in seen:
            c["duplicate_of"] = seen[k]   # kept in the manifest, run once (results reused)
        else:
            seen[k] = c["id"]
            c["duplicate_of"] = ""
        out.append(c)
    return out


if __name__ == "__main__":
    man = build_manifest()
    (HERE / "config").mkdir(exist_ok=True)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "config" / "design.json").write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    with (HERE / "data" / "scenario_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", "priority", "control", "intervention", "n", "p", "c", "props", "mu2", "Sigma1",
                    "Sigma2", "D_target", "direction", "mean_rule", "duplicate_of", "param_hash"])
        for c in man:
            w.writerow([c["id"], c["family"], c["priority"], c["control"], c["intervention"], c["n"], c["p"], c["c"],
                        c["props"], c["mus"][1] if c["c"] == 2 else "polygon", c["Sigmas"][0] if c["p"] <= 2 else f"p={c['p']}",
                        c["Sigmas"][1] if c["p"] <= 2 else "", c["D_target"], c["direction"], c["mean_rule"],
                        c["duplicate_of"], c["param_hash"]])
    from collections import Counter
    print(len(man), "conditions;", sum(1 for c in man if not c["duplicate_of"]), "unique")
    print(Counter(c["family"] for c in man))
