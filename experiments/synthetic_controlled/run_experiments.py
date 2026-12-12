"""Run the controlled synthetic study: one task = (condition, seed block, replica).

Every task draws the sample, removes constant columns, calibrates Auto-RMFCM once,
draws the R initial-prototype index sets (seed separate from the data and never
label-informed), runs every method from the same index sets, keeps for each method the
run with the lowest objective of that method, and evaluates it. One CSV row per
(task, method) is appended to results/raw/<stage>_<block>.csv; a rerun skips the tasks
already written (resume without duplication).

Usage
    python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 20 \
        --families motivating,factorial --workers 15
Stages
    main   competitors + structural/automatic ablation (MFCM0, RMFCM-Fixed, RMFCM-Upper, Auto-RMFCM)
    grid   RMFCM on the normalized grid beta in {0} U {10^t, t=-4..2 step .5} (+ lambda=1e-3, beta=1),
           alpha-sweep around lambda_Auto, internal criteria for RMFCM-Grid
    msens  m in {1.2,1.5,2,2.5,3,4} with lambda fixed, beta fixed and lambda = H p^-m recomputed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import core  # noqa: E402
import evaluate as ev  # noqa: E402
import generators as gen  # noqa: E402
from methods.registry import run_method  # noqa: E402

BASELINES = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD"]    # repository implementations
GRID_BETA = [0.0] + [10.0 ** t for t in np.arange(-4.0, 2.01, 0.5)]
ALPHAS = [0.0, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0]
M_LIST = [1.2, 1.5, 2.0, 2.5, 3.0, 4.0]
SHAPES_WITH_DENSITY = {"normal"}


def proposal_lambdas(stage, cal, p, m, cal_base=None):
    """List of (method name, lambda, m) for the RMFCM family in a stage."""
    if stage == "main":
        L = [("MFCM0", 0.0, m), ("RMFCM", 1e-3, m), ("RMFCM_Upper", p ** (-m), m), ("Auto_RMFCM", cal["lam"], m)]
        if cal_base is not None:
            L.append(("Auto_RMFCM_baselam", cal_base["lam"], m))   # lambda kept from the untransformed data
        return L
    if stage == "grid":
        betas = sorted(set([round(b, 12) for b in GRID_BETA] + [1.0, round(1e-3 * p ** m, 12)]))
        L = [(f"GRID_b{b:.6g}", b * p ** (-m), m) for b in betas]
        if cal["lam"] > 0:
            L += [(f"ALPHA_{a:g}", a * cal["lam"], m) for a in ALPHAS if a not in (0.0, 1.0)]
        return L
    if stage == "msens":
        L = []
        for mm in M_LIST:
            L += [(f"M{mm:g}_MFCM0", 0.0, mm), (f"M{mm:g}_lamfix", 1e-3, mm), (f"M{mm:g}_betafix", cal["beta"] * p ** (-mm), mm)]
            cm = core.calibrate_cache(cal, mm)
            L.append((f"M{mm:g}_auto", cm, mm))
        return L
    raise ValueError(stage)


def xie_beni(X, Z, m):
    """Xie-Beni index with Euclidean distance on the aggregated partition (lower is better).
    NaN when two induced prototypes coincide (zero denominator)."""
    V = ev.induced_prototypes(X, Z, m)
    d2 = ((X[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
    num = float(np.sum(Z ** m * d2))
    sep = min(float(np.sum((V[i] - V[h]) ** 2)) for i in range(len(V)) for h in range(len(V)) if i != h)
    return num / (len(X) * sep) if sep > 0 else np.nan


def population_scale(mus, Sigmas, props):
    props = np.asarray(props, float) / np.sum(props)
    mus = np.asarray(mus, float)
    within = sum(props[i] * np.diag(np.asarray(Sigmas[i], float)) for i in range(len(mus)))
    mbar = props @ mus
    between = sum(props[i] * (mus[i] - mbar) ** 2 for i in range(len(mus)))
    return np.sqrt(within + between)


def transformed_means(cond, mus):
    """Population means in the representation given to the algorithm (rotation, scaling,
    translation, permutation). None when the transformation is data-dependent."""
    M = np.asarray(mus, float)
    for tr in cond.get("transforms", []):
        k = tr["kind"]
        if k == "rotate":
            M = M @ gen.rotation(tr["theta"]).T
        elif k == "scale_global":
            M = M * tr["s"]
        elif k == "scale_one":
            M = M.copy(); M[:, tr.get("col", 0)] *= tr["s"]
        elif k == "translate":
            M = M + np.asarray(tr["shift"], float)
        elif k == "permute_cols":
            M = M[:, list(tr["order"])]
        else:
            return None
    return M


def init_sets(block, rep, n, c, R):
    rng = gen.rng_of("init", block, rep, n, c)
    return [rng.choice(n, size=c, replace=False).tolist() for _ in range(R)]


def run_task(args):
    cond, block, rep, R, stage = args
    rows = []
    t0 = time.process_time()
    try:
        s = gen.sample(cond, block, rep)
        Xraw, y = s["X"], s["y"]
        try:
            X, keep = core.drop_constant(Xraw)
        except ValueError:
            return [{"cond": cond["id"], "block": block, "rep": rep, "method": "ALL", "status": "degenerate_all_constant"}]
        m = float(cond["m"])
        t_cal = time.process_time()
        cal = core.calibrate(X, m)
        t_cal = time.process_time() - t_cal
        cal_base = None
        if cond.get("lam_from_base") and cond.get("transforms"):
            base = dict(cond, transforms=[])
            Xb, _ = core.drop_constant(gen.sample(base, block, rep)["X"])
            cal_base = core.calibrate(Xb, m)
        p, c, n = X.shape[1], int(cond["c"]), X.shape[0]
        inits = init_sets(block, rep, n, c, R)
        mus = transformed_means(cond, s["mus"])
        Sig = s["Sigmas"]
        has_density = (cond.get("shape", "normal") in SHAPES_WITH_DENSITY and not cond.get("contamination")
                       and not cond.get("dependence") and not cond.get("transforms") and not cond.get("extras"))
        q = gen.posterior(Xraw[:, : len(s["mus"][0])], s["mus"], Sig, s["props"]) if has_density else None
        scale = population_scale(mus, Sig, s["props"]) if (mus is not None and not cond.get("transforms")) else (
            Xraw[:, : len(s["mus"][0])].std(axis=0) if mus is not None else None)
        common = {"cond": cond["id"], "family": cond["family"], "block": block, "rep": rep, "stage": stage, "n": n,
                  "p": p, "p_raw": Xraw.shape[1], "R": R, "H": cal["H"], "lam_auto": cal["lam"], "nJplus": cal["nJplus"],
                  "cal_status": cal["status"], "cal_argmin": cal["argmin"], "cal_argmax": cal["argmax"],
                  "t_calib": t_cal, "sizes": "/".join(map(str, s["sizes"]))}
        # ---- RMFCM family
        for name, lam, mm in proposal_lambdas(stage, cal, p, m, cal_base):
            tm = time.process_time()
            best, Js, its = None, [], []
            for ctr in inits:
                r = core.run_rmfcm(X, ctr, mm, lam)
                Js.append(r["J"]); its.append(r["n_iter"])
                if best is None or r["J"] < best["J"]:
                    best = r
            tm = time.process_time() - tm + (t_cal if name == "Auto_RMFCM" else 0.0)
            row = dict(common, method=name, lam=lam, m=mm, beta=lam * p ** mm, J=best["J"], n_iter=best["n_iter"],
                       converged=best["converged"], time_cpu=tm, mean_iter=float(np.mean(its)),
                       frac_best=float(np.mean(np.abs(np.asarray(Js) - best["J"]) <= 1e-6 * max(1e-12, abs(best["J"])))),
                       J_local=best["J_local"], J_global=best["J_global"], status="ok")
            sh = core.share_of_regularization(best["D"], mm, lam, best["J_local"], best["J_global"])
            G, gm = sh["G"], sh["gamma"]
            row.update(gamma_J=sh["gamma_J"], G_q10=np.nanquantile(G, .1) if np.isfinite(G).any() else np.nan,
                       G_q50=np.nanmedian(G) if np.isfinite(G).any() else np.nan,
                       gamma_q50=np.nanmedian(gm) if np.isfinite(gm).any() else np.nan,
                       n_undef_G=sh["n_undef_G"], n_undef_gamma=sh["n_undef_gamma"])
            if stage != "main":
                row["XB"] = xie_beni(X, best["Z"], mm)
            row.update(ev.evaluate(X, y, best["Z"], best["labels"], mm, mus, q=q,
                                   V_native=best["V"] if mus is not None else None, scale=scale, clean=s["clean"],
                                   with_silhouette=(stage != "main")))
            rows.append(row)
        # ---- competitors (main stage only)
        if stage == "main":
            meths = BASELINES + (["FCM_MFCM"] if p > 2 else [])
            for name in meths:
                tm = time.process_time()
                best, Js, status = None, [], "ok"
                for k, ctr in enumerate(inits):
                    np.random.seed(gen.seed_of("nprand", block, rep, k) % (2 ** 32))
                    try:
                        with np.errstate(all="ignore"):
                            res = run_method(name, X, ctr, m)
                    except Exception as e:  # noqa: BLE001 - recorded, not hidden
                        status = f"error:{type(e).__name__}"
                        continue
                    J = float(res[0])
                    Z = np.asarray(res[2], float)
                    if not np.isfinite(J) or not np.all(np.isfinite(Z)):
                        status = "nonfinite_some_inits"
                        continue
                    Js.append(J)
                    if best is None or J < best[0]:
                        best = (J, Z, res[3])
                tm = time.process_time() - tm
                if best is None:
                    rows.append(dict(common, method=name, status=status or "failed", time_cpu=tm))
                    continue
                Z = best[1]
                Z = Z / Z.sum(axis=1, keepdims=True)
                row = dict(common, method=name, lam=np.nan, m=m, J=best[0], n_iter=best[2], time_cpu=tm,
                           frac_best=float(np.mean(np.abs(np.asarray(Js) - best[0]) <= 1e-6 * max(1e-12, abs(best[0])))),
                           n_valid_inits=len(Js), status=status)
                row.update(ev.evaluate(X, y, Z, None, m, mus, q=q, scale=scale,
                                       clean=s["clean"]))
                rows.append(row)
    except Exception as e:  # noqa: BLE001
        rows.append({"cond": cond["id"], "block": block, "rep": rep, "method": "ALL", "status": f"task_error:{e!r}"[:300],
                     "trace": traceback.format_exc()[-500:]})
    for r in rows:
        r["task_cpu"] = time.process_time() - t0
    return rows


def calibrate_cache(cal, m):
    """lambda = H p^-m for another m (H does not depend on m)."""
    return 0.0 if cal["status"] != "ok" else cal["H"] * cal["p"] ** (-m)


core.calibrate_cache = calibrate_cache


def parse_reps(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--block", default="pilot")
    ap.add_argument("--reps", default="0-29")
    ap.add_argument("--inits", type=int, default=20)
    ap.add_argument("--families", default="motivating")
    ap.add_argument("--ids", default="")
    ap.add_argument("--max_priority", type=int, default=3)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    man = json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8"))
    fams = set(a.families.split(",")) if a.families else None
    ids = set(a.ids.split(",")) if a.ids else None
    conds = [c for c in man if not c["duplicate_of"] and c["priority"] <= a.max_priority
             and (ids is None or c["id"] in ids) and (ids is not None or fams is None or c["family"] in fams)]
    reps = parse_reps(a.reps)
    out = Path(a.out) if a.out else HERE / "results" / "raw" / f"{a.stage}_{a.block}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    fields = None
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            fields = rd.fieldnames
            for r in rd:
                done.add((r["cond"], int(r["rep"])))
    tasks = [(c, a.block, r, a.inits, a.stage) for c in conds for r in reps if (c["id"], r) not in done]
    print(f"{len(conds)} conditions x {len(reps)} reps -> {len(tasks)} tasks to run ({len(done)} already done)", flush=True)
    if not tasks:
        return
    from multiprocessing import Pool
    t0 = time.time()
    pending_rows = []
    with Pool(a.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), 1):
            pending_rows.extend(rows)
            if fields is None:
                fields = sorted({k for r in pending_rows for k in r})
                fields = ["cond", "family", "block", "rep", "stage", "method", "status"] + [k for k in fields if k not in
                         ("cond", "family", "block", "rep", "stage", "method", "status")]
            if i % 10 == 0 or i == len(tasks):
                newf = sorted({k for r in pending_rows for k in r} - set(fields))
                if newf:  # rewrite header with new columns (rare)
                    old = []
                    if out.exists():
                        with out.open(newline="", encoding="utf-8") as f:
                            old = list(csv.DictReader(f))
                    fields = fields + newf
                    with out.open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        w.writeheader()
                        w.writerows(old)
                write_header = not out.exists()
                with out.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    if write_header:
                        w.writeheader()
                    w.writerows(pending_rows)
                pending_rows = []
                el = time.time() - t0
                print(f"{i}/{len(tasks)} tasks, {el / 60:.1f} min, ETA {el / i * (len(tasks) - i) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
