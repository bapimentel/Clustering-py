"""Population difficulty of every Gaussian condition: Bayes error (Monte Carlo, with SE),
MAP-assignment ARI on an independent sample, realized Mahalanobis separation and the
variance decomposition Var(X_j) = within + between. Written to
data/population_parameters/population.csv. Conditions without a known density
(contamination, dependence permutation, non-normal shapes, extra columns) are skipped.
"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generators as gen  # noqa: E402


def one(c):
    if c.get("contamination") or c.get("dependence") or c.get("shape", "normal") != "normal":
        return None
    mus = [np.asarray(m, float) for m in c["mus"]]
    S = [np.asarray(s, float) for s in c["Sigmas"]]
    props = np.asarray(c["props"], float)
    b = gen.bayes_error(mus, S, props, n_mc=400_000, seed=gen.seed_of("bayes", c["id"]) % 2 ** 32)
    out = {"id": c["id"], "family": c["family"], **b}
    if c["c"] == 2:
        out["D_realized"] = gen.mahalanobis_sep(mus[0], mus[1], S[0], S[1])
    pr = props / props.sum()
    mbar = sum(pr[i] * mus[i] for i in range(len(mus)))
    within = sum(pr[i] * np.diag(S[i]) for i in range(len(mus)))
    between = sum(pr[i] * (mus[i] - mbar) ** 2 for i in range(len(mus)))
    for j in range(min(2, len(within))):
        out[f"var_within_{j}"] = float(within[j])
        out[f"var_between_{j}"] = float(between[j])
    return out


if __name__ == "__main__":
    man = [c for c in json.loads((HERE / "config" / "design.json").read_text(encoding="utf-8")) if not c["duplicate_of"]]
    with Pool(15) as pool:
        rows = [r for r in pool.map(one, man) if r]
    out = HERE / "data" / "population_parameters" / "population.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "family"), k))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "conditions written to", out)
