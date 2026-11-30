"""Step 1: rule for m and admissibility for k = 2..5. Usage: python run_selection.py"""
import pickle
import time

import core as C
import selection as S

CACHE = C.RESULTS_DIR / "cache"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    C.download()
    df, _ = C.load()
    X = C.standardize(df)
    for k in (2, 3, 4, 5):
        p = CACHE / f"selection_k{k}.pkl"
        if p.exists():
            continue
        t0 = time.time()
        sel = S.select_m(X, k)
        adm = S.admissibility(X, k)
        p.write_bytes(pickle.dumps({"sel": sel, "adm": adm}))
        ok = adm.loc[adm["Admissible"], "m"].tolist()
        print(f"k={k}: d1={sel['m1']} d2={sel['m2']} d3={sel['m3']} admissible={ok} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
