"""Partition and cluster interpretation indices of the RMFCM and the Auto-RMFCM on the real datasets.

    python interpretation_real.py [--methods RMFCM Auto_RMFCM] [--condition 9] [--datasets 8 10 ...]
                                  [--nrep 200] [--processes N]

The indices are those of Section 4 of Pimentel & de Souza (Neurocomputing 174, 2016), adapted to
the RMFCM in methods/RMFCM.interpretation_indices (R, COR(j), CTR(j), T(i), J(i), B(i), COR(i,j),
CTR(i,j), CE(i,j), and the sums of squares T, J, B). They are computed for the partition kept by
the real-data experiment: the run of lowest J among the nRep initializations, with the same
initial prototypes as experiment_real.run_once (seed 42), in one preprocessing condition of
experiment_real.study_conditions (default: 9, z-score without PCA). The datasets are read from the
local files of datasets/ when they exist (experiment_real_datasets_parallel.load_raw).

Writes results_real/interpretation/<METHOD>_P<k>.json, one entry per dataset id with lambda, J,
ARI, the hard partition, its contingency table with the classes, and every index (arrays as
lists). The files are not named idXXX.txt, so analysis_real.py does not take the folder for a
method. Datasets already in the file are kept unless they are run again.
"""
import argparse
import contextlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import datasets_real
import experiment_real_datasets_parallel as edp
from experiment_real import RESULTS_DIR, SEED, study_conditions
from methods.registry import execute

OUT_DIR = RESULTS_DIR / 'interpretation'


def out_path(method, k):
    return OUT_DIR / f'{method}_P{k}.json'


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def run_one(task):
    method, id, k, nRep, raw = task
    _, prep = study_conditions()[k - 1]
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
        datasets_real._RAW_CACHE[id] = raw
        X, ref, nClusters, name = datasets_real.selectDataset(id, prep)
        X = np.asarray(X, dtype=float)
        # Same initial prototypes as experiment_real.run_once (mc = 1).
        np.random.seed(SEED)
        random.seed(SEED)
        centersMC = np.zeros((nRep, nClusters))
        for r in range(nRep):
            centersMC[r] = random.sample(range(1, len(X)), nClusters)
        result = execute(nRep, X, centersMC, 0, method)
    labels = np.asarray(result['bestL'], dtype=int)
    ref = np.asarray(ref).astype(str)
    table = pd.crosstab(pd.Series(labels, name='cluster'), pd.Series(ref, name='class'))
    table = table.reindex(index=range(nClusters), fill_value=0)
    entry = {'id': id, 'dataset': name, 'method': method, 'condition': study_conditions()[k - 1][0],
             'n': int(X.shape[0]), 'p': int(X.shape[1]), 'c': int(nClusters), 'nRep': nRep,
             'Jmin': float(result['Jmin']), 'ARI': float(adjusted_rand_score(ref, labels)),
             'labels': labels.tolist(), 'classes': [str(c) for c in table.columns],
             'contingency': table.to_numpy().tolist()}
    entry.update({key: _jsonable(v) for key, v in result['indices'].items()})
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=['RMFCM', 'Auto_RMFCM'])
    parser.add_argument('--condition', type=int, default=9, help='Condition of study_conditions, from 1.')
    parser.add_argument('--datasets', type=int, nargs='*', default=None,
                        help='Ids of datasets_real (default: the datasets without categorical variables '
                             'that have results in results_real/<first method>/).')
    parser.add_argument('--nrep', type=int, default=200)
    parser.add_argument('--processes', type=int, default=os.cpu_count())
    args = parser.parse_args()

    paths = edp.local_cache_paths()
    ids = args.datasets or sorted(int(f.stem[2:]) for f in (RESULTS_DIR / args.methods[0]).glob('id[0-9][0-9][0-9].txt'))
    raw = {i: edp.load_raw(i, paths.get(i, (None, 0))[0]) for i in ids}
    if args.datasets is None:
        ids = [i for i in ids if raw[i][1] is None or raw[i][1].shape[1] == 0]
    tasks = [(m, i, args.condition, args.nrep, raw[i]) for m in args.methods for i in ids]
    tasks.sort(key=lambda t: -len(raw[t[1]][2]) * np.asarray(raw[t[1]][0]).shape[1])
    print(f'{len(tasks)} runs ({args.methods} x {len(ids)} datasets), condition P{args.condition}, '
          f'nRep={args.nrep}, {args.processes} processes.', flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = {}
    for m in args.methods:
        path = out_path(m, args.condition)
        store[m] = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {pool.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            m, i = futures[fut][:2]
            try:
                e = fut.result()
            except Exception as error:  # a failed dataset does not stop the others
                print(f'{m} id {i}: {type(error).__name__}: {error}', flush=True)
                continue
            store[m][str(i)] = e
            out_path(m, args.condition).write_text(json.dumps(store[m], sort_keys=True), encoding='utf-8')
            print(f'{m:10s} id {i:3d} {e["dataset"][:28]:28s} R={e["R"]:.4f} ARI={e["ARI"]:.4f} '
                  f'J={e["Jmin"]:.6g} lambda={e["lambda"]:.3g}', flush=True)


if __name__ == '__main__':
    main()
