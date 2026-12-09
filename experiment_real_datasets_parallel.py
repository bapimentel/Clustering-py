import os

# Parallelism by run: each process uses a single BLAS thread, so that the cores
# are taken by the processes (set before importing numpy).
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import contextlib
import json
import pickle
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import datasets_real
import experiment_real


# ---------------------------------------------------------------------------
# Runs the methods on the real datasets, with one process per run
# (method, dataset, condition).
#
# Each dataset runs the same 9 conditions as experiment_real_parallel.py
# (standard/yeojohnson x PCA 2/5 x whitening, plus z-score without PCA;
# experiment_real.study_conditions),
# with run_once of experiment_real.py, mc=1 and nRep=200. run_once sets seed 42
# at the start of each run, so the result depends neither on the order of the
# runs nor on the process, and it is the same as in experiment_real_parallel.py.
#
# The data of each dataset are read only once, in the main process (local file
# in datasets/ or UCI), and sent to the processes.
#
# Output in results_real/<METHOD>/, in the format of experiment_real_parallel.py:
#   idXXX.txt          one per dataset, tab-separated, one row per condition
#                      (experiment_real.save_results; read by analysis_real.py)
#   execution.json     progress of the method
#
# --conditions runs only some conditions (numbered from 1); the rows of the
# other conditions already in idXXX.txt are kept, so a condition can be added to
# results that already exist.
#
# Example:
#   python experiment_real_datasets_parallel.py --methods IMFCM4 FCM GK
#   python experiment_real_datasets_parallel.py --methods FCM --conditions 9
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results_real"

# Every method of methods/registry.py
METHODS = experiment_real.AVAILABLE_METHODS


def conditions():
    # Same conditions as experiment_real_parallel.py.
    return experiment_real.study_conditions()


def _read_pickle(path):
    with open(path, 'rb') as f:
        try:
            return pickle.load(f)
        except TypeError:
            f.seek(0)
            return datasets_real._load_legacy_pickle(f)


def local_cache_paths():
    # Maps the id of the current registry -> datasets/dataset_XX.pkl through the UCI
    # key. The local files were written with an earlier numbering of the registry,
    # so the number in the file name does not always match the current id.
    keys = {key: id for id, (_, key, _, _) in datasets_real._REGISTRY.items()}
    paths = {}
    for path in sorted(datasets_real.DATASETS_DIR.glob('dataset_*.pkl')):
        try:
            payload = _read_pickle(path)
        except Exception:
            continue
        id = keys.get(payload.get('key'))
        if id is not None:
            paths[id] = (str(path), len(payload['ref']))
    return paths


def load_raw(id, path):
    # Raw data in the format of the in-memory cache of datasets_real. Uses the local
    # file (read-only) when it exists; otherwise fetches it from UCI over the
    # internet, like selectDataset.
    if path is None:
        return datasets_real._load(id)
    payload = _read_pickle(path)
    _, key, nClusters, display = datasets_real._REGISTRY[id]
    if payload.get('key') != key:
        raise ValueError(f'{path} does not match dataset {id} ({key})')
    return [np.asarray(payload['cont'], dtype=float), payload['cat_df'].astype(object),
            list(payload['ref']), nClusters, display]


def run_condition(task):
    method, id, k, mc, nRep, out_dir, raw = task
    out_dir = Path(out_dir)
    cond_name, prep = conditions()[k]
    start = time.time()
    try:
        # The printed output of the run is discarded (no log files).
        with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
            datasets_real._RAW_CACHE[id] = raw
            summary = experiment_real.run_once(id, mc, nRep, method, prep, verbose=True)
        summary['condition'] = cond_name
        return {'method': method, 'id': id, 'k': k, 'summary': summary, 'status': 'ok',
                'time_s': round(time.time() - start, 1)}
    except Exception as error:
        traceback.print_exc()
        return {'method': method, 'id': id, 'k': k, 'summary': None,
                'status': f'error: {type(error).__name__}: {error}',
                'time_s': round(time.time() - start, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Run the methods on the real datasets, with one process per run '
                    '(method, dataset, condition).')
    parser.add_argument('--methods', nargs='+', default=['IMFCM4'], choices=METHODS)
    parser.add_argument('--datasets', type=int, nargs='*', default=None,
                        help='Ids of the datasets_real registry (default: all).')
    parser.add_argument('--mc', type=int, default=1)
    parser.add_argument('--nrep', type=int, default=200)
    parser.add_argument('--processes', type=int, default=os.cpu_count())
    parser.add_argument('--out-dir', default=str(RESULTS_DIR),
                        help='Output folder; each method writes to <folder>/<METHOD> (default: results_real).')
    parser.add_argument('--conditions', type=int, nargs='*', default=None,
                        help='Conditions to run, numbered from 1 (default: all). The rows of the other '
                             'conditions already in idXXX.txt are kept.')
    args = parser.parse_args()

    ids = args.datasets or sorted(datasets_real._REGISTRY)
    paths = local_cache_paths()
    raw = {i: load_raw(i, paths.get(i, (None, 0))[0]) for i in ids}

    out_dirs = {m: Path(args.out_dir) / m for m in args.methods}
    for out_dir in out_dirs.values():
        out_dir.mkdir(parents=True, exist_ok=True)

    # Largest datasets first, and IMFCM4 before the others: the long runs start
    # early and the short ones fill the cores as they are released.
    names = [name for name, _ in conditions()]
    nConditions = len(names)
    ks = range(nConditions) if args.conditions is None else sorted({c - 1 for c in args.conditions})
    if any(k < 0 or k >= nConditions for k in ks):
        parser.error(f'--conditions must be between 1 and {nConditions}')
    tasks = [(m, i, k, args.mc, args.nrep, str(out_dirs[m]), raw[i])
             for m in args.methods for i in ids for k in ks]
    tasks.sort(key=lambda t: -len(raw[t[1]][2]) * (1000 if t[0] == 'IMFCM4' else 1))
    print(f'Methods {args.methods}: {len(ids)} datasets x {len(ks)} conditions, '
          f'{len(tasks)} runs, {args.processes} processes, mc={args.mc}, nRep={args.nrep}. '
          f'Output: {args.out_dir}', flush=True)

    start = time.time()
    rows = {(m, i): {} for m in args.methods for i in ids}
    if args.conditions is not None:
        # Keeps the rows of the conditions that are not run again.
        for (m, i) in rows:
            path = experiment_real.results_path(out_dirs[m], i)
            if path.exists():
                for row in experiment_real.load_results(path).to_dict('records'):
                    k = names.index(row['condition']) if row['condition'] in names else None
                    if k is not None and k not in ks:
                        rows[(m, i)][k] = row
    status = {m: {} for m in args.methods}
    with Pool(args.processes, maxtasksperchild=1) as pool:
        for n, res in enumerate(pool.imap_unordered(run_condition, tasks), start=1):
            m, i, k = res['method'], res['id'], res['k']
            if res['summary'] is not None:
                rows[(m, i)][k] = res['summary']
                # Written after every condition, so that what has finished is never lost.
                df = pd.DataFrame([rows[(m, i)][c] for c in sorted(rows[(m, i)])])
                experiment_real.save_results(df, out_dirs[m], i)

            entry = status[m].setdefault(i, {'id': i, 'dataset': raw[i][4], 'status': 'ok', 'time_s': 0})
            entry['time_s'] = round(entry['time_s'] + res['time_s'], 1)
            if res['status'] != 'ok':
                entry['status'] = res['status']
            print(f"[{n}/{len(tasks)}] {m} id {i} {raw[i][4]} condition {k + 1}: "
                  f"{res['status']} ({res['time_s']} s)", flush=True)
            with open(out_dirs[m] / 'execution.json', 'w', encoding='utf-8') as f:
                json.dump({'method': m, 'mc': args.mc, 'nrep': args.nrep,
                           'total_time_s': round(time.time() - start, 1),
                           'datasets': sorted(status[m].values(), key=lambda r: r['id'])},
                          f, indent=2, ensure_ascii=False)

    print(f'Finished in {time.time() - start:.1f} s', flush=True)
