import os

# Parallelism by dataset: each process uses a single BLAS thread, so that the cores
# are taken by the processes (set before importing numpy).
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import contextlib
import json
import random
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

import experiment_synthetic
from methods.registry import AVAILABLE_METHODS


# ---------------------------------------------------------------------------
# Varies the fuzzifier m of one method on the synthetic datasets, with one
# process per dataset.
#
# Each dataset runs experiment_synthetic.experiment_parM, as was done for IMFCM2:
# one file per value of m, results/<id>_m/<METHOD>_<m*10>.txt (e.g. m=1.1 ->
# IMFCM4_11.txt), with the mc Monte Carlo replications in each. Each dataset
# starts from seed 42, as if it were a new process of experiment_synthetic.py.
# The log of each dataset goes to --log-dir.
#
# Example:
#   python experiment_synthetic_parM_parallel.py --method IMFCM4 --mc 100 --nrep 100
# ---------------------------------------------------------------------------

SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent

# Synthetic datasets on which IMFCM2 was run in results/<id>_m/IMFCM2_<m*10>.txt
DATASETS = [27, 29, 30, 31, 32, 34, 35, 36, 37, 38]
M_VALUES = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]


def run_dataset(task):
    method, id, mc, nRep, m_values, log_dir, results_dir = task
    start = time.time()
    np.random.seed(SEED)
    random.seed(SEED)
    try:
        with open(Path(log_dir) / f'{method}_id{id}.log', 'w', encoding='utf-8') as log, \
                contextlib.redirect_stdout(log):
            experiment_synthetic.experiment_parM(id, mc, nRep, method, m_values, results_dir=results_dir)
        return {'id': id, 'status': 'ok', 'time_s': round(time.time() - start, 1)}
    except Exception as error:
        (Path(log_dir) / f'{method}_id{id}_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return {'id': id, 'status': f'error: {type(error).__name__}: {error}',
                'time_s': round(time.time() - start, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Vary m of one method on the synthetic datasets, with one process per dataset.')
    parser.add_argument('--method', default='IMFCM4', choices=AVAILABLE_METHODS)
    parser.add_argument('--datasets', type=int, nargs='*', default=DATASETS)
    parser.add_argument('--m-values', type=float, nargs='*', default=M_VALUES)
    parser.add_argument('--mc', type=int, default=100)
    parser.add_argument('--nrep', type=int, default=100)
    parser.add_argument('--processes', type=int, default=None,
                        help='Default: one process per dataset (at most the number of cores).')
    parser.add_argument('--log-dir', default=str(SCRIPT_DIR / 'results' / 'logs_parM'))
    parser.add_argument('--results-dir', default=str(experiment_synthetic.RESULTS_DIR),
                        help='output folder. Default: results/ next to this file.')
    args = parser.parse_args()

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    processes = args.processes or min(len(args.datasets), os.cpu_count())
    tasks = [(args.method, i, args.mc, args.nrep, args.m_values, args.log_dir, args.results_dir)
             for i in args.datasets]
    print(f'Method {args.method}: {len(tasks)} datasets, {processes} processes, '
          f'{len(args.m_values)} values of m, mc={args.mc}, nRep={args.nrep}. '
          f'Logs: {args.log_dir}', flush=True)

    start = time.time()
    status = []
    with Pool(processes, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(run_dataset, tasks):
            status.append(res)
            print(f"[{len(status)}/{len(tasks)}] id {res['id']}: {res['status']} ({res['time_s']} s)",
                  flush=True)
            with open(Path(args.log_dir) / f'{args.method}_execution.json', 'w', encoding='utf-8') as f:
                json.dump({'method': args.method, 'mc': args.mc, 'nrep': args.nrep,
                           'm_values': args.m_values,
                           'total_time_s': round(time.time() - start, 1),
                           'datasets': sorted(status, key=lambda r: r['id'])},
                          f, indent=2, ensure_ascii=False)

    print(f'Finished in {time.time() - start:.1f} s', flush=True)
