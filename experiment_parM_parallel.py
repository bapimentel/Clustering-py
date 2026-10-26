import os

# Paralelismo por dataset: cada processo usa uma unica thread de BLAS, para que
# os nucleos sejam ocupados pelos processos (definido antes de importar numpy).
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

import experiment


# ---------------------------------------------------------------------------
# Varia o parametro de fuzzificacao m de um metodo nos datasets sinteticos,
# com um processo por dataset.
#
# Cada dataset roda experiment.experiment_parM, como no IMFCM2: um arquivo por
# valor de m, results/<id>_m/<METODO>_<m*10>.txt (ex.: m=1.1 -> IMFCM4_11.txt),
# com as mc replicas de Monte Carlo em cada um. Cada dataset comeca com a
# semente 42, como se fosse um processo novo de experiment.py. O log de cada
# dataset fica em --log-dir.
#
# Exemplo:
#   python experiment_parM_parallel.py --method IMFCM4 --mc 100 --nrep 100
# ---------------------------------------------------------------------------

SEED = 42
PASTA_SCRIPT = Path(__file__).resolve().parent

# Datasets sinteticos em que o IMFCM2 foi rodado em results/<id>_m/IMFCM2_<m*10>.txt
DATASETS = [27, 29, 30, 31, 32, 34, 35, 36, 37, 38]
M_VALUES = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]


def run_dataset(task):
    method, id, mc, nRep, m_values, log_dir = task
    inicio = time.time()
    np.random.seed(SEED)
    random.seed(SEED)
    try:
        with open(Path(log_dir) / f'{method}_id{id}.log', 'w', encoding='utf-8') as log, \
                contextlib.redirect_stdout(log):
            experiment.experiment_parM(id, mc, nRep, method, m_values)
        return {'id': id, 'status': 'ok', 'tempo_s': round(time.time() - inicio, 1)}
    except Exception as error:
        (Path(log_dir) / f'{method}_id{id}_erro.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return {'id': id, 'status': f'erro: {type(error).__name__}: {error}',
                'tempo_s': round(time.time() - inicio, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Varia m de um metodo nos datasets sinteticos, com um processo por dataset.')
    parser.add_argument('--method', default='IMFCM4')
    parser.add_argument('--datasets', type=int, nargs='*', default=DATASETS)
    parser.add_argument('--m-values', type=float, nargs='*', default=M_VALUES)
    parser.add_argument('--mc', type=int, default=100)
    parser.add_argument('--nrep', type=int, default=100)
    parser.add_argument('--processes', type=int, default=None,
                        help='Padrao: um processo por dataset (limitado ao numero de nucleos).')
    parser.add_argument('--log-dir', default=str(PASTA_SCRIPT / 'results' / 'logs_parM'))
    args = parser.parse_args()

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    processes = args.processes or min(len(args.datasets), os.cpu_count())
    tasks = [(args.method, i, args.mc, args.nrep, args.m_values, args.log_dir) for i in args.datasets]
    print(f'Metodo {args.method}: {len(tasks)} datasets, {processes} processos, '
          f'{len(args.m_values)} valores de m, mc={args.mc}, nRep={args.nrep}. '
          f'Logs: {args.log_dir}', flush=True)

    inicio = time.time()
    status = []
    with Pool(processes, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(run_dataset, tasks):
            status.append(res)
            print(f"[{len(status)}/{len(tasks)}] id {res['id']}: {res['status']} ({res['tempo_s']} s)",
                  flush=True)
            with open(Path(args.log_dir) / f'{args.method}_execucao.json', 'w', encoding='utf-8') as f:
                json.dump({'metodo': args.method, 'mc': args.mc, 'nrep': args.nrep,
                           'm_values': args.m_values,
                           'tempo_total_s': round(time.time() - inicio, 1),
                           'datasets': sorted(status, key=lambda r: r['id'])},
                          f, indent=2, ensure_ascii=False)

    print(f'Concluido em {time.time() - inicio:.1f} s', flush=True)
