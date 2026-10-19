import os

# Paralelismo por dataset: cada processo usa uma unica thread de BLAS, para que
# os nucleos sejam ocupados pelos processos (definido antes de importar numpy).
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import contextlib
import json
import pickle
import random
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import datasets2
import experiment2


# ---------------------------------------------------------------------------
# Executa um metodo nos datasets reais com um processo por dataset.
#
# Cada dataset roda as mesmas 8 condicoes de experiment2_parallel.py
# (standard/yeojohnson x PCA 2/5 x branqueamento), com run_once de
# experiment2.py, mc=1 e nRep=200. Cada dataset comeca com a semente 42, como
# se fosse um processo novo de experiment2_parallel.py com
# --first-dataset ID --last-dataset ID.
#
# Saida em results_real/<METODO>/, no formato de experiment2_parallel.py
# (sweep_full_id*.csv, lido por consolidar_result_reais.py). O log de cada
# dataset fica em results_real/<METODO>/logs/.
#
# Exemplo:
#   python experiment2_datasets_parallel.py --method IMFCM4
# ---------------------------------------------------------------------------

SEED = 42
PASTA_SCRIPT = Path(__file__).resolve().parent
RESULTS_DIR = PASTA_SCRIPT / "results_real"

# Metodos reconhecidos por experiment2.execute()
METHODS = sorted(set(experiment2.AVAILABLE_METHODS) | {'IMFCM2', 'IMFCM3'})


def conditions():
    # Mesmas condicoes configuradas em experiment2_parallel.py.
    return experiment2.preprocessing_conditions(
        scalers=('standard', 'yeojohnson'),
        variances=([2, 5]),
        whitens=(False, True),
    )


def _read_pickle(path):
    with open(path, 'rb') as f:
        try:
            return pickle.load(f)
        except TypeError:
            f.seek(0)
            return datasets2._load_legacy_pickle(f)


def local_cache_paths():
    # Mapeia ID do registro atual -> datasets/dataset_XX.pkl pela chave UCI. Os
    # arquivos locais foram gravados com uma numeracao anterior do registro, entao
    # o numero do arquivo nem sempre coincide com o ID atual.
    keys = {key: id for id, (_, key, _, _) in datasets2._REGISTRY.items()}
    paths = {}
    for path in sorted(datasets2.DATASETS_DIR.glob('dataset_*.pkl')):
        try:
            payload = _read_pickle(path)
        except Exception:
            continue
        id = keys.get(payload.get('key'))
        if id is not None:
            paths[id] = (str(path), len(payload['ref']))
    return paths


def load_local(id, path):
    # Preenche o cache em memoria de datasets2 com o arquivo local (somente
    # leitura). Sem isso, selectDataset buscaria o dataset na UCI pela internet.
    payload = _read_pickle(path)
    _, key, nClusters, display = datasets2._REGISTRY[id]
    if payload.get('key') != key:
        raise ValueError(f'{path} nao corresponde ao dataset {id} ({key})')
    datasets2._RAW_CACHE[id] = [np.asarray(payload['cont'], dtype=float),
                                payload['cat_df'].astype(object),
                                list(payload['ref']), nClusters, display]


def save_summaries(df, out_dir, id):
    # Mesmos resumos de sweep_and_summarize em experiment2_parallel.py.
    scored = df.dropna(subset=['mean_ari'])
    if len(scored):
        best = scored.loc[scored.groupby('method')['mean_ari'].idxmax()]
        best = best[['method', 'condition', 'mean_ari', 'sd_ari', 'mean_nmi', 'mean_fr']]
        best = best.rename(columns={'condition': 'best_condition',
                                    'mean_ari': 'best_ari',
                                    'sd_ari': 'best_sd_ari',
                                    'mean_nmi': 'best_nmi',
                                    'mean_fr': 'best_fr'})
        avg = (scored.groupby('method')['mean_ari'].mean()
               .reset_index().rename(columns={'mean_ari': 'avg_ari_conditions'}))
        resumo = best.merge(avg, on='method')
        resumo = resumo.sort_values('best_ari', ascending=False).reset_index(drop=True)
        resumo.to_csv(out_dir / f'sweep_resumo_id{id}.csv', index=False)
    pivot = df.pivot_table(index='condition', columns='method', values='mean_ari')
    pivot.to_csv(out_dir / f'sweep_pivot_id{id}.csv')


def run_dataset(task):
    method, id, mc, nRep, out_dir, cache_path = task
    out_dir = Path(out_dir)
    inicio = time.time()
    np.random.seed(SEED)
    random.seed(SEED)
    try:
        with open(out_dir / 'logs' / f'id{id}.log', 'w', encoding='utf-8') as log, \
                contextlib.redirect_stdout(log):
            if cache_path is not None:
                load_local(id, cache_path)
            rows = []
            for cond_name, prep in conditions():
                summary = experiment2.run_once(id, mc, nRep, method, prep, verbose=True)
                summary['condition'] = cond_name
                rows.append(summary)
                # Grava a cada condicao para nao perder o que ja terminou.
                pd.DataFrame(rows).to_csv(out_dir / f'sweep_full_id{id}.csv', index=False)
        df = pd.DataFrame(rows)
        save_summaries(df, out_dir, id)
        return {'id': id, 'dataset': str(df['dataset'].iloc[0]), 'status': 'ok',
                'tempo_s': round(time.time() - inicio, 1)}
    except Exception as error:
        (out_dir / f'erro_id{id}.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return {'id': id, 'dataset': datasets2._REGISTRY.get(id, ('', '', '', '?'))[3],
                'status': f'erro: {type(error).__name__}: {error}',
                'tempo_s': round(time.time() - inicio, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Executa um metodo nos datasets reais, com um processo por dataset.')
    parser.add_argument('--method', default='IMFCM4', choices=METHODS)
    parser.add_argument('--datasets', type=int, nargs='*', default=None,
                        help='IDs do registro de datasets2 (padrao: todos).')
    parser.add_argument('--mc', type=int, default=1)
    parser.add_argument('--nrep', type=int, default=200)
    parser.add_argument('--processes', type=int, default=os.cpu_count())
    parser.add_argument('--out-dir', default=None,
                        help='Pasta de saida (padrao: results_real/<METODO>).')
    args = parser.parse_args()

    ids = args.datasets or sorted(datasets2._REGISTRY)
    paths = local_cache_paths()
    # Maiores primeiro: os datasets longos comecam cedo e os pequenos ocupam os
    # nucleos que forem liberando.
    ids = sorted(ids, key=lambda i: -paths.get(i, (None, 0))[1])

    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR / args.method
    (out_dir / 'logs').mkdir(parents=True, exist_ok=True)

    tasks = [(args.method, i, args.mc, args.nrep, str(out_dir), paths.get(i, (None, 0))[0])
             for i in ids]
    print(f'Metodo {args.method}: {len(tasks)} datasets, {args.processes} processos, '
          f'mc={args.mc}, nRep={args.nrep}. Saida: {out_dir}', flush=True)

    inicio = time.time()
    status = []
    with Pool(args.processes, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(run_dataset, tasks):
            status.append(res)
            print(f"[{len(status)}/{len(tasks)}] id {res['id']} {res['dataset']}: "
                  f"{res['status']} ({res['tempo_s']} s)", flush=True)
            with open(out_dir / 'execucao.json', 'w', encoding='utf-8') as f:
                json.dump({'metodo': args.method, 'mc': args.mc, 'nrep': args.nrep,
                           'tempo_total_s': round(time.time() - inicio, 1),
                           'datasets': sorted(status, key=lambda r: r['id'])},
                          f, indent=2, ensure_ascii=False)

    print(f'Concluido em {time.time() - inicio:.1f} s', flush=True)
