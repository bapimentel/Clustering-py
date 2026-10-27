import os

# Paralelismo por execucao: cada processo usa uma unica thread de BLAS, para que
# os nucleos sejam ocupados pelos processos (definido antes de importar numpy).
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

import datasets2
import experiment2


# ---------------------------------------------------------------------------
# Executa metodos nos datasets reais, com um processo por execucao
# (metodo, dataset, condicao).
#
# Cada dataset roda as mesmas 8 condicoes de experiment2_parallel.py
# (standard/yeojohnson x PCA 2/5 x branqueamento), com run_once de
# experiment2.py, mc=1 e nRep=200. run_once fixa a semente 42 no inicio de
# cada execucao, entao o resultado nao depende da ordem das execucoes nem do
# processo, e e o mesmo de experiment2_parallel.py.
#
# Os dados de cada dataset sao lidos uma unica vez, no processo principal
# (arquivo local em datasets/ ou UCI), e enviados aos processos.
#
# Saida em results_real/<METODO>/, no formato de experiment2_parallel.py
# (sweep_full_id*.csv, lido por consolidar_result_reais.py). O log de cada
# execucao fica em results_real/<METODO>/logs/.
#
# Exemplo:
#   python experiment2_datasets_parallel.py --methods IMFCM4 FCM GK
# ---------------------------------------------------------------------------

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


def load_raw(id, path):
    # Dados brutos no formato do cache em memoria de datasets2. Usa o arquivo
    # local (somente leitura) quando existe; senao, busca na UCI pela internet,
    # como selectDataset.
    if path is None:
        return datasets2._load(id)
    payload = _read_pickle(path)
    _, key, nClusters, display = datasets2._REGISTRY[id]
    if payload.get('key') != key:
        raise ValueError(f'{path} nao corresponde ao dataset {id} ({key})')
    return [np.asarray(payload['cont'], dtype=float), payload['cat_df'].astype(object),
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


def run_condition(task):
    method, id, k, mc, nRep, out_dir, raw = task
    out_dir = Path(out_dir)
    cond_name, prep = conditions()[k]
    inicio = time.time()
    try:
        with open(out_dir / 'logs' / f'id{id}_c{k + 1}.log', 'w', encoding='utf-8') as log, \
                contextlib.redirect_stdout(log):
            datasets2._RAW_CACHE[id] = raw
            summary = experiment2.run_once(id, mc, nRep, method, prep, verbose=True)
        summary['condition'] = cond_name
        return {'method': method, 'id': id, 'k': k, 'summary': summary, 'status': 'ok',
                'tempo_s': round(time.time() - inicio, 1)}
    except Exception as error:
        (out_dir / f'erro_id{id}_c{k + 1}.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return {'method': method, 'id': id, 'k': k, 'summary': None,
                'status': f'erro: {type(error).__name__}: {error}',
                'tempo_s': round(time.time() - inicio, 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Executa metodos nos datasets reais, com um processo por execucao '
                    '(metodo, dataset, condicao).')
    parser.add_argument('--methods', nargs='+', default=['IMFCM4'], choices=METHODS)
    parser.add_argument('--datasets', type=int, nargs='*', default=None,
                        help='IDs do registro de datasets2 (padrao: todos).')
    parser.add_argument('--mc', type=int, default=1)
    parser.add_argument('--nrep', type=int, default=200)
    parser.add_argument('--processes', type=int, default=os.cpu_count())
    parser.add_argument('--out-dir', default=str(RESULTS_DIR),
                        help='Pasta de saida; cada metodo grava em <pasta>/<METODO> (padrao: results_real).')
    args = parser.parse_args()

    ids = args.datasets or sorted(datasets2._REGISTRY)
    paths = local_cache_paths()
    raw = {i: load_raw(i, paths.get(i, (None, 0))[0]) for i in ids}

    out_dirs = {m: Path(args.out_dir) / m for m in args.methods}
    for out_dir in out_dirs.values():
        (out_dir / 'logs').mkdir(parents=True, exist_ok=True)

    # Maiores primeiro, e IMFCM4 antes dos demais: as execucoes longas comecam
    # cedo e as curtas ocupam os nucleos que forem liberando.
    nConditions = len(conditions())
    tasks = [(m, i, k, args.mc, args.nrep, str(out_dirs[m]), raw[i])
             for m in args.methods for i in ids for k in range(nConditions)]
    tasks.sort(key=lambda t: -len(raw[t[1]][2]) * (1000 if t[0] == 'IMFCM4' else 1))
    print(f'Metodos {args.methods}: {len(ids)} datasets x {nConditions} condicoes, '
          f'{len(tasks)} execucoes, {args.processes} processos, mc={args.mc}, nRep={args.nrep}. '
          f'Saida: {args.out_dir}', flush=True)

    inicio = time.time()
    rows = {(m, i): {} for m in args.methods for i in ids}
    status = {m: {} for m in args.methods}
    with Pool(args.processes, maxtasksperchild=1) as pool:
        for n, res in enumerate(pool.imap_unordered(run_condition, tasks), start=1):
            m, i, k = res['method'], res['id'], res['k']
            if res['summary'] is not None:
                rows[(m, i)][k] = res['summary']
                # Grava a cada condicao para nao perder o que ja terminou.
                df = pd.DataFrame([rows[(m, i)][c] for c in sorted(rows[(m, i)])])
                df.to_csv(out_dirs[m] / f'sweep_full_id{i}.csv', index=False)
                if len(rows[(m, i)]) == nConditions:
                    save_summaries(df, out_dirs[m], i)

            entry = status[m].setdefault(i, {'id': i, 'dataset': raw[i][4], 'status': 'ok', 'tempo_s': 0})
            entry['tempo_s'] = round(entry['tempo_s'] + res['tempo_s'], 1)
            if res['status'] != 'ok':
                entry['status'] = res['status']
            print(f"[{n}/{len(tasks)}] {m} id {i} {raw[i][4]} condicao {k + 1}: "
                  f"{res['status']} ({res['tempo_s']} s)", flush=True)
            with open(out_dirs[m] / 'execucao.json', 'w', encoding='utf-8') as f:
                json.dump({'metodo': m, 'mc': args.mc, 'nrep': args.nrep,
                           'tempo_total_s': round(time.time() - inicio, 1),
                           'datasets': sorted(status[m].values(), key=lambda r: r['id'])},
                          f, indent=2, ensure_ascii=False)

    print(f'Concluido em {time.time() - inicio:.1f} s', flush=True)
