import argparse
import glob
import os
from pathlib import Path

import pandas as pd

# Consolida os arquivos sweep_full_id{ID}.csv gerados por experiment2.py e
# imprime, para cada metrica, uma tabela com datasets nas linhas e metodos nas
# colunas. Cada sweep_full contem varias condicoes de pre-processamento por
# metodo; e preciso agregar sobre as condicoes para obter um valor por celula.

PASTA_SCRIPT = Path(__file__).resolve().parent
DEFAULT_DIR = PASTA_SCRIPT / "results_real"

# Metricas exibidas por padrao (validacao externa). Ajuste via --metrics.
DEFAULT_METRICS = ['mean_ari', 'mean_nmi', 'mean_fr']

METRIC_LABELS = {
    'mean_ari': 'ARI',
    'mean_nmi': 'NMI',
    'mean_fr': 'FR',
    'mean_silhouette': 'Silhouette',
    'mean_db': 'Davies-Bouldin',
    'mean_J': 'J',
}


def load_sweeps(directory):
    pattern = os.path.join(str(directory), 'sweep_full_id*.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f'Nenhum sweep_full_id*.csv encontrado em {directory}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, files


def consolidate(df, metrics, agg='best', select_by='mean_ari'):
    # Mapa id -> nome do dataset e ordem estavel por id.
    id_name = (df[['id', 'dataset']].drop_duplicates()
               .set_index('id')['dataset'].to_dict())
    order = sorted(id_name)

    if agg == 'best':
        # Para cada (dataset, metodo), escolhe a condicao de maior select_by e
        # reporta as metricas dessa mesma condicao.
        idx = df.groupby(['id', 'method'])[select_by].idxmax()
        agg_df = df.loc[idx]
    elif agg == 'mean':
        # Media de cada metrica sobre todas as condicoes.
        agg_df = df.groupby(['id', 'method'], as_index=False).mean(numeric_only=True)
        agg_df['dataset'] = agg_df['id'].map(id_name)
    else:
        raise ValueError(f"agg deve ser 'best' ou 'mean', recebido: {agg}")

    tables = {}
    for m in metrics:
        if m not in agg_df.columns:
            print(f'[aviso] metrica ausente, ignorada: {m}')
            continue
        piv = agg_df.pivot(index='id', columns='method', values=m).reindex(order)
        piv.index = [id_name[i] for i in piv.index]
        piv.index.name = 'dataset'
        piv.columns.name = None
        tables[m] = piv
    return tables


def print_tables(tables, agg, select_by, save_dir=None):
    for m, piv in tables.items():
        label = METRIC_LABELS.get(m, m)
        criterio = f'melhor condicao por {select_by}' if agg == 'best' else 'media das condicoes'
        print(f'\n=== {label}  ({criterio}) ===')
        print(piv.to_string(float_format=lambda x: f'{x:.4f}'))
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            out = os.path.join(save_dir, f'consolidado_{label}.csv')
            piv.to_csv(out)
            print(f'salvo em {out}')


def main():
    parser = argparse.ArgumentParser(
        description='Consolida sweep_full_id*.csv em tabelas datasets x metodos por metrica.')
    parser.add_argument('--dir', default=str(DEFAULT_DIR),
                        help='pasta com os sweep_full_id*.csv (padrao: results_real ao lado deste script)')
    parser.add_argument('--agg', choices=['best', 'mean'], default='best',
                        help="agregacao sobre condicoes: 'best' (melhor condicao) ou 'mean' (media)")
    parser.add_argument('--select', default='mean_ari',
                        help="metrica usada para escolher a melhor condicao quando --agg best")
    parser.add_argument('--metrics', default=','.join(DEFAULT_METRICS),
                        help='metricas a exibir, separadas por virgula (ex.: mean_ari,mean_nmi,mean_fr)')
    parser.add_argument('--save', action='store_true',
                        help='salva cada tabela consolidada em CSV na mesma pasta')
    args = parser.parse_args()

    metrics = [x.strip() for x in args.metrics.split(',') if x.strip()]

    df, files = load_sweeps(args.dir)
    print(f'Arquivos consolidados ({len(files)}):')
    for f in files:
        print(f'  {os.path.basename(f)}')

    tables = consolidate(df, metrics, agg=args.agg, select_by=args.select)
    print_tables(tables, args.agg, args.select, save_dir=(args.dir if args.save else None))


if __name__ == '__main__':
    main()