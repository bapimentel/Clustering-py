import argparse
import glob
import os
from pathlib import Path

import pandas as pd

# Consolida os arquivos sweep_full_id{ID}.csv gerados por experiment2.py e
# imprime, para cada metrica, uma tabela com datasets nas linhas e metodos nas
# colunas. Cada sweep_full contem varias condicoes de pre-processamento por
# metodo; e preciso agregar sobre as condicoes para obter um valor por celula.
#
# Alem das tabelas por metrica, este script tambem reporta:
#   1. a melhor condicao de pre-processamento por (dataset, metodo) segundo a
#      metrica de selecao, com o valor atingido e a descricao textual da
#      condicao vencedora;
#   2. um ranking global (leaderboard) ordenado com os melhores no topo;
#   3. uma tabela de ranking dos algoritmos por dataset (posicao 1 = melhor).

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

# Metricas em que valores menores indicam melhor desempenho. As demais sao
# tratadas como "maior e melhor". Determina a escolha da melhor condicao, a
# ordenacao do leaderboard e a atribuicao de posicoes no ranking.
LOWER_IS_BETTER = {'mean_db', 'mean_J'}

# Colunas de metadados que nunca descrevem uma condicao de pre-processamento.
KNOWN_META = {'id', 'dataset', 'method'}


def load_sweeps(directory):
    pattern = os.path.join(str(directory), 'sweep_full_id*.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f'Nenhum sweep_full_id*.csv encontrado em {directory}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, files


def detect_condition_cols(df):
    # Trata como condicao toda coluna que nao e metadado (id/dataset/method)
    # nem coluna de metrica (prefixos mean_/std_). O usuario pode sobrescrever
    # a deteccao com --condition-cols.
    cond = []
    for c in df.columns:
        if c in KNOWN_META:
            continue
        if c.startswith('mean_') or c.startswith('std_'):
            continue
        if str(c).startswith('Unnamed'):
            continue
        cond.append(c)
    return cond


def id_name_map(df):
    # Mapa id -> nome do dataset e ordem estavel por id.
    id_name = (df[['id', 'dataset']].drop_duplicates()
               .set_index('id')['dataset'].to_dict())
    order = sorted(id_name)
    return id_name, order


def pivot_by_id(frame, values, id_name, order):
    # Pivota por id (estavel) e reetiqueta as linhas com o nome do dataset,
    # evitando colisao caso dois ids compartilhem o mesmo nome.
    piv = frame.pivot(index='id', columns='method', values=values).reindex(order)
    piv.index = [id_name[i] for i in piv.index]
    piv.index.name = 'dataset'
    piv.columns.name = None
    return piv


def best_idx(df, metric):
    # Indice da linha vencedora por (id, metodo) segundo a direcao da metrica.
    grp = df.groupby(['id', 'method'])[metric]
    return grp.idxmin() if metric in LOWER_IS_BETTER else grp.idxmax()


def consolidate(df, metrics, id_name, order, agg='best', select_by='mean_ari'):
    if agg == 'best':
        # Para cada (dataset, metodo), escolhe a condicao de melhor select_by e
        # reporta as metricas dessa mesma condicao.
        agg_df = df.loc[best_idx(df, select_by)]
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
        tables[m] = pivot_by_id(agg_df, m, id_name, order)
    return tables


def best_condition_frame(df, select_by, condition_cols):
    # Uma linha por (dataset, metodo): a condicao vencedora segundo select_by,
    # com todas as metricas e um rotulo textual da condicao.
    best = df.loc[best_idx(df, select_by)].copy()
    if condition_cols:
        best['condition'] = best[condition_cols].apply(
            lambda r: ' | '.join(f'{c}={r[c]}' for c in condition_cols), axis=1)
    else:
        best['condition'] = '(sem colunas de condicao)'
    return best


def best_condition_tables(best, select_by, id_name, order):
    # Tabela de valores (metrica de selecao na melhor condicao) e tabela com o
    # rotulo textual da condicao vencedora, ambas datasets x metodos.
    valores = pivot_by_id(best, select_by, id_name, order)
    condicoes = pivot_by_id(best, 'condition', id_name, order)
    return valores, condicoes


def leaderboard(best, metric, top=None):
    # Lista global (dataset, metodo, condicao, valor) com os melhores no topo.
    asc = metric in LOWER_IS_BETTER
    cols = ['dataset', 'method', 'condition', metric]
    lb = best[cols].sort_values(metric, ascending=asc).reset_index(drop=True)
    lb.insert(0, 'rank', range(1, len(lb) + 1))
    if top:
        lb = lb.head(top)
    return lb


def pivot_by_id_mean(frame, values, id_name, order):
    # Como pivot_by_id, mas usa pivot_table (media) para tolerar eventuais
    # linhas repetidas dentro de uma mesma condicao sem levantar erro.
    piv = (frame.pivot_table(index='id', columns='method', values=values, aggfunc='mean')
                .reindex(order))
    piv.index = [id_name[i] for i in piv.index]
    piv.index.name = 'dataset'
    piv.columns.name = None
    return piv


def rank_from_pivot(piv, metric):
    # Posicao de cada metodo dentro de cada dataset (1 = melhor). Empates
    # recebem a posicao media das colocacoes disputadas: dois metodos
    # empatados nas posicoes 1 e 2 ficam ambos com 1.5 (a soma dividida por 2).
    asc_rank = metric in LOWER_IS_BETTER  # menor e melhor -> posicao 1 ao menor
    ranks = piv.rank(axis=1, ascending=asc_rank, method='average')
    mean_rank = ranks.mean(axis=0).sort_values()
    ranks = ranks[mean_rank.index]  # ordena colunas: melhor metodo a esquerda
    return ranks, mean_rank


def condition_key_label(cols, key):
    if not isinstance(key, tuple):
        key = (key,)
    return ' | '.join(f'{c}={v}' for c, v in zip(cols, key))


def per_condition_rankings(df, metrics, condition_cols, id_name, order):
    # Para cada condicao de pre-processamento e cada metrica, um ranking
    # datasets x metodos. Retorna lista de (rotulo_condicao, metrica, ranks,
    # mean_rank), com as condicoes em ordem estavel.
    resultados = []
    if condition_cols:
        grupos = df.groupby(condition_cols, dropna=False)
        itens = [(condition_key_label(condition_cols, k), sub) for k, sub in grupos]
    else:
        itens = [('(condicao unica)', df)]
    for rotulo, sub in itens:
        for m in metrics:
            if m not in sub.columns:
                continue
            piv = pivot_by_id_mean(sub, m, id_name, order)
            ranks, mean_rank = rank_from_pivot(piv, m)
            resultados.append((rotulo, m, ranks, mean_rank))
    return resultados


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


def print_best_condition(valores, condicoes, select_by, save_dir=None):
    label = METRIC_LABELS.get(select_by, select_by)
    print(f'\n=== Melhor valor por (dataset, metodo) segundo {label} ===')
    print(valores.to_string(float_format=lambda x: f'{x:.4f}'))
    # A tabela de condicao vencedora nao e impressa; e gravada em CSV com --save.
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        v = os.path.join(save_dir, f'melhor_valor_{label}.csv')
        c = os.path.join(save_dir, f'melhor_condicao_{label}.csv')
        valores.to_csv(v)
        condicoes.to_csv(c)
        print(f'salvo em {v}')
        print(f'salvo em {c}')


def save_leaderboard(lb, metric, save_dir=None):
    # O leaderboard nao e impresso no console; e gravado em CSV com --save.
    if save_dir is None:
        return
    label = METRIC_LABELS.get(metric, metric)
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, f'leaderboard_{label}.csv')
    lb.to_csv(out, index=False)
    print(f'salvo em {out}')


def _slug(text):
    return ''.join(ch if (ch.isalnum() or ch in '.-') else '_'
                   for ch in str(text)).strip('_')


def print_per_condition_rankings(resultados, save_dir=None):
    def _fmt(x):
        return f'{x:.0f}' if float(x).is_integer() else f'{x:.1f}'
    print('\n=== Ranking dos algoritmos por dataset, por condicao e metrica (1 = melhor) ===')
    for rotulo, metric, ranks, mean_rank in resultados:
        label = METRIC_LABELS.get(metric, metric)
        print(f'\n[condicao: {rotulo}]  metrica: {label}')
        print(ranks.to_string(float_format=_fmt, na_rep='-'))
        print('  posicao media: '
              + ', '.join(f'{c}={mean_rank[c]:.2f}' for c in mean_rank.index))
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            out = os.path.join(save_dir, f'ranking_{_slug(rotulo)}_{label}.csv')
            tab = ranks.copy()
            tab.loc['posicao_media'] = mean_rank
            tab.to_csv(out)
    if save_dir is not None:
        print(f'\ntabelas de ranking por condicao salvas em {save_dir}')



def main():
    parser = argparse.ArgumentParser(
        description='Consolida sweep_full_id*.csv em tabelas datasets x metodos por metrica.')
    parser.add_argument('--dir', default=str(DEFAULT_DIR),
                        help='pasta com os sweep_full_id*.csv (padrao: results_real ao lado deste script)')
    parser.add_argument('--agg', choices=['best', 'mean'], default='best',
                        help="agregacao das tabelas por metrica: 'best' (melhor condicao) ou 'mean' (media)")
    parser.add_argument('--select', default='mean_ari',
                        help="metrica que define a melhor condicao na secao 'melhor condicao' e em --agg best")
    parser.add_argument('--rank-metric', default=None,
                        help='metrica do leaderboard e do ranking (padrao: mesmo valor de --select)')
    parser.add_argument('--metrics', default=','.join(DEFAULT_METRICS),
                        help='metricas das tabelas por metrica, separadas por virgula (ex.: mean_ari,mean_nmi,mean_fr)')
    parser.add_argument('--condition-cols', default=None,
                        help='colunas que descrevem a condicao, separadas por virgula (padrao: deteccao automatica)')
    parser.add_argument('--top', type=int, default=15,
                        help='numero de linhas exibidas no leaderboard (0 = todas)')
    parser.add_argument('--save', action='store_true',
                        help='salva cada tabela consolidada em CSV na mesma pasta')
    args = parser.parse_args()

    metrics = [x.strip() for x in args.metrics.split(',') if x.strip()]
    rank_metric = args.rank_metric or args.select

    df, files = load_sweeps(args.dir)
    print(f'Arquivos consolidados ({len(files)}):')
    for f in files:
        print(f'  {os.path.basename(f)}')

    if args.select not in df.columns:
        raise SystemExit(f'metrica de selecao ausente nos dados: {args.select}')
    if rank_metric not in df.columns:
        raise SystemExit(f'metrica de ranking ausente nos dados: {rank_metric}')

    id_name, order = id_name_map(df)

    if args.condition_cols:
        condition_cols = [c.strip() for c in args.condition_cols.split(',') if c.strip()]
    else:
        condition_cols = detect_condition_cols(df)
    print(f'\nColunas tratadas como condicao ({len(condition_cols)}): '
          f'{condition_cols if condition_cols else "(nenhuma detectada)"}')

    save_dir = args.dir if args.save else None
    top = args.top if args.top and args.top > 0 else None

    # 1. Tabelas por metrica (comportamento original, respeita --agg).
    tables = consolidate(df, metrics, id_name, order, agg=args.agg, select_by=args.select)
    print_tables(tables, args.agg, args.select, save_dir=save_dir)

    # 2. Melhor condicao por (dataset, metodo) segundo a metrica de selecao.
    best_sel = best_condition_frame(df, args.select, condition_cols)
    valores, condicoes = best_condition_tables(best_sel, args.select, id_name, order)
    print_best_condition(valores, condicoes, args.select, save_dir=save_dir)

    # Base para leaderboard e ranking: se a metrica coincide com --select,
    # reaproveita best_sel; caso contrario, reseleciona a melhor condicao pela
    # propria metrica de ranking para manter a coerencia interna.
    if rank_metric == args.select:
        best_rank = best_sel
    else:
        best_rank = best_condition_frame(df, rank_metric, condition_cols)

    # 3. Leaderboard global (nao impresso; gravado em CSV com --save).
    lb = leaderboard(best_rank, rank_metric, top=top)
    save_leaderboard(lb, rank_metric, save_dir=save_dir)

    # 4. Ranking dos algoritmos por dataset, uma tabela por condicao e metrica.
    resultados = per_condition_rankings(df, metrics, condition_cols, id_name, order)
    print_per_condition_rankings(resultados, save_dir=save_dir)


if __name__ == '__main__':
    main()