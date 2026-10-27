import numpy as np
import pandas as pd
from metrics import FR_Index
from sklearn.metrics import davies_bouldin_score, silhouette_score, normalized_mutual_info_score
from sklearn.metrics.cluster import adjusted_rand_score
import random
import time
import os
import argparse
from pathlib import Path

from datasets2 import selectDataset, REAL_DATASETS
from methods.FCM import FCM
from methods.MFCM import MFCM
from methods.FCM_D import FCM_D
from methods.FCM_S import FCM_S
from methods.FCM_WD import FCM_WD
from methods.IMFCM import IMFCM
from methods.IMFCM2 import IMFCM2
from methods.IMFCM3 import IMFCM3
from methods.GK import GK
from methods.FCM_MFCM import FCM_MFCM
from methods.FCM_MahalanobisFisher import FCM_MahalanobisFisher
from methods.FCM_Mahalanobis import FCM_Mahalanobis
from methods.FCM_PFCV import FCM_PFCV
from methods.FCM_CM import FCM_CM
from methods.FCM_SM import FCM_SM
from methods.GG import GG


SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Diretorio de saida ancorado no local deste arquivo, e nao no diretorio de
# onde o python foi chamado. Assim results_real fica sempre ao lado do script.
PASTA_SCRIPT = Path(__file__).resolve().parent
RESULTS_DIR = PASTA_SCRIPT / "results_real"


# Metodos disponiveis (os que execute() reconhece). Use estes nomes ao
# escolher METHODS na secao de configuracao, no final do arquivo.
AVAILABLE_METHODS = [
    'FCM',
    'MFCM',
    'FCM_D',
    'FCM_S',
    'FCM_WD',
    'IMFCM',
    'IMFCM2',
    'IMFCM3',
    'GK',
    'FCM_MFCM',
    'FCM_MahalanobisFisher',
    'FCM_Mahalanobis',
    'FCM_PFCV',
    'FCM_CM',
    'FCM_SM',
    'GG',
]


# ---------------------------------------------------------------------------
# execute e calculate_accuracy: preservados de experiment.py
# ---------------------------------------------------------------------------

def execute(nRep, dataset, centersAll, exec_time, method, parM=2):
    Jmin = 2147483647    # int_max do R
    best_resp = 0
    indices = None
    bestPar = parM

    for r in range(nRep):
        print(f'Rep: {r+1}/{nRep}')
        centers = list(map(int, centersAll[r,].tolist()))

        if method=='MFCM':
            resp = MFCM(dataset, centers, parM)
        elif method=='FCM':
            resp = FCM(dataset, centers, parM)
        elif method=='FCM_D':
            resp = FCM_D(dataset, centers, parM)
        elif method=='FCM_S':
            resp = FCM_S(dataset, centers, parM)
        elif method=='FCM_WD':
            resp = FCM_WD(dataset, centers, parM)
        elif method=='IMFCM':
            resp = IMFCM(dataset, centers, parM)
        elif method == 'IMFCM2':
            resp = IMFCM2(dataset, centers, parM)
        elif method == 'IMFCM3':
            resp = IMFCM3(dataset, centers, parM)
        elif method=='GK':
            resp = GK(dataset, centers, parM)
        elif method=='FCM_PFCV':
            resp = FCM_PFCV(dataset,centers,parM)
        elif method=='FCM_MFCM':
            resp = FCM_MFCM(dataset, centers, parM, 0.5)
        elif method=='FCM_MahalanobisFisher':
            resp = FCM_MahalanobisFisher(dataset, centers, parM)
        elif method=='FCM_Mahalanobis':
            resp = FCM_Mahalanobis(dataset, centers, parM)
        elif method=='FCM_CM':
            resp = FCM_CM(dataset, centers, parM)
        elif method=='FCM_SM':
            resp = FCM_SM(dataset, centers, parM)
        elif method=='GG':
            resp = GG(dataset, centers, parM)

        J = resp[0]

        if (Jmin > J):
            Jmin = J
            best_resp = resp
            if method == 'IMFCM':
                indices = resp[5]
            if method == 'IMFCM_PSO':
                bestPar = resp[6]

    dict = {'Jmin': best_resp[0], 'bestL': best_resp[1], 'bestM': best_resp[2],
            'exec_time': best_resp[4], 'indices': indices, 'bestPar': bestPar}

    return dict


def calculate_accuracy(L, ref, U, dataset):
    # ARI e NMI continuam definidos mesmo quando o metodo encontra apenas
    # um cluster. Por isso, nao devem ser descartados se uma metrica interna
    # (Silhouette/Davies-Bouldin) nao puder ser calculada.
    ari = adjusted_rand_score(L, ref)
    nmi = normalized_mutual_info_score(ref, L, average_method='arithmetic')

    n_labels = len(np.unique(L))
    valid_internal = 2 <= n_labels < len(dataset)

    if valid_internal:
        try:
            silhouette = silhouette_score(dataset, L)
        except (ValueError, FloatingPointError):
            silhouette = np.nan

        try:
            db = davies_bouldin_score(dataset, L)
            if not np.isfinite(db):
                db = np.nan
        except (ValueError, FloatingPointError, ZeroDivisionError):
            db = np.nan
    else:
        silhouette = np.nan
        db = np.nan

    try:
        fr = FR_Index(U, ref)
        if not np.isfinite(fr):
            fr = np.nan
    except (ValueError, IndexError, FloatingPointError, ZeroDivisionError):
        fr = np.nan

    return [ari, nmi, silhouette, db, fr]


# ---------------------------------------------------------------------------
# run_once: adaptado de experiment(). Recebe prep (condicao de
# pre-processamento) e devolve um resumo com medias e desvios, em vez de
# apenas imprimir. O dado real e deterministico; a variabilidade vem da
# inicializacao dos centros (nRep) e das mc reamostragens de centros.
# ---------------------------------------------------------------------------

def run_once(indexData, mc, nRep, method, prep=None, verbose=True):
    # Cada execucao (metodo, dataset, condicao) comeca com a semente 42: todos os
    # metodos recebem os mesmos centros iniciais, que nao dependem das execucoes
    # anteriores do mesmo processo.
    np.random.seed(SEED)
    random.seed(SEED)
    exec_time = 0

    ari_scores, nmi_scores = [], []
    silhouette_scores, db_scores, fr_scores = [], [], []
    J_scores, m_scores = [], []

    dataName = None

    for i in range(mc):
        synthetic = selectDataset(indexData, prep)
        dataset = synthetic[0]
        ref = synthetic[1]
        nClusters = synthetic[2]
        dataName = synthetic[3]

        if i == 0 and verbose:
            print('----------------------------------------------------')
            print(f'Dataset escolhido: {dataName}')
            print(f'Metodo: {method}')

        centersMC = np.zeros((nRep, nClusters))
        for c in range(nRep):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        result = execute(nRep, dataset, centersMC, exec_time, method)
        exec_time += result['exec_time']

        L = result['bestL']
        U = result['bestM']

        # calculate_accuracy trata individualmente metricas que eventualmente
        # nao estejam definidas; ARI/NMI nao sao descartados por causa disso.
        metrics = calculate_accuracy(L, ref, U, dataset)

        metrics = metrics + [result['Jmin']] + [result['bestPar']]

        ari_scores.append(metrics[0])
        nmi_scores.append(metrics[1])
        silhouette_scores.append(metrics[2])
        db_scores.append(metrics[3])
        fr_scores.append(metrics[4])
        J_scores.append(result['Jmin'])
        m_scores.append(result['bestPar'])

        if verbose:
            print(f'MC: {i+1}/{mc}')

    summary = {
        'dataset': dataName,
        'id': indexData,
        'method': method,
        'mean_ari': np.nanmean(ari_scores), 'sd_ari': np.nanstd(ari_scores),
        'mean_nmi': np.nanmean(nmi_scores), 'sd_nmi': np.nanstd(nmi_scores),
        'mean_silhouette': np.nanmean(silhouette_scores), 'sd_silhouette': np.nanstd(silhouette_scores),
        'mean_db': np.nanmean(db_scores), 'sd_db': np.nanstd(db_scores),
        'mean_fr': np.nanmean(fr_scores), 'sd_fr': np.nanstd(fr_scores),
        'mean_J': np.nanmean(J_scores), 'sd_J': np.nanstd(J_scores),
    }

    if verbose:
        print(f"Media ARI: {summary['mean_ari']} ({summary['sd_ari']})")
        print(f"Media NMI: {summary['mean_nmi']} ({summary['sd_nmi']})")
        print(f"Media FR:  {summary['mean_fr']} ({summary['sd_fr']})")

    return summary


# ---------------------------------------------------------------------------
# Condicoes de pre-processamento (desenho em estagios)
#
# Estagio 1: compara escalonadores no espaco completo, sem PCA.
# Estagio 2: fixa o melhor escalonador e varia a variancia retida no PCA e o
#            branqueamento. variance=None mantem o espaco escalonado completo,
#            servindo de referencia dentro do estagio.
# A projecao em duas componentes (variance=2) fica reservada a visualizacao
# via viz_prep e nao entra na pontuacao.
# ---------------------------------------------------------------------------

def stage1_conditions():
    return [
        ("original", None),
        ("standard", {'scaler': 'standard'}),
        ("robust", {'scaler': 'robust'}),
        ("yeojohnson", {'scaler': 'yeojohnson'}),
    ]


def stage2_conditions(scaler='standard'):
    conds = []
    for var in [0.90, 0.95, 0.99, None]:
        whiten_options = [False, True] if var is not None else [False]
        for whiten in whiten_options:
            tag_var = 'full' if var is None else var
            name = f"{scaler}|pca={tag_var}|whiten={whiten}"
            conds.append((name, {'scaler': scaler, 'variance': var, 'whiten': whiten}))
    return conds


def viz_prep(scaler='standard'):
    # Apenas para visualizacao (plot_scatter em experiment.py), nunca para metricas.
    return {'scaler': scaler, 'variance': 2, 'whiten': True}


def preprocessing_conditions(scalers=('standard', 'robust', 'yeojohnson'),
                             variances=(0.90, 0.95, 0.99),
                             whitens=(False, True)):
    # Sequencia dos itens 3 a 9, como produto de fatores:
    #   escalonador (3 StandardScaler, 4 RobustScaler, 5 Yeo-Johnson)
    #   x PCA apos a transformacao (6) retendo 90/95/99% da variancia (7)
    #   x branqueamento testado separadamente (9)
    # A projecao em duas componentes (item 8) fica de fora: e so para
    # visualizacao, obtida via viz_prep, e nunca pontuada.
    conds = []
    for scaler in scalers:
        for var in variances:
            for whiten in whitens:
                name = f"{scaler}|pca={var}|whiten={whiten}"
                conds.append((name, {'scaler': scaler, 'variance': var, 'whiten': whiten}))
    return conds


# ---------------------------------------------------------------------------
# Varredura sobre datasets reais x condicoes
# ---------------------------------------------------------------------------

def run_all(method, conditions, mc, nRep, datasets=None, out_csv=None):
    datasets = REAL_DATASETS if datasets is None else datasets
    rows = []

    for indexData in datasets:
        for cond_name, prep in conditions:
            print('====================================================')
            print(f'Dataset id {indexData} | Condicao: {cond_name}')
            summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
            summary['condition'] = cond_name
            rows.append(summary)

    df = pd.DataFrame(rows)
    if out_csv is not None:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True) if os.path.dirname(out_csv) else None
        df.to_csv(out_csv, index=False)
        print(f'Resultados salvos em {out_csv}')
    return df


# ---------------------------------------------------------------------------
# Comparacao estatistica entre condicoes (Friedman e, se disponivel, Nemenyi)
# Blocos = datasets; tratamentos = condicoes. Metrica padrao: mean_ari.
# ---------------------------------------------------------------------------

def friedman_test(df, metric='mean_ari'):
    from scipy.stats import friedmanchisquare

    table = df.pivot(index='id', columns='condition', values=metric).dropna(axis=0)
    if table.shape[1] < 3:
        print('Friedman requer ao menos 3 condicoes.')
        return None

    samples = [table[c].values for c in table.columns]
    stat, p = friedmanchisquare(*samples)
    print(f'Friedman ({metric}): estatistica={stat:.4f}, p={p:.4g}')

    mean_ranks = table.rank(axis=1, ascending=False).mean(axis=0)
    print('Ranking medio por condicao (1 = melhor):')
    print(mean_ranks.sort_values())

    nemenyi = None
    try:
        import scikit_posthocs as sp
        nemenyi = sp.posthoc_nemenyi_friedman(table.values)
        nemenyi.index = table.columns
        nemenyi.columns = table.columns
        print('Pos-teste de Nemenyi (p-valores par a par):')
        print(nemenyi)
    except ImportError:
        print('scikit-posthocs ausente: instale para o pos-teste de Nemenyi.')

    return {'stat': stat, 'p': p, 'mean_ranks': mean_ranks, 'nemenyi': nemenyi}


# ---------------------------------------------------------------------------
# Comparacao entre metodos para um dado dataset
#
# Fixa o dataset e a condicao de pre-processamento (prep) e roda cada metodo
# sob as mesmas condicoes, devolvendo uma tabela ordenada por ARI medio.
# ---------------------------------------------------------------------------

def compare_methods(indexData, methods, prep, mc, nRep, out_csv=None):
    rows = []
    for method in methods:
        print('====================================================')
        print(f'Dataset id {indexData} | Metodo: {method}')
        summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
        rows.append(summary)

    df = pd.DataFrame(rows)

    cols = ['method', 'dataset', 'mean_ari', 'sd_ari', 'mean_nmi', 'sd_nmi',
            'mean_fr', 'sd_fr', 'mean_silhouette', 'mean_db', 'mean_J']
    df = df[[c for c in cols if c in df.columns]]
    df = df.sort_values('mean_ari', ascending=False).reset_index(drop=True)

    dataName = df['dataset'].iloc[0] if len(df) else str(indexData)
    print('\n====================================================')
    print(f'Comparacao entre metodos | Dataset: {dataName}')
    print('(ordenado por ARI medio, do melhor para o pior)')
    print(df.to_string(index=False))

    if out_csv is not None:
        if os.path.dirname(out_csv):
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f'Comparacao salva em {out_csv}')

    return df


# ---------------------------------------------------------------------------
# Varredura da sequencia de pre-processamento (itens 3 a 9) para um dataset,
# com resumo por metodo ao final.
#
# Para o dataset dado, percorre em um for cada condicao da sequencia e, dentro,
# cada metodo. Ao final resume os resultados por metodo:
#   - melhor condicao de cada metodo e o ARI correspondente;
#   - ARI medio do metodo ao longo de todas as condicoes;
#   - tabela condicao x metodo (ARI medio), para ver o que ajuda cada metodo.
# ---------------------------------------------------------------------------

def sweep_and_summarize(indexData, methods, mc, nRep, conditions=None, out_dir=None):
    conditions = preprocessing_conditions() if conditions is None else conditions

    rows = []
    for cond_name, prep in conditions:                 # for pedido: sequencia
        for method in methods:
            print('====================================================')
            print(f'Dataset id {indexData} | Condicao: {cond_name} | Metodo: {method}')
            summary = run_once(indexData, mc, nRep, method, prep, verbose=True)
            summary['condition'] = cond_name
            rows.append(summary)

    df = pd.DataFrame(rows)
    dataName = df['dataset'].iloc[0] if len(df) else str(indexData)

    # Resumo por metodo (ignora condicoes que falharam, com ARI NaN)
    scored = df.dropna(subset=['mean_ari'])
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

    pivot = df.pivot_table(index='condition', columns='method', values='mean_ari')

    print('\n====================================================')
    print(f'Resumo por metodo | Dataset: {dataName}')
    print('(melhor condicao de cada metodo, ordenado por melhor ARI)')
    print(resumo.to_string(index=False))
    print('\nARI medio por condicao x metodo:')
    print(pivot.to_string())

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, f'sweep_full_id{indexData}.csv'), index=False)
        resumo.to_csv(os.path.join(out_dir, f'sweep_resumo_id{indexData}.csv'), index=False)
        pivot.to_csv(os.path.join(out_dir, f'sweep_pivot_id{indexData}.csv'))
        print(f'\nResultados salvos em {out_dir}')

    return df, resumo, pivot


if __name__ == "__main__":
    # =======================================================================
    # EXECUCAO PARALELA POR METODO
    #
    # Cada processo Python recebe exatamente um metodo via --method.
    # O arquivo .bat abre um processo independente para cada metodo.
    # As saidas sao gravadas em results_real/<METODO>/ para impedir que
    # processos paralelos sobrescrevam os mesmos arquivos CSV.
    # =======================================================================

    parser = argparse.ArgumentParser(
        description='Executa um unico metodo de clustering em todos os datasets e condicoes.'
    )
    parser.add_argument(
        '--method',
        required=True,
        choices=AVAILABLE_METHODS,
        help='Metodo a executar neste processo.'
    )
    parser.add_argument(
        '--mc',
        type=int,
        default=1,
        help='Numero de reamostragens externas. Padrao: 1.'
    )
    parser.add_argument(
        '--nrep',
        type=int,
        default=200,
        help='Numero de inicializacoes por reamostragem. Padrao: 200.'
    )
    parser.add_argument(
        '--first-dataset',
        type=int,
        default=13,
        help='Primeiro ID de dataset. Padrao: 13.'
    )
    parser.add_argument(
        '--last-dataset',
        type=int,
        default=50,
        help='Ultimo ID de dataset, inclusive. Padrao: 50.'
    )
    args = parser.parse_args()

    method = args.method
    METHODS = [method]
    DATASETS = list(range(args.first_dataset, args.last_dataset + 1))
    mc = args.mc
    nRep = args.nrep

    # Mantem exatamente as condicoes configuradas no arquivo original.
    CONDITIONS = preprocessing_conditions(
        scalers=('standard', 'yeojohnson'),
        variances=([2, 5]),
        whitens=(False, True),
    )

    # Diretorio exclusivo deste metodo: evita qualquer colisao entre processos.
    METHOD_RESULTS_DIR = RESULTS_DIR / method
    METHOD_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('====================================================')
    print(f'PROCESSO DO METODO: {method}')
    print(f'Datasets: {DATASETS[0]} a {DATASETS[-1]}')
    print(f'mc={mc} | nRep={nRep}')
    print(f'Saida: {METHOD_RESULTS_DIR}')
    print('====================================================')

    inicio = time.time()

    for indexData in DATASETS:
        sweep_and_summarize(
            indexData,
            METHODS,
            mc,
            nRep,
            conditions=CONDITIONS,
            out_dir=str(METHOD_RESULTS_DIR),
        )

    fim = time.time()
    print('\n====================================================')
    print(f'Metodo {method} concluido.')
    print(f'Tempo total: {fim - inicio:.1f}s')
    print(f'Resultados em: {METHOD_RESULTS_DIR}')
    print('====================================================')
