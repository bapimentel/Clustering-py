import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from metrics import FR_Index
from sklearn.metrics import f1_score, davies_bouldin_score, silhouette_score, normalized_mutual_info_score
from sklearn.metrics.cluster import adjusted_rand_score
import random
import time

from datasets import selectDataset
from FCM import FCM
from MFCM import MFCM
from KMeans import KMeans
from filters import *

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

def execute(nRep, dataset, centersAll, exec_time, method):
    Jmin = 2147483647    # int_max do R
    bestL = 0            # melhor valor de L_resp
    bestM = 0            # melhor valor de M_resp
    best_centers = 0

    for r in range(nRep):
        #print(f'Rep: {r+1}/{nRep}')
        centers = list(map(int, centersAll[r,].tolist()))

        if method=='MFCM':
            resp = MFCM(dataset, centers, 2)
        elif method=='FCM':
            resp = FCM(dataset, centers, 2)

        J = resp[0]
        L_resp = resp[1]
        M_resp = resp[2]

        if (Jmin > J):
            Jmin = J
            bestL = L_resp
            bestM = M_resp
            best_centers = centers

        exec_time += resp[4]

    dict = {'Jmin': Jmin, 'bestL': bestL, 'bestM': bestM, 'exec_time': exec_time, 'best_centers': best_centers}
    # Retorna os centers de todas as iterações para o KMeans (mudar para criar uma nova lista exclusiva para o KMeans)

    return dict


def calculate_accuracy(L, ref, U, dataset):
    ari = adjusted_rand_score(L, ref)
    nmi = normalized_mutual_info_score(ref, L)
    silhouette = silhouette_score(dataset, L)
    db = davies_bouldin_score(dataset, L)
    fr = FR_Index(U, ref)

    return [ari, nmi, silhouette, db, fr]

def experiment(indexData, mc, nRep, method):

    exec_time = 0
    centers = 0

    ari_scores = []
    nmi_scores = []
    silhouette_scores = []
    db_scores = []
    fr_scores = []

    for i in range(mc):
        np.random.seed(i + int(time.time()))
        random.seed(i + int(time.time()))

        synthetic = selectDataset(indexData)
        dataset = synthetic[0]
        ref = synthetic[1]
        nClusters = synthetic[2]
        dataName = synthetic[3]
        # parameters = synthetic[4]

        if i == 0:
            print('----------------------------------------------------')
            print(f'Dataset escolhido: {dataName}')
            print(f'Metodo: {method}')
            plot_scatter_ieee(dataset, ref)
        

        centersMC = np.zeros((nRep, nClusters))

        for c in range(nRep):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        result = execute(nRep, dataset, centersMC, exec_time, method)
        centers = result['best_centers']
        exec_time += result['exec_time']

        L = result['bestL']
        U = result['bestM']

        metrics = calculate_accuracy(L, ref, U, dataset)

        ari_scores.append(metrics[0])
        nmi_scores.append(metrics[1])
        silhouette_scores.append(metrics[2])
        db_scores.append(metrics[3])
        fr_scores.append(metrics[4])
        

        print(f'MC: {i+1}/{mc}')

    #print(f'Labels previstos: {filtered_result}\nLabels reais: {ref}')

    mean_ari = np.mean(ari_scores)
    sd_ari = np.std(ari_scores)
    mean_nmi = np.mean(nmi_scores)
    sd_nmi = np.std(nmi_scores)
    mean_silhouette = np.mean(silhouette_scores)
    sd_silhouette = np.std((silhouette_scores))
    mean_db = np.mean(db_scores)
    sd_db = np.std(db_scores)
    mean_fr = np.mean(fr_scores)
    sd_fr = np.std(fr_scores)

    print(f'Média ARI: {mean_ari} ({sd_ari})')
    print(f'Média NMI: {mean_nmi} ({sd_nmi})')
    print(f'Média Silhouette: {mean_silhouette} ({sd_silhouette})')
    print(f'Média Davies-Bouldin: {mean_db} ({sd_db})')
    print(f'Média FR: {mean_fr} ({sd_fr})')

    data_info = (f'\nDataset: {dataName} | N_samples: {len(dataset)} | N_variaveis: {len(dataset[0])} | N_clusters: {nClusters}\nMetodo: {method} | MC: {mc} | MFCM_Rep: {nRep}\n')
    metrics_info = (f'Resultados do filtro:\nARI: {mean_ari}\nNMI: {mean_nmi}\nSilhoutte: {mean_silhouette}\nDB: {mean_db}\n')
    # parameters_info = (f'Parametros de distribuicao do dataset:\n{parameters}\n')

    atualizaTxt(f'logs/{dataName}.txt', data_info)
    atualizaTxt(f'logs/{dataName}.txt', metrics_info)
    # atualizaTxt(f'logs/{dataName}.txt', parameters_info)
    atualizaTxt(f'logs/{dataName}.txt', '#################################################################')

    # PLOT A SEGUIR:

    return (result, centers)


def plot_scatter_ieee(synthetic, data_ref):
    # Configuração do gráfico
    plt.figure(figsize=(8, 6))
    sns.set_style("darkgrid")  # Estilo semelhante ao IEEE
    
    # Scatter Plot com clusters definidos por data_ref
    scatter = sns.scatterplot(x=synthetic[:, 0], y=synthetic[:, 1], hue=data_ref, palette="deep", edgecolor="black")
    
    # Ajustar os rótulos da legenda para 1, 2, 3
    handles, labels = scatter.get_legend_handles_labels()
    labels = [str(int(float(label))+1) for label in labels]  # Converte de float para int e depois para string
    scatter.legend(handles, labels, title="Clusters")

    # Ajustes finais no gráfico
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Scatter Plot")
    plt.grid(True, linestyle="--", alpha=0.6)
    
    plt.show()
    

def plot_results(plot_info, ref, dataset_name, exec_time, U, dataset, dataset_antigo, datasetName):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # fig.subplots_adjust(bottom=0.25)

    # Define as posições do plot em variáveis
    ax_top_left = axes[0, 0]
    ax_top_right = axes[0, 1]
    ax_bottom = axes[1, 0]
    ax_info = axes[1, 1]

    # Plota resultados
    x_axis = dataset_antigo[:, plot_info[0]]
    y_axis = dataset_antigo[:, plot_info[1]]

    ax_top_left.scatter(x_axis, y_axis, c=ref, label='Referência')
    ax_top_right.scatter(x_axis, y_axis, c=plot_info[4], label=f'{dataset_name} - Sem Filtro')

    x_axis = dataset[:, 0]
    y_axis = dataset[:, 1]
    ax_bottom.scatter(x_axis, y_axis, c=plot_info[5], label=f'{dataset_name} - Com Filtro')

    # Adiciona títulos aos subplots
    ax_top_left.set_title('Referência', weight='bold')
    ax_top_right.set_title(f'{dataset_name} - Sem Filtro', weight='bold')
    ax_bottom.set_title(f'{dataset_name} - Com Filtro', weight='bold')

    # Remove o gráfico no canto inferior direito e adiciona métricas
    acc1 = calculate_accuracy(plot_info[4], ref, U, dataset_antigo)
    acc2 = calculate_accuracy(plot_info[5], ref, U, dataset)

    metrics_info1 = ("Resultado sem filtro:\nARI: {:.2f}\nNMI: {:.2f}\nSilhoutte: {:.2f}\nDB: {:.2f}\nTempo de Execucao: {:.2f}s".format(acc1[0], acc1[1], acc1[2], acc1[3], exec_time[0]))
    metrics_info2 = ("Resultado com filtro:\nARI: {:.2f}\nNMI: {:.2f}\nSilhoutte: {:.2f}\nDB: {:.2f}\nTempo de Execucao: {:.2f}s".format(acc2[0], acc2[1], acc2[2], acc2[3], exec_time[1]))

    metrics_txt1 = [acc1[0], acc1[1], acc1[2], acc1[3], exec_time[0], datasetName]
    metrics_txt2 = [acc2[0], acc2[1], acc2[2], acc2[3], exec_time[1], datasetName]

    for i in range(len(metrics_txt1) - 1):
        metrics_txt1[i] = round(metrics_txt1[i], 2)
        metrics_txt2[i] = round(metrics_txt2[i], 2)

    atualizaTxt(f'logs/{dataset_name}.txt', metrics_txt1)
    atualizaTxt(f'logs/{dataset_name}.txt', metrics_txt2)
    atualizaTxt(f'logs/{dataset_name}.txt', '')

    # Ajusta os espaçamentos entre os subplots
    ax_info.text(0, 0.75, metrics_info1, va='center', fontsize=11)
    ax_info.text(0, 0.25, metrics_info2, va='center', fontsize=11)

    ax_info.axis('off')

    plt.tight_layout()

    plt.show()

def atualizaTxt(nome, lista):
    arquivo = open(nome, 'a')
    for i in range(len(lista)):
        arquivo.write(str(lista[i]))
    arquivo.write('\n')
    arquivo.close()

if __name__ == "__main__":
    mc = 10
    nRep = 50
    indexData = 23
    numVar = 1

    methods = ['MFCM']
    for m in methods:
        result, centers = experiment(indexData, mc, nRep, m)