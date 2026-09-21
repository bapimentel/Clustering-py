import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from metrics import FR_Index
from sklearn.metrics import davies_bouldin_score, silhouette_score, normalized_mutual_info_score
from sklearn.metrics.cluster import adjusted_rand_score
import random
import time
import os
import argparse
from itertools import combinations


from datasets import selectDataset
from methods.FCM import FCM
from methods.MFCM import MFCM
from methods.FCM_D import FCM_D
from methods.FCM_S import FCM_S
from methods.FCM_WD import FCM_WD
from methods.IMFCM import IMFCM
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

def execute(nRep, dataset, centersAll, exec_time, method, parM=2):
    Jmin = 2147483647    # int_max do R
    # bestL = 0            # melhor valor de L_resp
    # bestM = 0            # melhor valor de M_resp
    # best_centers = 0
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
        # L_resp = resp[1]
        # M_resp = resp[2]

        if (Jmin > J):
            Jmin = J
            best_resp = resp
            if method=='IMFCM':
                indices = resp[5]
            if method=='IMFCM_PSO':
                bestPar = resp[6]
            # Jmin = J
            # bestL = L_resp
            # bestM = M_resp
            # best_centers = centers

        # exec_time += resp[4]
    # print(Jmin)

    dict = {'Jmin': best_resp[0], 'bestL': best_resp[1], 'bestM': best_resp[2], 'exec_time': best_resp[4], 'indices': indices, 'bestPar':bestPar}
    # Retorna os centers de todas as iterações para o KMeans (mudar para criar uma nova lista exclusiva para o KMeans)

    return dict


def calculate_accuracy(L, ref, U, dataset, ):
    ari = adjusted_rand_score(L, ref)
    nmi = normalized_mutual_info_score(ref, L)
    # print(U)
    silhouette = silhouette_score(dataset, L)
    db = davies_bouldin_score(dataset, L)
    fr = FR_Index(U, ref)

    return [ari, nmi, silhouette, db, fr]

def experiment(indexData, mc, nRep, method, temPCA=False, show_plot=False):

    exec_time = 0
    # centers = 0

    ari_scores = []
    nmi_scores = []
    silhouette_scores = []
    db_scores = []
    fr_scores = []
    J_scores = []
    m_scores = []
    
    results_list = []

    for i in range(mc):
        # np.random.seed(i + int(time.time()))
        # random.seed(i + int(time.time()))

        synthetic = selectDataset(indexData, temPCA)
        dataset = synthetic[0]
        ref = synthetic[1]
        nClusters = synthetic[2]
        dataName = synthetic[3]
        # parameters = synthetic[4]

        if i == 0:
            print('----------------------------------------------------')
            print(f'Dataset escolhido: {dataName}')
            print(f'Metodo: {method}')
            if show_plot:
                plot_scatter(dataset, ref)
        

        centersMC = np.zeros((nRep, nClusters))

        for c in range(nRep):
            centersMC[c] = random.sample(range(1, len(dataset)), nClusters)

        result = execute(nRep, dataset, centersMC, exec_time, method)
        # centers = result['best_centers']
        exec_time += result['exec_time']

        L = result['bestL']
        U = result['bestM']
        

        metrics = calculate_accuracy(L, ref, U, dataset)
        metrics = metrics + [result['Jmin']] + [result['bestPar']]
        
        # print(metrics[0])

        ari_scores.append(metrics[0])
        nmi_scores.append(metrics[1])
        silhouette_scores.append(metrics[2])
        db_scores.append(metrics[3])
        fr_scores.append(metrics[4])
        J_scores.append(result['Jmin'])
        m_scores.append(result['bestPar'])
        
        results_list.append(metrics)        

        print(f'MC: {i+1}/{mc}')
        
        print(metrics[0], metrics[1], metrics[4])

    #print(f'Labels previstos: {filtered_result}\nLabels reais: {ref}')
    
    if method=='IMFCM' and mc==1: print(result['indices'])
    
    save_metrics_to_file(indexData, method, results_list)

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
    mean_J = np.mean(J_scores)
    sd_J = np.std(J_scores)
    mean_m = np.mean(m_scores)
    sd_m = np.std(m_scores)

    print(f'Média ARI: {mean_ari} ({sd_ari})')
    print(f'Média NMI: {mean_nmi} ({sd_nmi})')
    print(f'Média Silhouette: {mean_silhouette} ({sd_silhouette})')
    print(f'Média Davies-Bouldin: {mean_db} ({sd_db})')
    print(f'Média FR: {mean_fr} ({sd_fr})')
    print(f'Média J: {mean_J} ({sd_J})')
    print(f'Média par: {mean_m} ({sd_m})')


    return result


def experiment_parM(indexData, mc, nRep, method, list_m):

    exec_time = 0
    # centers = 0
    
    results_list_m = []
    
    for m in list_m:
        
        print('----------------------------------------------------')
        print(f'parM={m}')

        ari_scores = []
        nmi_scores = []
        silhouette_scores = []
        db_scores = []
        fr_scores = []      
        J_scores = []
        results_list = []
    
        for i in range(mc):
            # np.random.seed(i + int(time.time()))
            # random.seed(i + int(time.time()))
    
            synthetic = selectDataset(indexData)
            dataset = synthetic[0]
            ref = synthetic[1]
            nClusters = synthetic[2]
            dataName = synthetic[3]
            # parameters = synthetic[4]
    
            if i == 0:
                print(f'Dataset escolhido: {dataName}')
                print(f'Metodo: {method}')
                # plot_scatter(dataset, ref)
            
    
            centersMC = np.zeros((nRep, nClusters))
    
            for c in range(nRep):
                centersMC[c] = random.sample(range(1, len(dataset)), nClusters)
    
            result = execute(nRep, dataset, centersMC, exec_time, method, m)
            # centers = result['best_centers']
            exec_time += result['exec_time']
    
            L = result['bestL']
            U = result['bestM']
    
            metrics = calculate_accuracy(L, ref, U, dataset)
            metrics = metrics + [result['Jmin']]
            
            # print(metrics[0])
    
            ari_scores.append(metrics[0])
            nmi_scores.append(metrics[1])
            silhouette_scores.append(metrics[2])
            db_scores.append(metrics[3])
            fr_scores.append(metrics[4])
            J_scores.append(result['Jmin'])
            
            results_list.append(metrics)        
    
            print(f'MC: {i+1}/{mc}')       
    
        mean_ari = np.mean(ari_scores)
        # sd_ari = np.std(ari_scores)
        mean_nmi = np.mean(nmi_scores)
        # sd_nmi = np.std(nmi_scores)
        mean_silhouette = np.mean(silhouette_scores)
        # sd_silhouette = np.std((silhouette_scores))
        mean_db = np.mean(db_scores)
        # sd_db = np.std(db_scores)
        mean_fr = np.mean(fr_scores)
        # sd_fr = np.std(fr_scores)
        mean_J = np.mean(J_scores)
        # sd_J = np.std(J_scores)
        
        results_list_m.append([mean_ari, mean_nmi, mean_silhouette, mean_db, mean_fr, mean_J])
    
    save_metrics_to_file(str(indexData)+'_m', method, results_list_m)

    return result


def plot_scatter(synthetic, data_ref):
    sns.set_style("darkgrid")  # Aplica estilo consistente
    feature_names = [f"Variable {i+1}" for i in range(synthetic.shape[1])]
    num_features = synthetic.shape[1]
    
    unique_labels = np.unique(data_ref)
    palette = sns.color_palette("deep", n_colors=len(unique_labels))
    color_mapping = {label: palette[i] for i, label in enumerate(unique_labels)}
    colors = [color_mapping[label] for label in data_ref]
    
    fig = plt.figure(figsize=(10, 8))
    
    if num_features == 3:
        # Criar subplot com 3D e 2D scatter plots
        ax3d = fig.add_subplot(221, projection='3d')
        scatter_3d = ax3d.scatter(
            synthetic[:, 0], synthetic[:, 1], synthetic[:, 2], 
            c=colors, edgecolor="black"
        )
        ax3d.set_xlabel(feature_names[0])
        ax3d.set_ylabel(feature_names[1])
        ax3d.set_zlabel(feature_names[2])
        # ax3d.set_title("3D Scatter Plot")
        
        # Gera todas as combinações possíveis de pares de variáveis para 2D
        pairs = list(combinations(range(num_features), 2))
        for idx, (x_idx, y_idx) in enumerate(pairs):
            ax = fig.add_subplot(2, 2, idx + 2)
            scatter = sns.scatterplot(
                x=synthetic[:, x_idx], 
                y=synthetic[:, y_idx], 
                hue=data_ref, 
                palette=color_mapping, 
                edgecolor="black",
                ax=ax
            )
            
            handles, labels = scatter.get_legend_handles_labels()
            if labels:
                labels = [str(int(float(label)) + 1) for label in labels]
                ax.legend(handles, labels, title="Classes")
            
            ax.set_xlabel(feature_names[x_idx])
            ax.set_ylabel(feature_names[y_idx])
            # ax.set_title(f"Scatter Plot: {feature_names[x_idx]} vs {feature_names[y_idx]}")
            ax.grid(True, linestyle="--", alpha=0.6)
        
        plt.tight_layout()
        plt.show()
        return
    
    # Gera todas as combinações possíveis de pares de variáveis para 2D apenas
    pairs = list(combinations(range(num_features), 2))
    num_plots = len(pairs)
    cols = min(3, num_plots)  # Máximo de 3 colunas por linha
    rows = -(-num_plots // cols)  # Cálculo para ajustar as linhas (arredondando para cima)
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
    axes = np.array(axes).flatten()  # Garante que podemos iterar mesmo com 1 linha apenas

    sns.set_style("darkgrid")
    
    for idx, (x_idx, y_idx) in enumerate(pairs):
        ax = axes[idx]
        scatter = sns.scatterplot(
            x=synthetic[:, x_idx], 
            y=synthetic[:, y_idx], 
            hue=data_ref, 
            palette=color_mapping, 
            edgecolor="black",
            ax=ax
        )

        handles, labels = scatter.get_legend_handles_labels()
        if labels:
            labels = [str(int(float(label)) + 1) for label in labels]
            ax.legend(handles, labels, title="Classes")

        ax.set_xlabel(feature_names[x_idx])
        ax.set_ylabel(feature_names[y_idx])
        # ax.set_title(f"Scatter Plot: {feature_names[x_idx]} vs {feature_names[y_idx]}")
        ax.grid(True, linestyle="--", alpha=0.6)

    for ax in axes[num_plots:]:
        ax.remove()
    
    plt.tight_layout()
    plt.show()

    
def save_metrics_to_file(indexData, method, results_list):
    filename = f"results/{indexData}/{method}.txt"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        f.write("ARI\tNMI\tSilhouette\tDavies-Bouldin\tFR\tJ\tm\n")
        for metrics in results_list:
            f.write("\t".join(map(str, metrics)) + "\n")
    print(f"Métricas salvas em {filename}")

if __name__ == "__main__":
    AVAILABLE_METHODS = [
        'FCM_D', 'FCM_S', 'FCM_PFCV', 'GG', 'GK', 'FCM',
        'MFCM', 'FCM_WD', 'FCM_Mahalanobis', 'FCM_CM',
        'FCM_SM', 'FCM_MahalanobisFisher'
    ]

    parser = argparse.ArgumentParser(
        description="Executa um metodo de clustering em um processo independente."
    )
    parser.add_argument("--method", required=True, choices=AVAILABLE_METHODS)
    parser.add_argument("--dataset", type=int, default=39)
    parser.add_argument("--mc", type=int, default=100)
    parser.add_argument("--nrep", type=int, default=100)
    parser.add_argument("--no-pca", action="store_true")
    parser.add_argument("--plot", action="store_true")

    args = parser.parse_args()

    method = args.method
    indexData = args.dataset
    mc = args.mc
    nRep = args.nrep
    temPCA = not args.no_pca

    np.random.seed(SEED)
    random.seed(SEED)

    print("=" * 60)
    print(f"Metodo:   {method}")
    print(f"Dataset:  {indexData}")
    print(f"MC:       {mc}")
    print(f"nRep:     {nRep}")
    print(f"PCA:      {temPCA}")
    print("=" * 60)

    inicio = time.time()

    experiment(
        indexData,
        mc,
        nRep,
        method,
        temPCA=temPCA,
        show_plot=args.plot
    )

    fim = time.time()
    print("=" * 60)
    print(f"Metodo concluido: {method}")
    print(f"Tempo total: {fim - inicio:.1f} s")
    print("=" * 60)
