# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 13:09:43 2025

@author: Bruno Pimentel
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, ranksums
from autorank import autorank, plot_stats
import matplotlib.pyplot as plt


def coletar_txt(dataset, methods, metricas_desejadas = {"ARI", "NMI", "FR"}):
    base_dir = "results/" + dataset
    resultados = {}    
    for arquivo in os.listdir(base_dir):
        if arquivo.endswith(".txt"):
            algoritmo = os.path.splitext(arquivo)[0]  # Nome do arquivo é o nome do algoritmo
            if algoritmo in methods:
                file_path = os.path.join(base_dir, arquivo)
                with open(file_path, "r") as f:
                    linhas = f.readlines()
                
                # Extrai as métricas e os valores
                metricas = linhas[0].strip().split()
                valores = np.loadtxt(file_path, delimiter="\t", skiprows=1)
                
                # Garante que valores seja bidimensional
                if valores.ndim == 1:
                    valores = valores.reshape(1, -1)
                
                # Filtra apenas as métricas desejadas
                colunas_filtradas = [m for m in metricas if m in metricas_desejadas]
                indices = [metricas.index(m) for m in colunas_filtradas]
                valores_filtrados = valores[:, indices]
                
                # Salva no dicionário
                resultados[algoritmo] = pd.DataFrame(valores_filtrados, columns=colunas_filtradas)
    
    return resultados

def coletar_estatisticas_resultados(resultados):
    estatisticas_resultados = {}
    
    for algoritmo, df in resultados.items():
        # Calcula estatísticas
        estatisticas = {
            "Média": df.mean(),
            "Desvio Padrão": df.std()
        }
        
        # Salva no dicionário
        estatisticas_resultados[algoritmo] = pd.DataFrame(estatisticas)
    
    return estatisticas_resultados

def teste_wilcoxon(resultados, metodo='IMFCM'):
    if metodo not in resultados:
        raise ValueError("O algoritmo IMFCM não foi encontrado nos resultados.")
    
    df_imfcm = resultados[metodo]
    metricas = df_imfcm.columns
    
    p_valores_metricas = {}
    
    for metrica in metricas:
        p_valores = {}
        referencia = df_imfcm[metrica]
        
        for algoritmo, df in resultados.items():
            if algoritmo != metodo and metrica in df.columns:
                stat, p = wilcoxon(referencia, df[metrica])
                p_valores[algoritmo] = p
        
        p_valores_metricas[metrica] = p_valores
    
    return p_valores_metricas


def holm(p_valores):
    """Ajuste de Holm para um dicionário {nome: p}; retorna {nome: p ajustado}."""
    nomes = sorted(p_valores, key=p_valores.get)
    k = len(nomes)
    ajustados, acumulado = {}, 0.0
    for i, nome in enumerate(nomes):
        acumulado = max(acumulado, min(1.0, (k - i) * p_valores[nome]))
        ajustados[nome] = acumulado
    return ajustados


def teste_wilcoxon_ranksum(resultados, metodo='IMFCM'):
    """
    Teste de Wilcoxon rank-sum bilateral do `metodo` contra cada outro algoritmo,
    por métrica, com ajuste de Holm sobre as comparações de cada métrica.
    As replicações de Monte Carlo não são pareadas entre algoritmos (GK consome
    o mesmo gerador usado na geração das amostras), por isso o teste é para
    amostras independentes.
    Retorna {métrica: {algoritmo: (p_holm, sinal)}}, com sinal +1 se `metodo`
    tem mediana maior, -1 se menor.
    """
    df_ref = resultados[metodo]
    saida = {}
    for metrica in df_ref.columns:
        p_brutos, sinais = {}, {}
        for algoritmo, df in resultados.items():
            if algoritmo == metodo or metrica not in df.columns:
                continue
            p_brutos[algoritmo] = ranksums(df_ref[metrica], df[metrica]).pvalue
            sinais[algoritmo] = int(np.sign(df_ref[metrica].median() - df[metrica].median()))
        p_holm = holm(p_brutos)
        saida[metrica] = {a: (p_holm[a], sinais[a]) for a in p_brutos}
    return saida


def carregar_resultados_m(dataset, method='IMFCM'):
    """
    Retorna um DataFrame com uma linha por valor de m (médias das métricas e de J).
    Usa os arquivos {method}_{m*10}.txt (um por m, com as execuções de MC) quando
    existem; caso contrário, lê o resumo {method}.txt (uma linha por m).
    """
    path = f"results/{dataset}_m"
    m_values = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]
    arquivos_m = [f"{path}/{method}_{int(round(m * 10))}.txt" for m in m_values]

    if all(os.path.exists(arquivo) for arquivo in arquivos_m):
        df = pd.DataFrame([pd.read_csv(arquivo, sep="\t").mean() for arquivo in arquivos_m])
    else:
        df = pd.read_csv(f"{path}/{method}.txt", sep="\t")

    df["m"] = m_values
    return df


def plot_analysis_J3(dataset, method='IMFCM'):
    """
    Analyzes and plots the objective function J and its second derivative with respect to m,
    highlighting the point two steps before the maximum value of the first derivative dJ/dm.

    Parameters:
        dataset (int or str): The dataset identifier used to locate the corresponding file.
        method (str): Algorithm whose results are plotted.
    """

    # Load data
    path = f"results/{dataset}_m"
    df = carregar_resultados_m(dataset, method)

    # Sort by m
    df_sorted = df.sort_values("m")

    # Compute first and second derivatives of J
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"].values, df_sorted["m"].values)
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"].values, df_sorted["m"].values)
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"].values, df_sorted["m"].values)

    # Find index of the maximum of the first derivative
    peak_derivative_index = df_sorted["d2J/dm2"].idxmax()
    peak_pos = df_sorted.index.get_loc(peak_derivative_index)

    # Get the index two positions before the max of dJ/dm
    if peak_pos >= 2:
        before_peak_index = df_sorted.index[peak_pos - 1]
        highlight_m = df_sorted.loc[before_peak_index, "m"]
        # highlight_d2 = df_sorted.loc[before_peak_index, "d2J/dm2"]
        highlight_d3 = df_sorted.loc[before_peak_index, "d3J/dm3"]
        m_text = f"$m = {highlight_m}$"
    else:
        highlight_m, highlight_d3, m_text = None, None, "No point available"

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot J
    ax1.plot(df_sorted["m"], df_sorted["J"], marker='o', color='blue', label='Objective function $J$')
    ax1.set_xlabel("Fuzzifier value $m$", fontsize=14)
    ax1.set_ylabel("Objective function $J$", color='blue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle='--', linewidth=0.5)

    # Plot second derivative on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(df_sorted["m"], df_sorted["d3J/dm3"], marker='s', color='purple', linestyle='-.', label='Second derivative $d^2J/dm^2$')
    ax2.set_ylabel("Second derivative $d^3J/dm^3$", color='purple', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='purple', labelsize=12)

    # Highlight point before the peak of first derivative
    if highlight_m is not None:
        ax2.axvline(highlight_m, color='green', linestyle=':', label=f'Highlight at $m = {highlight_m}$')
        ax2.scatter(highlight_m, highlight_d3, color='green', s=120, zorder=5)
        ax2.text(highlight_m + 0.1, highlight_d3, m_text, fontsize=14, color='green', va='bottom')

    # plt.title(f"Dataset {dataset} – $J$ and its second derivative\nHighlight two steps before max of $dJ/dm$", fontsize=16)
    fig.tight_layout()

    # Save the figure
    save_path = os.path.join(path, f"{method}_m_{dataset}.png")
    plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close(fig)




def plot_analysis_J_all(dataset, method='IMFCM'):

    # Load data
    path = f"results/{dataset}_m"
    df = carregar_resultados_m(dataset, method)

    # Ordenação e cálculo das derivadas
    df_sorted = df.sort_values("m")
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"].values, df_sorted["m"].values)
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"].values, df_sorted["m"].values)
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"].values, df_sorted["m"].values)
    
    # Identificação dos máximos das métricas
    max_ari_m = df_sorted.loc[df_sorted["ARI"].idxmax(), "m"]
    max_nmi_m = df_sorted.loc[df_sorted["NMI"].idxmax(), "m"]
    max_fr_m = df_sorted.loc[df_sorted["FR"].idxmax(), "m"]
    
    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Curva J
    line_j, = ax1.plot(df_sorted["m"], df_sorted["J"], marker='o', linestyle='-', color='blue', label='Objective function $J$')
    ax1.set_xlabel("Fuzzifier value $m$", fontsize=14)
    ax1.set_ylabel("Objective function $J$", color='blue', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='blue', labelsize=12)
    ax1.tick_params(axis='x', labelsize=12)
    ax1.grid(True, linestyle='--', linewidth=0.5)
    
    # Eixo secundário para derivadas
    ax2 = ax1.twinx()
    line_d1, = ax2.plot(df_sorted["m"], df_sorted["dJ/dm"], marker='x', linestyle='--', color='red', label='First derivative $dJ/dm$')
    line_d2, = ax2.plot(df_sorted["m"], df_sorted["d2J/dm2"], marker='s', linestyle='-.', color='purple', label='Second derivative $d^2J/dm^2$')
    line_d3, = ax2.plot(df_sorted["m"], df_sorted["d3J/dm3"], marker='^', linestyle='-', color='brown', label='Third derivative $d^3J/dm^3$')
    ax2.set_ylabel("Derivatives of $J$", color='black', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='black', labelsize=12)
    
    # Linhas verticais nos pontos máximos das métricas
    line_ari = ax1.axvline(max_ari_m, color='green', linestyle=':', label=f'Max ARI at $m={max_ari_m}$')
    line_nmi = ax1.axvline(max_nmi_m, color='orange', linestyle=':', label=f'Max NMI at $m={max_nmi_m}$')
    line_fr = ax1.axvline(max_fr_m, color='deepskyblue', linestyle=':', label=f'Max FR at $m={max_fr_m}$')
    
    # Legenda combinada
    lines = [line_j, line_d1, line_d2, line_d3, line_ari, line_nmi, line_fr]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=11)
    
    fig.tight_layout()
    
    # Save the figure
    save_path = os.path.join(path, f"{method}_m_all_{dataset}.png")
    plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close(fig)


def plot_metrics(dataset, method='IMFCM'):
    """
    Plots ARI, NMI, and FR for a given dataset as a function of the fuzzifier parameter m.

    Parameters:
        dataset (int or str): Identifier used to locate the dataset folder.
        method (str): Algorithm whose results are plotted.
    """

    # Load data
    df = carregar_resultados_m(dataset, method)

    # Create plot
    fig = plt.figure(figsize=(12, 6))
    plt.plot(df["m"], df["ARI"], marker='o', label="ARI", color='dodgerblue')
    plt.plot(df["m"], df["NMI"], marker='s', label="NMI", color='darkorange')
    plt.plot(df["m"], df["FR"], marker='^', label="FR", color='green', linestyle='--')

    plt.xlabel("Fuzzifier value $m$", fontsize=14)
    plt.ylabel("Metric value", fontsize=14)
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.legend(fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()

    # Save figure
    save_path = f"results/{dataset}_m/{method}_metrics_{dataset}.png"
    plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close(fig)



def consolidar_metrica(resultados, metrica):
    dados = {}
    for algoritmo, df in resultados.items():
        dados[algoritmo] = df[metrica].values
    return pd.DataFrame(dados)

def plot_nemenyi_test(resultados):
    metricas = set()
    for df in resultados.values():
        metricas.update(df.columns)

    for metrica in metricas:  
        df_metrica = consolidar_metrica(resultados, metrica)
        order = "descending"
        if metrica == 'Davies-Bouldin':
            order = 'ascending'
        result = autorank(df_metrica, alpha=0.05, verbose=False, order=order)
        plot_stats(result)
        plt.title(f"Teste de Nemenyi - {metrica}")
        plt.show()
        
def print_latex_tables_estatisticas(estatisticas, methods, dataset, resultados):
    # Função para formatar a média e o desvio padrão
    def format_mean(mean):
        return f"{mean:.4f}"
    
    def format_std(std):
        return f"({std:.4f})"
    
    # Verifica se todos os métodos estão presentes nos dados
    for method in methods:
        if method not in estatisticas:
            raise ValueError(f"O método {method} não foi encontrado nos dados de entrada.")
    
    # Extrai as métricas disponíveis (ex: ARI, FR, etc.)
    # Assumimos que todas as métricas estão presentes no primeiro método
    metricas = estatisticas[methods[0]].index.tolist()
    
    # Itera sobre cada métrica para gerar uma tabela
    for metrica in metricas:
        melhor_metodo = max(methods, key=lambda method: estatisticas[method].loc[metrica, 'Média'])
        p_valores = teste_wilcoxon(resultados, metodo=melhor_metodo)[metrica]
        #print(p_valores)
        significativo = all(p < 0.05 for p in p_valores.values())
        print(f"% Tabela para {metrica}")
        print("\\begin{adjustbox}{width=\\textwidth}")
        print("\\begin{tabular}{|l|" + "c|" * len(methods) + "}")
        print("\\hline")
        print("Dataset & " + " & ".join(methods) + " \\\\")
        print("\\hline")
        # Linha da média
        print(f"\\multirow{{2}}{{*}}{{{dataset}}} & " + " & ".join([("\\textbf{" + format_mean(estatisticas[method].loc[metrica, 'Média']) + "}" + ("*" if significativo else "")) if method == melhor_metodo else format_mean(estatisticas[method].loc[metrica, 'Média']) for method in methods]) + " \\\\")
        # Linha do desvio padrão
        print(" & " + " & ".join([format_std(estatisticas[method].loc[metrica, 'Desvio Padrão']) for method in methods]) + " \\\\")
        print("\\hline")
        print("\\end{tabular}")
        print("\\end{adjustbox}")
        print("\n")  # Espaço entre tabelas

def print_latex_tables_derivadas(dataset):
    # Load data
    path = f"results/{dataset}_m/IMFCM.txt"
    df = pd.read_csv(path, sep="\t")

    # Define m values
    m_values = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]
    df["m"] = m_values

    df_sorted = df.sort_values("m").copy()
    df_sorted["dJ/dm"] = np.gradient(df_sorted["J"], df_sorted["m"])
    df_sorted["d2J/dm2"] = np.gradient(df_sorted["dJ/dm"], df_sorted["m"])
    df_sorted["d3J/dm3"] = np.gradient(df_sorted["d2J/dm2"], df_sorted["m"])

    def extract_peak_index(values):
        for i in range(1, len(values) - 1):
            if values[i] > values[i - 1] and values[i] > values[i + 1]:
                return i
        return None

    # Picos das derivadas
    peak_dj = df_sorted.iloc[extract_peak_index(df_sorted["dJ/dm"].values)]["m"]
    peak_d2j = df_sorted.iloc[extract_peak_index(df_sorted["d2J/dm2"].values)]["m"]
    peak_d3j = df_sorted.iloc[extract_peak_index(df_sorted["d3J/dm3"].values)]["m"]

    # Cabeçalhos comuns
    m_targets = {
        "m = 2.0": 2.0,
        "m = 1.7": 1.7,
        "\\shortstack{1st peak $dJ/dm$}": peak_dj,
        "\\shortstack{1st peak $d^2J/dm^2$}": peak_d2j,
        "\\shortstack{1st peak $d^3J/dm^3$}": peak_d3j,
    }

    def format_val(val): return f"{val:.4f}"

    for metric in ["ARI", "NMI", "FR"]:
        # print(f"% Tabela para {metric}")
        # print("\\begin{adjustbox}{width=\\textwidth}")
        # print("\\begin{tabular}{|l|" + "c|" * len(m_targets) + "}")
        # print("\\hline")
        # print("Dataset & " + " & ".join(m_targets.keys()) + " \\\\")
        # print("\\hline")

        values_line = f"\\multirow{{2}}{{*}}{{{dataset}}} & "
        stds_line = " & "

        for label, m_val in m_targets.items():
            if m_val in df_sorted["m"].values:
                row = df_sorted[df_sorted["m"] == m_val]
                values_line += f"{format_val(row[metric].values[0])} & "
                stds_line += f"(0.0000) & "
            else:
                values_line += "- & "
                stds_line += "- & "

        print(values_line.rstrip("& ") + " \\\\")
        print(stds_line.rstrip("& ") + " \\\\")
        print("\\hline")
        # print("\\end{tabular}")
        # print("\\end{adjustbox}")
        # print("\n")






dataset = '39'
# methods = ['GK', 'FCM', 'FCM_D', 'FCM_S', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM']
methods = ['FCM_D', 'FCM_PFCV', 'GK', 'FCM', 'MFCM', 'FCM_WD', 'FCM_Mahalanobis', 'FCM_CM', 'FCM_SM', 'FCM_MahalanobisFisher']
metricas_desejadas = {"ARI", "NMI", "FR"}
# resultados = coletar_txt(dataset, methods, metricas_desejadas)
# estatisticas = coletar_estatisticas_resultados(resultados)
# p_valores_imfcm = teste_wilcoxon(resultados, metodo='FCM_MahalanobisFisher')
# p_valores_imfcm_pso = teste_wilcoxon(resultados, metodo='IMFCM_PSO2')
# plot_analysis_J_all(dataset)
# plot_metrics(dataset)
# plot_nemenyi_test(resultados)
# print_latex_tables_estatisticas(estatisticas, methods, dataset, resultados)
# print_latex_tables_derivadas(dataset)

# Figuras do IMFCM2 em função de m (results/{id}_m/IMFCM2_{m*10}.txt)
if __name__ == "__main__":
    for dataset in ['32', '37', '38', '36', '30', '31', '27', '29', '34', '35']:
        plot_metrics(dataset, method='IMFCM2')
        plot_analysis_J3(dataset, method='IMFCM2')
        plot_analysis_J_all(dataset, method='IMFCM2')