# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 13:09:43 2025

@author: Bruno Pimentel
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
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
    if "IMFCM" not in resultados:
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


dataset = '27'
methods = ['IMFCM', 'FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM_PSO']
metricas_desejadas = {"ARI", "FR"}
resultados = coletar_txt(dataset, methods, metricas_desejadas)
estatisticas = coletar_estatisticas_resultados(resultados)
p_valores_imfcm = teste_wilcoxon(resultados, metodo='IMFCM')
p_valores_imfcm_pso = teste_wilcoxon(resultados, metodo='IMFCM_PSO')
plot_nemenyi_test(resultados)