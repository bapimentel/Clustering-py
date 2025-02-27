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


def coletar_txt(dataset, methods):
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
                
                # Salva no dicionário
                resultados[algoritmo] = pd.DataFrame(valores, columns=metricas)
    
    return resultados

def coletar_estatisticas_txt(dataset):
    base_dir="results/"+dataset
#    print(base_dir)
    resultados = {}
    
    for arquivo in os.listdir(base_dir):
        if arquivo.endswith(".txt"):
            algoritmo = os.path.splitext(arquivo)[0]  # Nome do arquivo é o nome do algoritmo
            file_path = os.path.join(base_dir, arquivo)
            with open(file_path, "r") as f:
                linhas = f.readlines()
            
            # Extrai as métricas e os valores
            metricas = linhas[0].strip().split()
            valores = np.loadtxt(linhas[1:], delimiter="\t")
            
            # Calcula estatísticas
            estatisticas = {
                "Média": np.mean(valores, axis=0),
                "Desvio Padrão": np.std(valores, axis=0)
            }
            
            # Salva no dicionário
            resultados[algoritmo] = pd.DataFrame(estatisticas, index=metricas)
    
    return resultados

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


dataset = '32'
methods = ['IMFCM', 'FCM_D', 'FCM_S', 'GK', 'FCM', 'MFCM', 'FCM_MFCM', 'FCM_WD']
resultados = coletar_txt(dataset, methods)
estatisticas = coletar_estatisticas_txt(dataset)
p_valores = teste_wilcoxon(resultados)
plot_nemenyi_test(resultados)