# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 13:09:43 2025

@author: Bruno Pimentel
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
#from autorank import autorank, plot_stats


def coletar_txt(dataset):
    base_dir = "results/" + dataset
    resultados = {}    
    
    for arquivo in os.listdir(base_dir):
        if arquivo.endswith(".txt"):
            algoritmo = os.path.splitext(arquivo)[0]  # Nome do arquivo é o nome do algoritmo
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

def teste_wilcoxon(resultados):
    if "IMFCM" not in resultados:
        raise ValueError("O algoritmo IMFCM não foi encontrado nos resultados.")
    
    df_imfcm = resultados["IMFCM"]
    metricas = df_imfcm.columns
    
    p_valores_metricas = {}
    
    for metrica in metricas:
        p_valores = {}
        referencia = df_imfcm[metrica]
        
        for algoritmo, df in resultados.items():
            if algoritmo != "IMFCM" and metrica in df.columns:
                stat, p = wilcoxon(referencia, df[metrica])
                p_valores[algoritmo] = p
        
        p_valores_metricas[metrica] = p_valores
    
    return p_valores_metricas


dataset = '29'
resultados = coletar_txt(dataset)
estatisticas = coletar_estatisticas_txt(dataset)
p_valores = teste_wilcoxon(resultados)