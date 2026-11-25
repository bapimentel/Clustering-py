# Clustering-py

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Guia](https://img.shields.io/badge/guia-clustering%20passo%20a%20passo-2a78d6.svg)](#guia-clustering-passo-a-passo)
[![Ferramentas interativas](https://img.shields.io/badge/ferramentas-interativas-1baf7a.svg)](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD)

<table>
<tr>
<td width="42%" align="center">
<a href="https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fcm"><img src="guide/figures/anim_fcm_toy.gif" alt="FCM iteração a iteração" width="100%"></a>
</td>
<td>
<h3>📘 Quer aprender clustering do zero?</h3>
<p>Este repositório traz um <b>guia passo a passo, em português</b>, que começa na pergunta "por que agrupar dados?" e chega ao K-means, ao Fuzzy C-Means (FCM), ao Gustafson-Kessel (GK) e ao Multivariate Fuzzy C-Means (MFCM). Cada fórmula vem com um exemplo que dá para fazer com lápis e papel, e <b>nove ferramentas interativas</b> deixam você arrastar pontos, mexer no fuzzificador e ver cada iteração acontecer no navegador.</p>
<p><b><a href="#guia-clustering-passo-a-passo">▶ Começar o guia</a></b> &nbsp;·&nbsp; <b><a href="https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD">Abrir as ferramentas interativas</a></b></p>
<p><sub>As ferramentas abrem no claude.ai. Se o link pedir acesso, baixe <a href="docs/index.html">docs/index.html</a> e abra o arquivo no navegador: a mesma página funciona sem internet.</sub></p>
</td>
</tr>
</table>

**Clustering-py** é um framework modular em Python para executar, avaliar e analisar algoritmos de agrupamento, com foco em métodos de agrupamento fuzzy. O projeto permite ajustar parâmetros, registrar métricas e montar experimentos reproduzíveis com conjuntos de dados sintéticos e reais.

---

## 📌 Sumário

**Parte I: o framework**

- [Visão geral](#-visão-geral)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Instalação](#️-instalação)
- [Uso](#-uso)
- [Experimentos](#-experimentos)
- [Métodos implementados](#-métodos-de-agrupamento-implementados)
- [Conjuntos de dados](#-carregador-de-dados-datasetspy)
- [Resultados](#-resultados)
- [Análise estatística e visualização](#-análise-estatística-e-visualização)
- [Como citar](#-como-citar)
- [Como contribuir](#-como-contribuir)
- [Licença](#-licença)

**Parte II: [guia de clustering passo a passo](#guia-clustering-passo-a-passo)**

- [Como ler este guia](#como-ler-este-guia)
- [1. Por que agrupar dados?](#1-por-que-agrupar-dados)
- [2. O processo de agrupamento em seis etapas](#2-o-processo-de-agrupamento-em-seis-etapas)
- [3. Agrupamento rígido: K-means](#3-agrupamento-rígido-k-means)
- [4. A ponte entre o rígido e o fuzzy](#4-a-ponte-entre-o-rígido-e-o-fuzzy)
- [5. Fuzzy C-Means (FCM)](#5-fuzzy-c-means-fcm)
- [6. Gustafson-Kessel (GK)](#6-gustafson-kessel-gk)
- [7. Multivariate Fuzzy C-Means (MFCM)](#7-multivariate-fuzzy-c-means-mfcm)
- [8. Comparando as pertinências de FCM, GK e MFCM](#8-comparando-as-pertinências-de-fcm-gk-e-mfcm)
- [9. Dados reais](#9-dados-reais)
- [10. Das fórmulas ao código](#10-das-fórmulas-ao-código)
- [Tabela-resumo](#tabela-resumo)
- [Referências do guia](#referências-do-guia)

---

# Parte I: o framework

## 🧠 Visão geral

O `Clustering-py` oferece um ambiente experimental flexível para tarefas de agrupamento. Com ele é possível:

- aplicar diferentes métodos de agrupamento fuzzy (por exemplo, IMFCM e variantes do FCM);
- ajustar parâmetros dos algoritmos, como o fuzzificador $m$;
- fazer simulações de Monte Carlo para obter resultados estatísticos robustos;
- registrar e analisar métricas de qualidade do agrupamento;
- comparar métodos em vários conjuntos de dados.

---

## 📁 Estrutura do projeto

```
├── applications/     # Aplicações a dados reais (câncer de mama, ECG, tireoide)
├── datasets/         # Arquivos dos conjuntos de dados reais e sintéticos
├── docs/             # Ferramentas interativas do guia (página web única, docs/index.html)
├── guide/            # Figuras, animações, código e números do guia
├── IMFCM/            # Subprojeto do método IMFCM (tem README próprio)
├── methods/          # Implementações dos algoritmos de agrupamento
├── results/          # Resultados dos experimentos com dados sintéticos
├── results_real/     # Resultados dos experimentos com dados reais
├── datasets.py       # Carregador dos conjuntos de dados (selectDataset)
├── experiment.py     # Pipeline experimental principal
├── experiment*_parallel.py, experiment2.py   # Variantes paralelas e de lote do pipeline
├── metrics.py        # Índice de Rand fuzzy (FR_Index); ARI, NMI e Silhouette vêm do scikit-learn
├── stistics.py       # Análise estatística, testes de hipótese e gráficos
└── requirements.txt  # Dependências
```

---

## ⚙️ Instalação

```bash
git clone https://github.com/bapimentel/Clustering-py.git
cd Clustering-py
pip install -r requirements.txt
```

---

## 🚀 Uso

Há duas formas de rodar os experimentos.

### 1. Com o fuzzificador fixo no valor padrão (m = 2.0)

Use a função `experiment()` para comparações padrão:

```python
from experiment import experiment

mc = 100         # simulações de Monte Carlo
nRep = 100       # repetições por configuração
indexData = 38   # identificador do conjunto de dados
methods = ['IMFCM']

for m in methods:
    experiment(indexData, mc, nRep, m)
```

### 2. Variando o fuzzificador

Use `experiment_parM()` para testar vários valores de m:

```python
from experiment import experiment_parM

mc = 100
nRep = 100
indexData = 38
methods = ['IMFCM']
m_values = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]

for m in methods:
    experiment_parM(indexData, mc, nRep, m, m_values)
```

As duas formas salvam os resultados na pasta `results/`, onde podem ser analisados com `stistics.py`.

```python
from experiment import experiment_parM
experiment_parM(indexData=32, mc=100, nRep=100, method='IMFCM', list_m=[1.1, 1.3, 1.5, 2, 3, 5])
```

---

## 🧪 Experimentos

As funções `experiment()` e `execute()` definem como os métodos de agrupamento são testados de forma reproduzível, com simulações de Monte Carlo e inicializações aleatórias dos centros dos grupos.

### 🧬 Como funcionam os experimentos

Cada experimento executa vários agrupamentos independentes e registra métricas de avaliação para medir o desempenho do algoritmo.

### 🔁 Função `experiment(indexData, mc, nRep, method)`

- **`indexData`**: identificador do conjunto de dados.
- **`mc`**: número de simulações de Monte Carlo (laço externo).
- **`nRep`**: número de repetições por simulação (laço interno).
- **`method`**: método de agrupamento avaliado (por exemplo, `IMFCM`, `FCM_D`).

Em cada repetição de Monte Carlo:

1. um **conjunto de dados sintético** é selecionado;
2. são criadas **`nRep` inicializações aleatórias** dos centros dos grupos;
3. o algoritmo é chamado várias vezes com esses centros, por meio da função `execute()`;
4. o melhor resultado (com o menor valor da função objetivo $J$) é escolhido;
5. as métricas de avaliação são calculadas:
    - ARI (Adjusted Rand Index);
    - NMI (Normalized Mutual Information);
    - Silhouette;
    - índice de Davies-Bouldin;
    - índice FR (índice de Rand fuzzy);
6. o processo se repete `mc` vezes, e o script calcula **média e desvio padrão** de todas as rodadas.

### ⚙️ Função `execute(nRep, dataset, centersAll, exec_time, method, parM=2)`

Esta função cuida das **repetições dentro de uma rodada de Monte Carlo**:

- executa o método escolhido `nRep` vezes, cada uma com uma inicialização aleatória diferente;
- entre todas as repetições, escolhe a configuração com o **menor valor da função objetivo $J$**;
- devolve os melhores rótulos, a matriz de pertinência, o tempo de execução e outros metadados.

### 🎯 Métricas registradas em cada rodada

- `ARI`, `NMI`, `FR`;
- Silhouette e índice de Davies-Bouldin;
- valor da função objetivo $J$;
- valor do fuzzificador $m$ usado (importante sobretudo em `experiment_parM()`).

### 📝 Saída

Ao final de cada experimento:

- as métricas de todas as simulações de Monte Carlo são **agregadas**;
- o script imprime **média e desvio padrão** de cada métrica;
- opcionalmente, as métricas podem ser salvas ou analisadas com `stistics.py`.

💡 Você pode rodar o experimento com o valor padrão `m=2.0` ou testar vários valores de `m` com `experiment_parM()`. Veja exemplos em [Uso](#-uso).

---

## 🧠 Métodos de agrupamento implementados

| Método | Descrição |
|------------------|--------------------------------------------------------------------------------------------------------------------------|
| `KMeans` | Algoritmo K-means padrão (referência de agrupamento rígido). MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1, 281–297. [[Link]](https://projecteuclid.org/euclid.bsmsp/1200512992) |
| `GK` | Algoritmo de Gustafson e Kessel. Gustafson, D. E., & Kessel, W. C. (1979). *Fuzzy clustering with a fuzzy covariance matrix*. IEEE Conference on Decision and Control. [[Link]](https://ieeexplore.ieee.org/abstract/document/4046215) |
| `FCM` | Algoritmo Fuzzy C-Means. Bezdek, J. C., Ehrlich, R., & Full, W. (1984). *FCM: The fuzzy c-means clustering algorithm*. Computers & Geosciences, 10(2–3), 191–203. [[Link]](https://doi.org/10.1016/0098-3004(84)90020-7) |
| `FCM_D` | FCM com distância ponderada por grupo e por variável. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004) |
| `FCM_S` | FCM com distância ponderada por variável. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004) |
| `MFCM` | Multivariate Fuzzy C-Means. Pimentel, B. A., & de Souza, R. M. C. R. (2013). *A multivariate fuzzy c-means method*. *Applied Soft Computing*, 13(4), 1592–1607. [[Link]](https://doi.org/10.1016/j.asoc.2012.12.024) |
| `FCM_WD` | FCM com distância e pertinência ponderadas. Pimentel, B. A., de Amorim Silva, R., & Costa, J. C. S. (2022). *Fuzzy C-means clustering algorithms with weighted membership and distance*. *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*, 30(4), 567–594. [[Link]](https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143) |
| `FCM_MFCM` | Algoritmo híbrido com FCM e MFCM. Pimentel, B. A., & Costa, J. C. S. (2022). *A hybrid algorithm for fuzzy clustering based on global and local membership degree*. In *2022 International Joint Conference on Neural Networks (IJCNN)* (pp. 1–8). IEEE. [[Link]](https://ieeexplore.ieee.org/document/9892394) |
| `IMFCM` | MFCM integrado. Em preparação. |

---

## 📂 Carregador de dados (`datasets.py`)

O módulo `datasets.py` seleciona e carrega os conjuntos de dados reais e sintéticos usados nos experimentos.

### 🔍 Função `selectDataset(id)`

Carrega um conjunto de dados a partir de um identificador numérico e devolve uma lista com:

- `X`: os dados sem rótulos, como array do NumPy;
- `y`: os rótulos de referência (classes verdadeiras);
- `nClusters`: o número esperado de grupos;
- `name`: o nome ou a descrição do conjunto;
- *(opcional)* `params`: nos conjuntos sintéticos, os parâmetros usados para gerar os dados.

### 📚 Categorias de dados

- **Dados reais** (IDs 4 a 22; nem todos os números estão em uso): obtidos da UCI, do OpenML ou de repositórios específicos. Exemplos: Iris (16), Wine (14), Sonar (11), Heart (4) e outros.
- **Dados sintéticos** (IDs 23 a 46): gerados por programa, com estrutura conhecida, como:
    - misturas gaussianas (2D e 3D);
    - distribuições Beta, Arcoseno e Gumbel;
    - arranjos exponenciais, esféricos e elípticos;
    - sobreposição entre classes e variância controladas.

### 🛠️ Normalização

- `normalize()`: aplica a normalização z-score em cada coluna;
- `normalize2()`: aplica a normalização min-max em cada coluna.

> Essas funções não são aplicadas por padrão, mas podem ser ativadas descomentando as linhas correspondentes dentro de `selectDataset()`.

### 🧪 Exemplo

```python
from datasets import selectDataset

X, y, n_clusters, name = selectDataset(14)[:4]
print(f"Carregado {name} com {n_clusters} grupos e formato {X.shape}")
```

Com essa organização é fácil incluir novos conjuntos de dados ou simular distribuições para testar os algoritmos de forma controlada.

---

## 📈 Resultados

A pasta `results/` guarda as saídas de cada experimento, organizadas pelo identificador do conjunto de dados e pelo tipo de experimento.

### 📂 Estrutura da pasta

```
results/
├── 31/              # Experimento padrão do conjunto 31
├── 31_m/            # Experimento com variação de m no conjunto 31
├── 32/
├── 32_m/
├── ...
├── PSO2/            # Resultados com o método IMFCM_PSO2
├── Normalizado/     # Dados normalizados ou resultados pré-processados
├── 27.png           # Visualização de um conjunto sintético
├── 28.png
...
```

---

## 📊 Análise estatística e visualização

### 📊 Como usar o `stistics.py`

O script `stistics.py` analisa e visualiza os resultados produzidos pelos experimentos. Com ele você calcula estatísticas, faz testes de hipótese, gera gráficos e imprime tabelas em LaTeX para publicação.

#### Exemplo de uso

```python
from stistics import *

# Conjunto de dados e algoritmos
dataset = '32'
methods = ['GK', 'FCM', 'FCM_D', 'FCM_S', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM']
metricas_desejadas = {"ARI", "NMI", "FR"}

# Coleta as métricas dos arquivos de resultado
resultados = coletar_txt(dataset, methods, metricas_desejadas)

# Média e desvio padrão
estatisticas = coletar_estatisticas_resultados(resultados)

# Teste de Wilcoxon comparando o IMFCM com os outros métodos
p_valores_imfcm = teste_wilcoxon(resultados, metodo='IMFCM')

# (Opcional) Compara também o IMFCM_PSO2
p_valores_imfcm_pso = teste_wilcoxon(resultados, metodo='IMFCM_PSO2')

# Gráfico da função objetivo J e de suas derivadas
plot_analysis_J_all(dataset)

# ARI, NMI e FR para diferentes valores de m
plot_metrics(dataset)

# Teste de Nemenyi (diferença crítica)
plot_nemenyi_test(resultados)

# Tabelas em LaTeX com média e desvio padrão
print_latex_tables_estatisticas(estatisticas, methods, dataset, resultados)
```

Os gráficos e resumos são salvos na pasta `results/` ou exibidos durante a execução. Você pode trocar o conjunto de dados e as métricas conforme a necessidade.

O `stistics.py` oferece uma avaliação estatística completa dos resultados guardados em `results/`:

- **agregação** dos arquivos `.txt` por método e métrica;
- **estatísticas descritivas** (média e desvio padrão);
- **teste de postos sinalizados de Wilcoxon** para comparações par a par;
- **gráficos de sensibilidade** de ARI, NMI e FR ao fuzzificador $m$;
- **visualização da função objetivo $J(m)$** e de suas derivadas;
- **testes de Nemenyi e gráficos de diferença crítica** com o `autorank`;
- **gerador de tabelas em LaTeX** para relatórios estatísticos prontos para publicação.

---

## 📚 Como citar

Pimentel, B. A. (2025). *Clustering-py: A Python toolkit for clustering* [Computer software]. GitHub. Disponível em: [https://github.com/bapimentel/Clustering-py](https://github.com/bapimentel/Clustering-py) (acesso em 13 de setembro de 2025).

---

## 🤝 Como contribuir

Faça um fork, crie um branch, faça o commit e abra um pull request!

---

## 📄 Licença

Este projeto é distribuído sob a licença MIT.

---

# Guia: clustering passo a passo

Este guia explica agrupamento (clustering) desde o começo, para leitores de qualquer formação. Ele parte da pergunta "por que agrupar dados?", faz o K-means à mão e depois transforma o K-means, uma pequena mudança por vez, em três métodos fuzzy: Fuzzy C-Means (FCM), Gustafson-Kessel (GK) e Multivariate Fuzzy C-Means (MFCM). Cada fórmula vem com um exemplo pequeno que você confere com lápis e papel.

Basta a aritmética da escola: somar, multiplicar, dividir e elevar ao quadrado. A estrutura segue a aula *Ciência de Dados: Aprendizado Não-supervisionado* (B. Pimentel).

> [!TIP]
> **Aprenda mexendo.** O guia tem [nove ferramentas interativas](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD) que rodam no navegador, sem instalar nada. Nelas você arrasta clientes, muda o fuzzificador, avança as iterações e vê as pertinências mudarem na hora. Cada parte do texto aponta a ferramenta correspondente num quadro como este. A página fica no claude.ai. Se o link pedir acesso, baixe o arquivo [`docs/index.html`](docs/index.html) do repositório e abra-o no navegador: é a mesma página e funciona sem internet.

| | Ferramenta | O que você faz | Parte |
| --- | --- | --- | --- |
| 1 | [Distância e normalização](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#distancia) | troca a escala das variáveis e vê quem fica mais perto de quem | 2 |
| 2 | [K-means passo a passo](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#kmeans) | escolhe o início, avança alocação e atualização, arrasta clientes | 3 |
| 3 | [Do rígido ao fuzzy](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fuzzy) | arrasta um cliente novo e muda o fuzzificador $m$ | 4 |
| 4 | [FCM iteração a iteração](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fcm) | acompanha as pizzas de pertinência e o critério $J$ até parar | 5 |
| 5 | [GK: a distância que se adapta](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#gk) | estica e gira um grupo e compara a distância do GK com a euclidiana | 6 |
| 6 | [MFCM: peso e voto](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm) | move um cliente e vê por qual variável passa a pertinência | 7 |
| 7 | [Índice de Rand fuzzy](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fr) | ajusta pertinências e acompanha o FR par a par | 8 |
| 8 | [Onde o MFCM vence](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm-vence) | muda as faixas de dados e roda FCM, GK e MFCM ao vivo | 8 |
| 9 | [MFCM nas flores Iris](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#iris) | clica numa flor ou numa célula da matriz A | 9 |

---

## Como ler este guia

As partes 1 e 2 explicam por que agrupar e como é um projeto de agrupamento. A parte 3 ensina o K-means, em que cada objeto pertence a exatamente um grupo. A parte 4 é a ponte: muda o K-means aos poucos até que cada objeto possa pertencer a vários grupos com um grau. As partes 5, 6 e 7 apresentam os três métodos fuzzy. A parte 8 compara as pertinências deles nos mesmos dados, inclusive nos casos em que cada método é a melhor escolha, e a parte 9 os aplica a dados reais. A parte 10 liga cada símbolo do texto às variáveis do código em `methods/`.

Da parte 3 à parte 8 usamos os mesmos sete clientes, chamados de A a G, para comparar os métodos com números idênticos.

Os símbolos seguem a aula. A última coluna mostra cada um no exemplo dos clientes. Os números usam ponto decimal, como no Python.

| Símbolo | Significado | No exemplo |
| --- | --- | --- |
| $n$ | número de objetos | 7 clientes |
| $p$ | número de variáveis, indexadas por $v$ | 2: visitas ($v=1$) e gasto ($v=2$) |
| $k$ | número de grupos, indexados por $i$ (artigos de FCM escrevem $c$) | 2 |
| $\mathbf{x}_j=(x_{j1},\dots,x_{jp})$ | objeto $j$ | $\mathbf{x}_A=(1,2)$ |
| $\mathbf{y}_i=(y_{i1},\dots,y_{ip})$ | protótipo, ou centroide, do grupo $i$ | $\mathbf{y}_1=(2,2)$ |
| $d_{ij}=d(\mathbf{x}_j,\mathbf{y}_i)$ | distância ao quadrado entre o objeto $j$ e o protótipo $i$ | $d(\mathbf{x}_C,\mathbf{y}_1)=2$ |
| $u_{ij}$ | grau de pertinência do objeto $j$ ao grupo $i$ | $u_{1C}=0.923$ (FCM) |
| $u_{ijv}$ | pertinência do objeto $j$ ao grupo $i$ pela variável $v$ (MFCM) | $u_{2D1}=1.000$ |
| $m$ | fuzzificador, um número maior que 1 | 2 |
| $J$ | função objetivo (o critério) | |
| $t$, $\varepsilon$, $T$ | contador de iterações, tolerância de parada, número máximo de iterações | $\varepsilon=0.0001$, $T=100$ |

Todos os números e figuras do guia são produzidos por `guide/code/make_figures.py` e `guide/code/make_animations.py`. O primeiro script também grava cada tabela intermediária em `guide/numbers.md`, para que você possa conferir qualquer valor.

---

## 1. Por que agrupar dados?

### 1.1 Os dados escondem padrões

Lojas registram compras, hospitais registram exames, sensores registram leituras a cada segundo. Uma tabela com milhares de linhas é difícil de ler, e o que a torna útil são os padrões dentro dela: clientes que compram de forma parecida, pacientes com perfis parecidos, flores que parecem ser da mesma espécie. Quando enxergamos um padrão, podemos agir sobre ele. Uma loja pode criar uma oferta para cada tipo de cliente, e um médico pode comparar um paciente novo com casos parecidos do passado.

### 1.2 Quando as respostas vêm junto

O aprendizado de máquina tem duas grandes famílias (Figura 1). No **aprendizado supervisionado**, cada exemplo vem com a resposta que queremos prever, chamada de rótulo ou classe. A aula usa um banco que conhece a renda e o gasto de clientes antigos e sabe se cada um pagou o empréstimo:

| Renda | Gasto | Classe |
| --- | --- | --- |
| 2000 | 1500 | bom pagador |
| 3000 | 3200 | inadimplente |
| 8000 | 6000 | bom pagador |

Renda e gasto são as variáveis descritivas, e a classe é o alvo. A partir de muitas linhas assim, um algoritmo aprende uma regra, por exemplo "clientes que gastam quase tudo o que ganham tendem a não pagar", e a aplica a clientes novos.

![Famílias do aprendizado de máquina](guide/figures/fig01_learning_types.png)

*Figura 1. O aprendizado supervisionado prevê um rótulo que viu nos exemplos. O não supervisionado trabalha sem rótulos, e o agrupamento é sua tarefa principal.*

### 1.3 Muitas vezes os rótulos não existem

Em muitos problemas reais ninguém anotou os rótulos. A aula lista os motivos mais comuns. Às vezes o rótulo simplesmente não existe em nenhum registro: nenhum banco de dados tem uma coluna chamada "tipo de cliente". Às vezes ele é caro de calcular, porque cada rótulo exige uma simulação longa ou um teste de laboratório. Às vezes custa dinheiro, porque um especialista precisa olhar cada caso, e às vezes levaria tempo demais, como em milhões de imagens. E muitas vezes não sabemos de antemão quais grupos existem. Descobri-los é o objetivo.

### 1.4 Aprendizado não supervisionado

O aprendizado não supervisionado extrai informação de dados sem rótulos. Ele procura semelhanças e diferenças entre os objetos e forma grupos que descrevem os dados. A Figura 2 mostra os mesmos clientes duas vezes. À esquerda os rótulos são conhecidos e uma reta os separa. À direita os rótulos sumiram, e procuramos clientes que se parecem.

![Supervisionado e não supervisionado](guide/figures/fig02_supervised_vs_unsupervised.png)

*Figura 2. À esquerda: com rótulos, aprendemos uma regra que os prevê. À direita: sem rótulos, agrupamos clientes próximos. Os dois eixos usam a mesma escala.*

A aula define agrupamento como o processo de formar grupos (clusters) a partir de um conjunto de objetos, de modo que objetos do mesmo grupo sejam parecidos e objetos de grupos diferentes sejam diferentes.

### 1.5 Existe mais de uma resposta certa

Observe as oito formas da Figura 3. Você pode agrupá-las pela cor, pela forma ou pelo tamanho, e cada agrupamento está certo. A aula faz o mesmo argumento com um grupo de pessoas, que pode ser dividido por gênero, por "escola ou família" ou por idade. O agrupamento que queremos depende do nosso objetivo, e expressamos o objetivo pelas variáveis que escolhemos e pelo critério que otimizamos.

![Os mesmos objetos, três agrupamentos](guide/figures/fig03_many_groupings.png)

*Figura 3. Um conjunto de objetos, três agrupamentos válidos.*

### 1.6 Quem pertence a qual grupo?

Depois que os grupos existem, cada objeto precisa ser relacionado a eles, e há duas formas de responder. No agrupamento **rígido** (hard), cada objeto pertence a exatamente um grupo: a resposta é sim ou não. No agrupamento **fuzzy**, cada objeto pertence a todos os grupos com um grau entre 0 e 1, e seus graus somam 1. Uma resposta fuzzy soa como "o cliente D está 53% no grupo 1 e 47% no grupo 2". O MFCM acrescenta mais uma informação: por qual variável o objeto pertence.

Começamos pelo agrupamento rígido, que é mais simples, e construímos os métodos fuzzy em cima dele.

---

## 2. O processo de agrupamento em seis etapas

A aula organiza um projeto de agrupamento em seis etapas (Figura 4). Este guia passa a maior parte do tempo nas etapas 2, 3 e 4. As etapas 5 e 6 voltam nas partes 8 e 9.

![Seis etapas](guide/figures/fig04_clustering_process.png)

*Figura 4. As seis etapas. Quando o resultado parece errado, voltamos a uma etapa anterior.*

### 2.1 Etapa 1: escolher as variáveis

As variáveis devem carregar o máximo de informação sobre os objetos, devem combinar com o objetivo da análise, e as irrelevantes devem ficar de fora. A Figura 5 usa os dados Iris, 150 flores de três espécies medidas em centímetros. Com as medidas da sépala, as espécies se sobrepõem. Com as medidas da pétala, elas se separam, e um agrupamento das pétalas tem um trabalho bem mais fácil.

![Seleção de variáveis na Iris](guide/figures/fig05_feature_selection_iris.png)

*Figura 5. Os dois painéis estão em escala (um centímetro tem o mesmo comprimento nos dois eixos). As espécies aparecem só para ilustrar; o agrupamento não as usa.*

### 2.2 Etapa 2: medir a distância entre dois objetos

Uma medida de proximidade diz o quanto dois objetos são parecidos. A mais comum é a distância euclidiana, o comprimento do segmento de reta entre dois pontos:

```math
d_E(\mathbf{x}_a,\mathbf{x}_b)=\sqrt{\sum_{v=1}^{p}\left(x_{av}-x_{bv}\right)^2}
```

O K-means e os métodos fuzzy dispensam a raiz quadrada. A distância ao quadrado mantém a mesma ordem (o que está mais perto continua mais perto) e simplifica a álgebra:

```math
d(\mathbf{x}_j,\mathbf{y}_i)=\sum_{v=1}^{p}\left(x_{jv}-y_{iv}\right)^2 \qquad \text{(K1)}
```

Para $\mathbf{x}_A=(1,2)$ e $\mathbf{x}_D=(4,4)$, a distância ao quadrado é $(1-4)^2+(2-4)^2=9+4=13$, e a distância euclidiana é $\sqrt{13}=3.61$.

**Por que normalizar.** Uma distância soma as diferenças de todas as variáveis, então uma variável medida com números grandes pode abafar as outras. O exemplo da aula tem quatro pessoas descritas por número de filhos e renda:

| Pessoa | Filhos | Renda |
| --- | --- | --- |
| A | 2 | 1500 |
| B | 3 | 2200 |
| C | 8 | 2000 |
| D | 7 | 3000 |

Com os valores brutos,

```math
d_E(A,B)=\sqrt{(3-2)^2+(2200-1500)^2}=\sqrt{1+490000}=700.00
```

```math
d_E(A,C)=\sqrt{(8-2)^2+(2000-1500)^2}=\sqrt{36+250000}=500.04
```

e A parece mais perto de C, embora C tenha seis filhos a mais que A. O painel esquerdo da Figura 6 mostra o motivo: em escala, um filho vale o mesmo que uma unidade de renda, e o eixo dos filhos quase desaparece.

A normalização min-max leva cada variável para o intervalo de 0 a 1:

```math
x'_{jv}=\frac{x_{jv}-\min_v}{\max_v-\min_v}
```

Os filhos vão de 2 a 8, então A vira 0, B vira $1/6=0.1667$, C vira 1 e D vira $5/6=0.8333$. A renda vai de 1500 a 3000, então A vira 0, B 0.4667, C 0.3333 e D 1. Agora

```math
d_E(A,B)=\sqrt{0.1667^2+0.4667^2}=\sqrt{0.2456}=0.50,\qquad d_E(A,C)=\sqrt{1^2+0.3333^2}=\sqrt{1.1111}=1.05
```

e B é o mais próximo de A, o que concorda com o bom senso.

![Normalização](guide/figures/fig06_normalization.png)

*Figura 6. Os dois painéis estão em escala, que é como a distância enxerga os dados. À esquerda: valores brutos, em que a renda decide sozinha. À direita: valores normalizados, em que as duas variáveis contam.*

Outra escolha comum é o z-score, $x'_{jv}=(x_{jv}-\bar{x}_v)/s_v$: subtrai-se a média da variável e divide-se pelo seu desvio padrão. Usamos o z-score nos dados reais da parte 9. Os sete clientes não precisam de nenhuma das duas, porque suas duas variáveis já vão de 1 a 7.

> [!TIP]
> **Experimente** na [ferramenta 1, distância e normalização](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#distancia). Alterne entre valores brutos, min-max e z-score, clique numa pessoa para medir a partir dela e edite a tabela. Tente pôr a renda de B em 1600 e veja a ordem mudar.

### 2.3 Etapa 3: decidir o que é um bom grupo

O critério é a ideia que o especialista tem de um bom grupo, escrita como uma função $J$ chamada função critério ou função objetivo. Ela também define o protótipo, o ponto que representa cada grupo. "Um bom grupo é compacto em volta do seu protótipo" vira "faça a distância total entre os objetos e os protótipos dos seus grupos a menor possível", que é o critério do K-means.

Critérios diferentes dão grupos diferentes nos mesmos dados. Na Figura 7, um critério que espera grupos com a mesma variabilidade, redondos e de tamanho parecido, corta os dados em esquerda e direita. Um critério que deixa cada grupo ter sua própria variabilidade encontra as duas fileiras. O K-means e o FCM se comportam como o primeiro; o GK, como o segundo.

![Critério e variabilidade](guide/figures/fig07_criterion_variability.png)

*Figura 7. Os mesmos doze pontos sob dois critérios (adaptado da aula).*

### 2.4 Etapa 4: escolher o algoritmo

O algoritmo procura os grupos que otimizam o critério. A Figura 8 mostra a família particional. Os métodos rígidos põem cada objeto em um grupo. Os métodos suaves deixam um objeto dividir-se entre grupos, como probabilidades (EM e misturas gaussianas), como tipicidades (C-means possibilístico) ou como graus de pertinência (os métodos fuzzy).

![Famílias de algoritmos](guide/figures/fig08_algorithm_families.png)

*Figura 8. Este guia trata do K-means e de três métodos fuzzy.*

### 2.5 Etapa 5: validar o resultado

A aula pede grupos não vazios, protótipos que representem seus grupos, um número sensato de grupos e medidas internas de qualidade, calculadas só com os dados (a silhueta e o índice de Davies-Bouldin são dois exemplos). Quando as classes verdadeiras são conhecidas, como em dados de referência, os grupos também podem ser comparados com elas. Usamos duas dessas medidas, ambas calculadas pelo Clustering-py: o Adjusted Rand Index (ARI), que compara grupos rígidos com as classes, e o índice de Rand fuzzy (FR), que compara graus de pertinência com as classes. A seção 8.1 explica as duas, com um exemplo à mão.

### 2.6 Etapa 6: interpretar

O analista lê tabelas e gráficos, usa sua experiência e confere as conclusões com outras evidências. Os graus de pertinência ajudam aqui porque mostram quais objetos são ambíguos, e as pertinências por variável do MFCM mostram quais variáveis mantêm cada grupo unido (partes 7 e 9).

---

## 3. Agrupamento rígido: K-means

O K-means é o método rígido mais conhecido. Ele se apoia numa ideia só: cada objeto vai para o protótipo mais próximo.

### 3.1 Notação

Como na aula, $\Omega=\lbrace 1,\dots,n\rbrace$ é o conjunto de objetos, $P=\lbrace C_1,\dots,C_k\rbrace$ é uma partição em $k$ grupos, $\mathbf{x}_j$ é um objeto descrito por $p$ variáveis, $\mathbf{y}_i$ é o protótipo do grupo $C_i$ e $d(\mathbf{x}_j,\mathbf{y}_i)$ é a distância ao quadrado (K1).

### 3.2 O critério

O K-means procura a partição e os protótipos com a menor soma das distâncias ao quadrado entre cada objeto e o seu protótipo:

```math
J=\sum_{i=1}^{k}\sum_{j\in C_i} d(\mathbf{x}_j,\mathbf{y}_i) \qquad \text{(K4)}
```

Um $J$ pequeno significa grupos compactos.

### 3.3 Dois passos: alocar e depois atualizar

Primeiro, cada objeto entra no grupo do protótipo mais próximo:

```math
i^{\ast}=\underset{i=1,\dots,k}{\arg\min}\; d(\mathbf{x}_j,\mathbf{y}_i) \qquad \text{(K2)}
```

Depois, cada protótipo vai para o centroide, a média, do seu grupo:

```math
\mathbf{y}_i=\frac{1}{\lvert C_i\rvert}\sum_{j\in C_i}\mathbf{x}_j \qquad \text{(K3)}
```

Para calcular um centroide à mão, tire a média de cada variável separadamente. Para o grupo $\lbrace A,B,C\rbrace$ com $A=(1,2)$, $B=(2,1)$ e $C=(3,3)$:

```math
\mathbf{y}=\left(\frac{1+2+3}{3},\;\frac{2+1+3}{3}\right)=(2,\,2)
```

Por que a média? De todos os pontos, a média é o que tem a menor soma de distâncias ao quadrado até os membros do grupo. Você confere com os números 1, 2 e 6, cuja média é 3. A soma das distâncias ao quadrado até 3 é $4+1+9=14$; até 2 é $1+0+16=17$, e até 4 é $9+4+4=17$.

<details>
<summary>A prova em uma linha</summary>

A soma $S(y)=\sum_{j}(x_j-y)^2$ é uma parábola em $y$. Sua derivada, $S'(y)=-2\sum_j(x_j-y)$, é zero quando $\sum_j x_j = n\,y$, ou seja, quando $y$ é a média. Com várias variáveis, o mesmo argumento vale para cada variável separadamente.

</details>

### 3.4 O algoritmo e quando ele para

A aula escreve o algoritmo assim:

1. Escolha $k$ e o número máximo de iterações $T$. Sorteie $k$ objetos como primeiros protótipos. Faça $t\leftarrow 0$.
2. Enquanto o critério de parada não for atingido:
    1. ponha cada objeto no grupo do protótipo mais próximo (K2);
    2. recalcule os protótipos (K3);
    3. calcule $J(t+1)$ (K4) e faça $t\leftarrow t+1$.

A regra de parada usual é "nenhum objeto mudou de grupo", porque então os protótipos e $J$ também param de mudar. Duas outras regras são comuns: parar quando $J$ diminui menos que uma pequena tolerância $\varepsilon$, ou parar depois de $T$ iterações, como limite de segurança. O `methods/KMeans.py` para quando os protótipos não se movem mais, o que equivale à primeira regra.

O laço sempre termina. O passo de alocação não pode aumentar $J$, já que cada objeto vai para um protótipo mais próximo ou fica onde está. O passo de atualização também não, já que a média é o melhor protótipo possível. $J$ nunca sobe, não pode ficar abaixo de zero, e o número de partições possíveis é finito.

### 3.5 Um exemplo completo à mão

Sete clientes são descritos por visitas por mês e gasto em centenas. As duas variáveis vão de 1 a 7, então não é preciso normalizar.

| Cliente | Visitas por mês ($x_{j1}$) | Gasto, centenas ($x_{j2}$) |
| --- | --- | --- |
| A | 1 | 2 |
| B | 2 | 1 |
| C | 3 | 3 |
| D | 4 | 4 |
| E | 6 | 5 |
| F | 7 | 5 |
| G | 7 | 6 |

Procuramos $k=2$ grupos e começamos, de propósito, com uma escolha ruim: os clientes A e C, ambos no canto de baixo, então $\mathbf{y}_1=(1,2)$ e $\mathbf{y}_2=(3,3)$. Antes de continuar, tente adivinhar onde os dois protótipos vão terminar.

**Iteração 1.** Calculamos as distâncias ao quadrado até $(1,2)$ e $(3,3)$. Para D elas são $(4-1)^2+(4-2)^2=13$ e $(4-3)^2+(4-3)^2=2$, então D vai para o grupo 2.

| Cliente | $d(\mathbf{x}_j,\mathbf{y}_1)$ | $d(\mathbf{x}_j,\mathbf{y}_2)$ | grupo |
| --- | --- | --- | --- |
| A | 0 | 5 | 1 |
| B | 2 | 5 | 1 |
| C | 5 | 0 | 2 |
| D | 13 | 2 | 2 |
| E | 34 | 13 | 2 |
| F | 45 | 20 | 2 |
| G | 52 | 25 | 2 |

Os novos protótipos são as médias dos dois grupos:

```math
\mathbf{y}_1=\left(\tfrac{1+2}{2},\tfrac{2+1}{2}\right)=(1.5,\,1.5),\qquad
\mathbf{y}_2=\left(\tfrac{3+4+6+7+7}{5},\tfrac{3+4+5+5+6}{5}\right)=(5.4,\,4.6)
```

Com esses protótipos, A e B contribuem com $0.5+0.5$ para $J$, e C, D, E, F e G contribuem com $8.32+2.32+0.52+2.72+4.52$, então $J(1)=19.40$.

**Iteração 2.** Agora C está mais perto do primeiro protótipo ($4.50$ contra $8.32$), então muda de grupo.

| Cliente | $d(\mathbf{x}_j,\mathbf{y}_1)$ | $d(\mathbf{x}_j,\mathbf{y}_2)$ | grupo |
| --- | --- | --- | --- |
| A | 0.50 | 26.12 | 1 |
| B | 0.50 | 24.52 | 1 |
| C | 4.50 | 8.32 | 1 (mudou) |
| D | 12.50 | 2.32 | 2 |
| E | 32.50 | 0.52 | 2 |
| F | 42.50 | 2.72 | 2 |
| G | 50.50 | 4.52 | 2 |

Os protótipos passam a ser $(2,2)$, a média de A, B e C, e $(6,5)$, a média de D, E, F e G. Então $J(2)=(1+1+2)+(5+0+1+2)=12.00$.

**Iteração 3.** As distâncias até $(2,2)$ e $(6,5)$ são 1 e 34 para A, 1 e 32 para B, 2 e 13 para C, 8 e 5 para D, 25 e 0 para E, 34 e 1 para F, 41 e 2 para G. Ninguém muda de grupo, então os protótipos e $J=12.00$ ficam iguais, e o algoritmo para.

![K-means à mão, animado](guide/figures/anim_kmeans_toy.gif)

*Figura 9. As mesmas três iterações em animação: alocar e depois mover os protótipos para as médias.*

![K-means à mão](guide/figures/fig09_kmeans_toy_iterations.png)

*Figura 10. As três iterações lado a lado. Os X vazados são os protótipos usados na alocação, os X cheios são os atualizados, e a linha cinza é a fronteira entre os dois protótipos.*

> [!TIP]
> **Experimente** na [ferramenta 2, K-means passo a passo](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#kmeans). Escolha os dois clientes iniciais, avance alocação e atualização com o botão e acompanhe a tabela de distâncias. Arraste um cliente e veja a partição inteira se refazer.

### 3.6 Um exemplo maior e três cuidados práticos

A Figura 11 repete o procedimento em 90 pontos, como nos slides da aula. O início é ruim de novo, com dois protótipos na mesma nuvem. Depois de algumas rodadas, cada protótipo se instala na sua nuvem: $J$ passa por 471.1, 423.0, 416.6, 369.1, 120.6 e 109.3, e a sétima iteração não muda nada.

![K-means passo a passo](guide/figures/fig10_kmeans_blobs_steps.png)

*Figura 11. Alocar, atualizar, repetir. Cada painel mostra a alocação feita com os protótipos vazados e os protótipos atualizados, cheios.*

O ponto de partida importa. O K-means só desce, então pode parar num mínimo local. Na Figura 12, outro início termina com $J=420.4$ em vez de 109.3: um protótipo cobre duas nuvens enquanto outro vigia um único ponto afastado. O remédio usual é rodar muitos inícios aleatórios e ficar com o de menor $J$, que é o que os experimentos do Clustering-py fazem.

![Mínimos locais](guide/figures/fig11_kmeans_local_minima.png)

*Figura 12. Mesmos dados, dois inícios, dois resultados diferentes.*

O número de grupos precisa ser escolhido. $J$ sempre diminui quando $k$ cresce (com um grupo por objeto ele é zero), então o menor $J$ não indica $k$. Em vez disso, procuramos o "cotovelo", onde um grupo a mais deixa de compensar. Na Figura 13 o melhor $J$ é 903.8, 429.4, 109.3, 92.8 e 79.5 para $k$ de 1 a 5, e a dobra em $k=3$ corresponde às três nuvens.

![Cotovelo](guide/figures/fig12_kmeans_elbow.png)

*Figura 13. O cotovelo em três grupos.*

Por fim, normalize as variáveis antes, como mostrou a seção 2.2.

### 3.7 Onde o agrupamento rígido falha

Olhe de novo os grupos finais dos sete clientes (Figura 14). C e D estão a apenas $\sqrt{2}=1.41$ de distância, mas o K-means põe C no grupo 1 e D no grupo 2, cada um com certeza total. As distâncias ao quadrado de D até os dois protótipos são 8 e 5, não muito diferentes, mas o K-means trata D exatamente como E, um cliente que está em cima do protótipo. A resposta esconde o quanto um cliente é típico e o quanto ele está perto do outro grupo.

Um passo pequeno de D através da fronteira trocaria seu rótulo de "grupo 2" para "grupo 1". Dados reais estão cheios desses casos de fronteira: espécies que se sobrepõem, pacientes entre dois diagnósticos, clientes entre dois segmentos. Precisamos de um grau.

![O problema da fronteira rígida](guide/figures/fig13_hard_boundary_problem.png)

*Figura 14. À esquerda: os vizinhos C e D terminam em grupos diferentes. À direita: quando um objeto anda pela reta entre os protótipos, sua pertinência rígida salta de 1 para 0, enquanto uma pertinência fuzzy (parte 4) muda aos poucos.*

![Um ponto andando entre dois grupos](guide/figures/anim_moving_point.gif)

*Figura 15. Um ponto viaja de um protótipo ao outro. O K-means troca de grupo na fronteira; a pertinência fuzzy desliza.*

---

## 4. A ponte entre o rígido e o fuzzy

Agora transformamos o K-means em agrupamento fuzzy em seis passos pequenos, uma mudança por vez.

### 4.1 Escrever o K-means com uma tabela de pertinências

Registre os grupos finais do K-means da seção 3.5 numa tabela: $u_{ij}=1$ se o cliente $j$ está no grupo $i$, e 0 caso contrário.

| Cliente | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $u_{1j}$ (grupo 1) | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| $u_{2j}$ (grupo 2) | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

Cada entrada é 0 ou 1, e cada coluna soma 1, já que cada cliente está em exatamente um grupo. Com essa tabela escrevemos o critério e o centroide do K-means sem os conjuntos $C_i$:

```math
J=\sum_{i=1}^{k}\sum_{j=1}^{n} u_{ij}\, d(\mathbf{x}_j,\mathbf{y}_i),\qquad
\mathbf{y}_i=\frac{\sum_{j=1}^{n} u_{ij}\,\mathbf{x}_j}{\sum_{j=1}^{n} u_{ij}}
```

Os zeros desligam os clientes do outro grupo. Para o grupo 1:

```math
\mathbf{y}_1=\frac{1\cdot\mathbf{x}_A+1\cdot\mathbf{x}_B+1\cdot\mathbf{x}_C+0\cdot\mathbf{x}_D+0\cdot\mathbf{x}_E+0\cdot\mathbf{x}_F+0\cdot\mathbf{x}_G}{1+1+1+0+0+0+0}=\frac{(1,2)+(2,1)+(3,3)}{3}=(2,\,2)
```

que é o centroide que já tínhamos.

### 4.2 Permitir graus

Agora deixe $u_{ij}$ assumir qualquer valor entre 0 e 1, e mantenha a regra de que as pertinências de cada cliente somam 1. O cliente continua com "100% de pertinência", mas pode dividi-la, por exemplo 0.4 no grupo 1 e 0.6 no grupo 2.

### 4.3 Por que precisamos de um expoente $m$

Se mantivermos $J$ exatamente como está, as melhores pertinências continuam sendo 0 ou 1. Tome um objeto e dois protótipos, com distâncias ao quadrado $d_1=1$ e $d_2=4$, e chame de $u_1$ a pertinência ao grupo 1, de modo que $u_2=1-u_1$.

| $u_1$ | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| $J=u_1\cdot 1+u_2\cdot 4$ | 4.000 | 3.400 | 2.800 | 2.200 | 1.600 | 1.000 (menor) |
| $J=u_1^2\cdot 1+u_2^2\cdot 4$ | 4.000 | 2.600 | 1.600 | 1.000 | 0.800 (menor) | 1.000 |

Na primeira linha, cada pedaço de pertinência levado para o protótipo mais próximo baixa $J$ na mesma quantidade, então o mais barato é levar tudo: $u_1=1$, uma resposta rígida de novo. Na segunda linha as pertinências estão ao quadrado. Pertinências grandes ficam caras e as pequenas ficam quase de graça (0.2 ao quadrado é só 0.04), então o mais barato é dividir: $u_1=0.8$ com $J=0.8$, que ganha do 1.0 da resposta rígida.

O agrupamento fuzzy, portanto, minimiza

```math
J_m=\sum_{i=1}^{k}\sum_{j=1}^{n} u_{ij}^{\,m}\, d(\mathbf{x}_j,\mathbf{y}_i)
\quad\text{com}\quad \sum_{i=1}^{k}u_{ij}=1,\;\; 0\le u_{ij}\le 1 \qquad \text{(F1)}
```

em que $m>1$ é chamado de fuzzificador.

![Por que m](guide/figures/fig14_why_m.png)

*Figura 16. O custo do objeto para cada valor da sua pertinência ao grupo 1. O ponto em cada curva marca a pertinência mais barata.*

### 4.4 A fórmula da pertinência

Minimizar (F1) nas pertinências, com a regra de que elas somam 1, dá

```math
u_{ij}=\left[\sum_{l=1}^{k}\left(\frac{d(\mathbf{x}_j,\mathbf{y}_i)}{d(\mathbf{x}_j,\mathbf{y}_l)}\right)^{\frac{1}{m-1}}\right]^{-1} \qquad \text{(F2)}
```

Em palavras: quanto mais perto o objeto $j$ está do protótipo $i$, comparado aos outros protótipos, maior é $u_{ij}$. As pertinências são relativas, porque comparam distâncias entre si.

Com $m=2$ o expoente é 1, e a fórmula vira uma divisão proporcional ao inverso das distâncias:

```math
u_{ij}=\frac{1/d(\mathbf{x}_j,\mathbf{y}_i)}{\sum_{l=1}^{k} 1/d(\mathbf{x}_j,\mathbf{y}_l)},
\qquad\text{e com dois grupos}\qquad
u_{1j}=\frac{d(\mathbf{x}_j,\mathbf{y}_2)}{d(\mathbf{x}_j,\mathbf{y}_1)+d(\mathbf{x}_j,\mathbf{y}_2)}
```

Com dois grupos, a pertinência ao grupo 1 é a distância até o outro grupo dividida pela soma das duas distâncias. Duas conferências: o objeto acima recebe $u_1=4/(1+4)=0.8$, o mínimo da tabela; o cliente D, com distâncias 8 e 5 aos protótipos finais do K-means, recebe $u_{1D}=5/13=0.385$ e $u_{2D}=8/13=0.615$, ou seja, está "uns 60/40 no grupo 2" em vez de "100% no grupo 2".

Se um objeto está exatamente em cima de um protótipo ($d=0$), ele pertence a esse grupo com grau 1 e aos outros com grau 0. O código evita a divisão por zero somando um número minúsculo às distâncias (parte 10).

<details>
<summary>De onde vêm (F2) e (F3)</summary>

Para um objeto $j$, acrescente a restrição com um multiplicador de Lagrange $\lambda_j$:

```math
L=\sum_{i} u_{ij}^{m} d_{ij}-\lambda_j\left(\sum_i u_{ij}-1\right),\qquad
\frac{\partial L}{\partial u_{ij}}=m\,u_{ij}^{m-1}d_{ij}-\lambda_j=0
\;\Rightarrow\; u_{ij}=\left(\frac{\lambda_j}{m\,d_{ij}}\right)^{\frac{1}{m-1}}
```

A regra $\sum_l u_{lj}=1$ dá $(\lambda_j/m)^{1/(m-1)}=1/\sum_l d_{lj}^{-1/(m-1)}$, e a divisão dá (F2). Para os protótipos, igualar $\partial J_m/\partial \mathbf{y}_i=-2\sum_j u_{ij}^m(\mathbf{x}_j-\mathbf{y}_i)$ a zero dá (F3).

</details>

### 4.5 O centroide vira uma média ponderada

Igualar a zero a derivada de (F1) em relação a $\mathbf{y}_i$ dá

```math
\mathbf{y}_i=\frac{\sum_{j=1}^{n} u_{ij}^{\,m}\,\mathbf{x}_j}{\sum_{j=1}^{n} u_{ij}^{\,m}} \qquad \text{(F3)}
```

Todo objeto puxa todo protótipo, com peso $u_{ij}^m$, e a média do K-means é o caso especial em que os pesos são 0 ou 1. Com $m=2$, um objeto com pertinência 0.9 puxa com peso 0.81, enquanto um objeto ambíguo com pertinência 0.5 puxa com peso 0.25. Objetos ambíguos movem menos os protótipos.

### 4.6 O que $m$ faz

| $m$ | 1 | 1.5 | 2 | 3 | 5 | muito grande |
| --- | --- | --- | --- | --- | --- | --- |
| melhor $u_1$ do objeto ($d_1=1$, $d_2=4$) | 1.00 | 0.94 | 0.80 | 0.67 | 0.59 | 0.50 |

Quando $m$ se aproxima de 1, as pertinências viram 0 ou 1, como no K-means. Quando $m$ cresce, todo objeto se aproxima de $1/k$ em todos os grupos. $m=2$ é o valor padrão usual e o usado neste guia (`parM=2` no código).

![Efeito de m](guide/figures/fig15_m_effect.png)

*Figura 17. Pertinência ao grupo 1 de um objeto que anda por uma reta que passa pelos dois protótipos, para vários valores de $m$.*

![m variando](guide/figures/anim_m_effect.gif)

*Figura 18. O mapa de pertinência de dois grupos enquanto $m$ vai de 1.1 a 5 e volta. Perto de $m=1$ o mapa tem quase só duas cores chapadas; com $m$ grande ele desbota para o cinza (0.5).*

> [!TIP]
> **Experimente** na [ferramenta 3, do rígido ao fuzzy](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fuzzy). Arraste o cliente novo (o losango) e os protótipos, mude $m$ e compare a barra do K-means com a do fuzzy. A ferramenta mostra $d_1$, $d_2$ e a conta de $u_1$ com os números do momento.

### 4.7 K-means e FCM lado a lado

| | K-means | Fuzzy C-Means |
| --- | --- | --- |
| pertinência | 0 ou 1 | entre 0 e 1 |
| regra | um grupo por objeto | as pertinências de cada objeto somam 1 |
| critério | $\sum_i\sum_j u_{ij}\,d_{ij}$ (K4) | $\sum_i\sum_j u_{ij}^m\,d_{ij}$ (F1) |
| atualização das pertinências | protótipo mais próximo (K2) | distâncias relativas (F2) |
| atualização dos protótipos | média dos membros (K3) | média ponderada com pesos $u_{ij}^m$ (F3) |
| para quando | nenhum objeto muda de grupo | $\lvert J(t)-J(t-1)\rvert<\varepsilon$ ou $t=T$ |
| resposta para D | grupo 2 | 0.53 no grupo 1, 0.47 no grupo 2 |

---

## 5. Fuzzy C-Means (FCM)

O FCM (Dunn, 1973; Bezdek, 1981) é exatamente o que a ponte produziu. O "C" faz o papel do "K" do K-means: o número de grupos.

### 5.1 O algoritmo

1. Escolha $k$, $m>1$, a tolerância $\varepsilon$ e o limite $T$. Sorteie $k$ objetos como primeiros protótipos.
2. Repita, para $t=1,2,\dots$:
    1. calcule as distâncias ao quadrado $d_{ij}$ (K1);
    2. atualize as pertinências $u_{ij}$ (F2);
    3. atualize os protótipos $\mathbf{y}_i$ (F3);
    4. calcule $J(t)$ (F1);
3. até que

```math
\lvert J(t)-J(t-1)\rvert<\varepsilon\quad\text{ou}\quad t=T \qquad \text{(F4)}
```

O `methods/FCM.py` usa $\varepsilon=0.0001$ e $T=100$, e recebe $m$ no argumento `parM`. Outra regra de parada comum observa as pertinências e para quando nenhuma muda mais que $\varepsilon$.

### 5.2 Iteração 1 à mão

Usamos os mesmos clientes, o mesmo início do K-means ($\mathbf{y}_1=A=(1,2)$ e $\mathbf{y}_2=C=(3,3)$) e $m=2$.

As distâncias são as da iteração 1 do K-means. Para as pertinências usamos o atalho de dois grupos, $u_{1j}=d_{2j}/(d_{1j}+d_{2j})$. Para B isso dá $u_{1B}=5/(2+5)=0.714$ e $u_{2B}=0.286$. A está em cima de $\mathbf{y}_1$ e C em cima de $\mathbf{y}_2$, então suas pertinências são 1 e 0.

| Cliente | $d_{1j}$ | $d_{2j}$ | $u_{1j}$ | $u_{2j}$ | peso $u_{1j}^2$ | peso $u_{2j}^2$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 5 | 1 (em $\mathbf{y}_1$) | 0 | 1.0000 | 0.0000 |
| B | 2 | 5 | 5/7 = 0.714 | 0.286 | 0.5102 | 0.0816 |
| C | 5 | 0 | 0 (em $\mathbf{y}_2$) | 1 | 0.0000 | 1.0000 |
| D | 13 | 2 | 2/15 = 0.133 | 0.867 | 0.0178 | 0.7511 |
| E | 34 | 13 | 13/47 = 0.277 | 0.723 | 0.0765 | 0.5233 |
| F | 45 | 20 | 20/65 = 0.308 | 0.692 | 0.0947 | 0.4793 |
| G | 52 | 25 | 25/77 = 0.325 | 0.675 | 0.1054 | 0.4561 |

E, F e G recebem cerca de 0.3 no grupo 1 mesmo estando longe dos dois protótipos. É o caráter relativo das pertinências: para E, o protótipo 2 está mais perto (13 contra 34), mas não muito mais perto.

Os protótipos são médias ponderadas com pesos $u_{ij}^2$. Para o grupo 1:

```math
y_{11}=\frac{1\cdot 1+0.5102\cdot 2+0\cdot 3+0.0178\cdot 4+0.0765\cdot 6+0.0947\cdot 7+0.1054\cdot 7}{1+0.5102+0+0.0178+0.0765+0.0947+0.1054}=\frac{3.9512}{1.8046}=2.190
```

```math
y_{12}=\frac{1\cdot 2+0.5102\cdot 1+0\cdot 3+0.0178\cdot 4+0.0765\cdot 5+0.0947\cdot 5+0.1054\cdot 6}{1.8046}=\frac{4.0697}{1.8046}=2.255
```

Para o grupo 2 os pesos estão na última coluna (somam 3.2914), o que dá $\mathbf{y}_2=(15.8551/3.2914,\;13.8355/3.2914)=(4.817,\,4.204)$.

O critério é $J(1)=\sum_j\left(u_{1j}^2\,d_{1j}+u_{2j}^2\,d_{2j}\right)=43.30$. Com dois grupos e $m=2$, a parcela de cada cliente simplifica para $d_{1j}d_{2j}/(d_{1j}+d_{2j})$, que é mais rápida à mão: B dá $2\cdot5/7=1.43$, D dá $26/15=1.73$, E $442/47=9.40$, F $900/65=13.85$, G $1300/77=16.88$, e A e C dão 0.

![FCM, iteração 1](guide/figures/fig16_fcm_toy_iteration1.png)

*Figura 19. Cada cliente aparece como uma pizza das suas duas pertinências. Todo cliente puxa os dois protótipos, na proporção da sua pertinência ao quadrado.*

### 5.3 Iterar até a regra de parada

| $t$ | $\mathbf{y}_1$ | $\mathbf{y}_2$ | $J(t)$ | $\lvert J(t)-J(t-1)\rvert$ |
| --- | --- | --- | --- | --- |
| 1 | (2.190, 2.255) | (4.817, 4.204) | 43.2954 | - |
| 2 | (2.037, 2.010) | (5.874, 4.918) | 17.4897 | 25.80578 |
| 3 | (2.031, 2.029) | (6.285, 5.133) | 10.0223 | 7.46731 |
| 4 | (2.093, 2.094) | (6.397, 5.192) | 9.1225 | 0.89983 |
| 5 | (2.129, 2.130) | (6.437, 5.212) | 9.0167 | 0.10586 |
| 6 | (2.146, 2.147) | (6.453, 5.221) | 8.9964 | 0.02022 |
| 7 | (2.154, 2.155) | (6.460, 5.224) | 8.9924 | 0.00400 |
| 8 | (2.157, 2.158) | (6.463, 5.226) | 8.9917 | 0.00078 |
| 9 | (2.159, 2.160) | (6.464, 5.226) | 8.9915 | 0.00015 |
| 10 | (2.159, 2.160) | (6.465, 5.227) | 8.9915 | 0.00003 |

Em $t=10$ a variação de $J$ fica abaixo de $\varepsilon=0.0001$, e o FCM para.

![FCM animado](guide/figures/anim_fcm_toy.gif)

*Figura 20. O FCM nos sete clientes, iteração por iteração. Observe a pizza de D: ela termina quase metade azul e metade laranja.*

![Convergência do FCM](guide/figures/fig17_fcm_toy_convergence.png)

*Figura 21. À esquerda: os protótipos viajam de A e C até suas posições finais. No meio: $J$ nunca aumenta. À direita: a regra de parada (F4), em escala logarítmica.*

As pertinências finais são:

| Cliente | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $u_{1j}$ | 0.967 | 0.965 | 0.923 | 0.528 | 0.012 | 0.011 | 0.023 |
| $u_{2j}$ | 0.033 | 0.035 | 0.077 | 0.472 | 0.988 | 0.989 | 0.977 |

![K-means e FCM](guide/figures/fig18_kmeans_vs_fcm_memberships.png)

*Figura 22. Os mesmos clientes, duas respostas. Para o FCM, A, B, E e F são casos claros, C é bem claro e D está indeciso.*

Os protótipos do FCM, $(2.159, 2.160)$ e $(6.465, 5.227)$, não são os do K-means, $(2,2)$ e $(6,5)$. O motivo é D: agora ele puxa os dois protótipos, com pesos $0.528^2=0.28$ e $0.472^2=0.22$, em vez de puxar só o segundo com peso 1.

> [!TIP]
> **Experimente** na [ferramenta 4, FCM iteração a iteração](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fcm). Avance $t$ e confira a tabela da iteração 1 com a do texto. Depois aumente $m$ e veja as pizzas ficarem mais divididas, ou arraste um cliente e acompanhe o caminho novo dos protótipos.

### 5.4 Lendo um resultado fuzzy

Quando é preciso uma resposta rígida, cada objeto vai para o grupo da sua maior pertinência (D vai para o grupo 1 por pouco). Uma maior pertinência próxima de $1/k$ sinaliza um objeto ambíguo; uma regra simples é chamar de incerto o objeto cuja maior pertinência fica abaixo de 0.6.

A Figura 23 aplica o FCM às pétalas da Iris com $k=3$. Os grupos concordam com as espécies quase tanto quanto os do K-means (ARI 0.85 para o FCM e 0.89 para o K-means). Além disso, o FCM aponta 7 flores com maior pertinência abaixo de 0.6. Seis delas estão na fronteira entre versicolor e virginica, e uma versicolor (pétalas de 3.0 cm por 1.1 cm) fica entre setosa e versicolor, com pertinências 0.33, 0.55 e 0.12. Essa lista de flores duvidosas é o que o FCM acrescenta aqui.

![FCM na Iris](guide/figures/fig19_fcm_iris.png)

*Figura 23. À esquerda: grupos do FCM. À direita: certeza, a maior pertinência de cada flor; as flores circuladas são incertas. Em escala.*

### 5.5 Onde o FCM tem dificuldade

A distância euclidiana ao quadrado trata todas as direções da mesma forma, então o FCM prefere grupos redondos e de tamanho parecido. Em dois grupos longos e paralelos (Figura 26, à esquerda) ele corta em esquerda e direita, como o critério de "mesma variabilidade" da Figura 7. O GK foi criado para esse caso.

---

## 6. Gustafson-Kessel (GK)

### 6.1 Cada grupo aprende sua própria forma

O GK (Gustafson e Kessel, 1979) dá a cada grupo uma matriz de covariância, que descreve a forma e a orientação do grupo, e a partir dela uma distância própria. Ao longo do eixo comprido de um grupo as distâncias contam menos; atravessando o grupo, contam mais. Para impedir que um grupo trapaceie encolhendo todas as suas distâncias, o "volume" da distância de cada grupo é fixo.

### 6.2 Fórmulas

O GK mantém o critério (F1), as pertinências (F2) e os protótipos (F3) do FCM, e troca a distância por uma adaptativa, calculada em três passos:

```math
\mathbf{F}_i=\frac{\sum_{j=1}^{n}u_{ij}^{\,m}\,(\mathbf{x}_j-\mathbf{y}_i)(\mathbf{x}_j-\mathbf{y}_i)^{\top}}{\sum_{j=1}^{n}u_{ij}^{\,m}} \qquad \text{(G1, covariância fuzzy)}
```

```math
\mathbf{N}_i=\left[\rho_i\det(\mathbf{F}_i)\right]^{1/p}\,\mathbf{F}_i^{-1} \qquad \text{(G2, matriz da norma, com } \det\mathbf{N}_i=\rho_i=1\text{)}
```

```math
d_{\mathbf{N}_i}(\mathbf{x}_j,\mathbf{y}_i)=(\mathbf{x}_j-\mathbf{y}_i)^{\top}\mathbf{N}_i\,(\mathbf{x}_j-\mathbf{y}_i) \qquad \text{(G3, distância adaptativa)}
```

Os artigos sobre o GK escrevem a matriz da norma como $\mathbf{A}_i$; aqui a chamamos de $\mathbf{N}_i$ porque $A$ vai nomear outra matriz na parte 7. Quando $\mathbf{N}_i$ é a identidade, (G3) é a distância euclidiana ao quadrado e o GK é o FCM. O algoritmo é o do FCM com um passo a mais: depois de atualizar os protótipos, $\mathbf{F}_i$ e $\mathbf{N}_i$ são recalculadas para a iteração seguinte.

### 6.3 O GK à mão

Suponha que o GK já tenha encontrado dois grupos de quatro pontos. Para encurtar as contas, os membros têm pertinência 1. No algoritmo de verdade esses pesos são $u_{ij}^m$, como no FCM.

O grupo 1 é largo: $(0,2)$, $(4,2)$, $(2,3)$ e $(2,1)$. O grupo 2 é redondo: $(7,2)$, $(9,2)$, $(8,3)$ e $(8,1)$.

Os protótipos (F3) são as médias, $\mathbf{y}_1=(2,2)$ e $\mathbf{y}_2=(8,2)$.

Para as covariâncias (G1), tome os desvios do grupo 1 em relação a $(2,2)$, que são $(-2,0)$, $(2,0)$, $(0,1)$ e $(0,-1)$, e tire a média dos quadrados e dos produtos cruzados:

```math
\mathbf{F}_1=\frac{1}{4}\begin{bmatrix}4+4+0+0 & 0\\ 0 & 0+0+1+1\end{bmatrix}=\begin{bmatrix}2 & 0\\ 0 & 0.5\end{bmatrix},\qquad
\mathbf{F}_2=\frac{1}{4}\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}0.5 & 0\\ 0 & 0.5\end{bmatrix}
```

As matrizes da norma (G2), com $p=2$:

```math
\det\mathbf{F}_1=2\cdot0.5=1\;\Rightarrow\;\mathbf{N}_1=1^{1/2}\begin{bmatrix}1/2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}0.5 & 0\\ 0 & 2\end{bmatrix},\qquad
\det\mathbf{F}_2=0.25\;\Rightarrow\;\mathbf{N}_2=0.25^{1/2}\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix}
```

As duas têm determinante 1. O grupo largo ganhou uma matriz que corta pela metade as diferenças horizontais e dobra as verticais. O grupo redondo fica com a distância comum.

Agora as distâncias (G3) de dois pontos novos, $Q=(5,2)$ e $R=(2,4)$:

| Ponto | Euclidiana $d_1$ | Euclidiana $d_2$ | GK $d_{\mathbf{N}_1}$ | GK $d_{\mathbf{N}_2}$ |
| --- | --- | --- | --- | --- |
| $Q=(5,2)$ | $3^2+0^2=9$ | $3^2+0^2=9$ | $0.5\cdot 3^2+2\cdot 0^2=4.5$ | 9 |
| $R=(2,4)$ | $0^2+2^2=4$ | $6^2+2^2=40$ | $0.5\cdot 0^2+2\cdot 2^2=8$ | 40 |

e suas pertinências (F2) com $m=2$:

| Ponto | FCM $u_1$ | GK $u_1$ |
| --- | --- | --- |
| $Q$ | $9/(9+9)=0.50$ | $9/(4.5+9)=0.67$ |
| $R$ | $40/(4+40)=0.91$ | $40/(8+40)=0.83$ |

As parcelas deles no critério (F1 com G3) são $4.5\cdot9/13.5=3.00$ para $Q$ e $8\cdot40/48=6.67$ para $R$.

O GK aprendeu que o grupo 1 é largo e fino. Estar a 3 unidades ao longo do grupo (Q) custa menos que estar a 2 unidades atravessando o grupo (R), o contrário do que diz a distância euclidiana. Os quatro membros do grupo 1 têm todos distância GK igual a 2, enquanto suas distâncias euclidianas são 4, 4, 1 e 1: para o GK eles são igualmente típicos.

![GK à mão](guide/figures/fig20_gk_by_hand.png)

*Figura 24. Curvas de distância igual, em escala. À esquerda: círculos euclidianos, com a fronteira $u_1=0.5$ no meio do caminho entre os grupos. À direita: as elipses do GK para o grupo largo; a fronteira se desloca na direção do grupo redondo.*

<details>
<summary>Exercício: um grupo inclinado, com resposta</summary>

Um grupo tem os pontos $(-2,-2)$, $(2,2)$, $(-1,1)$ e $(1,-1)$, pertinência 1 e protótipo $(0,0)$. Calcule $\mathbf{F}$, $\mathbf{N}$ e as distâncias GK de $(2,2)$ e $(-1,1)$.

Resposta: $\mathbf{F}=\frac{1}{4}\begin{bmatrix}10 & 6\cr 6 & 10\end{bmatrix}=\begin{bmatrix}2.5 & 1.5\cr 1.5 & 2.5\end{bmatrix}$, $\det\mathbf{F}=6.25-2.25=4$ e $\mathbf{N}=4^{1/2}\,\mathbf{F}^{-1}=\begin{bmatrix}1.25 & -0.75\cr -0.75 & 1.25\end{bmatrix}$. Os dois pontos têm distância GK 4, embora suas distâncias euclidianas ao quadrado sejam 8 e 2, porque o grupo está esticado na diagonal.

</details>

> [!TIP]
> **Experimente** na [ferramenta 5, GK: a distância que se adapta](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#gk). Com alongamento 4 e rotação 0 você vê os números desta seção. Estique, gire, troque para a distância euclidiana e arraste o losango: a tabela mostra $u_1$ do FCM e do GK lado a lado, e a matriz $\mathbf{N}_1$ é recalculada na hora.

### 6.4 O GK em ação

Em dois grupos longos e paralelos, o FCM corta em esquerda e direita (ARI 0.00), enquanto o GK encontra as duas fileiras (ARI 1.00). As covariâncias que ele aprende, cerca de $\begin{bmatrix}4.51 & 0\cr 0 & 0.12\end{bmatrix}$ e $\begin{bmatrix}4.81 & 0.18\cr 0.18 & 0.15\end{bmatrix}$, são elipses horizontais compridas.

![GK animado](guide/figures/anim_gk_rows.gif)

*Figura 25. O GK partindo de um palpite ruim. As elipses começam redondas e inclinadas e, em poucas iterações, se esticam ao longo das duas fileiras.*

![GK e FCM](guide/figures/fig21_gk_vs_fcm_rows.png)

*Figura 26. Dois grupos longos e paralelos, em escala. À esquerda: FCM. À direita: GK, com as elipses das suas matrizes de covariância.*

### 6.5 Cuidados com o GK

O GK precisa de objetos suficientes em cada grupo para estimar uma forma: bem mais que $p+1$. Nos sete clientes ele desmorona. O grupo 1 fica só com A e B, cuja covariância $\begin{bmatrix}0.25 & -0.25\cr -0.25 & 0.25\end{bmatrix}$ tem determinante 0, porque dois pontos sempre estão numa reta, e C e D vão para o grupo 2. Versões melhoradas somam um pequeno múltiplo da identidade a $\mathbf{F}_i$ ou limitam a razão entre seu maior e seu menor autovalor (Babuška et al., 2002).

O volume fixo ($\rho_i=1$) dificulta o ajuste de grupos de tamanhos muito diferentes. Cada iteração inverte uma matriz $p\times p$ por grupo, e com muitas variáveis (30 nos dados de câncer de mama da parte 9) as estimativas ficam instáveis. Por fim, o `methods/GK.py` monta as primeiras covariâncias a partir de uma tabela de pertinências aleatória; fixe a semente do numpy se quiser repetir uma execução exatamente.

---

## 7. Multivariate Fuzzy C-Means (MFCM)

### 7.1 Uma pertinência por grupo e por variável

O FCM dá uma pertinência para cada objeto e grupo. Só que as variáveis de um objeto podem contar histórias diferentes: um cliente pode parecer do grupo 1 pelas visitas e do grupo 2 pelo gasto. O MFCM (Pimentel e de Souza, 2013) calcula uma pertinência para cada objeto, grupo e variável, $u_{ijv}$, que se lê "o quanto o objeto $j$ pertence ao grupo $i$ segundo a variável $v$".

Daí saem três regras. Para cada objeto, todas as suas $k\cdot p$ pertinências dividem um total de 1. Somando-as nas variáveis, obtemos a pertinência usual a cada grupo, $u_{ij}=\sum_v u_{ijv}$. E cada coordenada de um protótipo é calculada com seus próprios pesos, as pertinências daquela variável. O resultado responde a duas perguntas de uma vez: a qual grupo, e por causa de qual variável.

### 7.2 Fórmulas

A distância por variável e o critério:

```math
d_{ijv}=\left(x_{jv}-y_{iv}\right)^2 \qquad \text{(M1)}
```

```math
J=\sum_{i=1}^{k}\sum_{j=1}^{n}\sum_{v=1}^{p}u_{ijv}^{\,m}\,d_{ijv}
\quad\text{com}\quad\sum_{i=1}^{k}\sum_{v=1}^{p}u_{ijv}=1 \qquad \text{(M2)}
```

A pertinência tem a forma de (F2), mas a disputa é entre todos os $k\cdot p$ pares de grupo e variável:

```math
u_{ijv}=\left[\sum_{h=1}^{k}\sum_{w=1}^{p}\left(\frac{d_{ijv}}{d_{hjw}}\right)^{\frac{1}{m-1}}\right]^{-1} \qquad \text{(M3)}
```

Cada coordenada de um protótipo é uma média ponderada daquela variável sozinha:

```math
y_{iv}=\frac{\sum_{j=1}^{n}u_{ijv}^{\,m}\,x_{jv}}{\sum_{j=1}^{n}u_{ijv}^{\,m}} \qquad \text{(M4)}
```

e a pertinência a cada grupo é a soma nas variáveis:

```math
u_{ij}=\sum_{v=1}^{p}u_{ijv} \qquad \text{(M5)}
```

Com $m=2$, (M3) volta a ser uma divisão proporcional ao inverso das distâncias: $u_{ijv}=(1/d_{ijv})/\sum_{h}\sum_{w}(1/d_{hjw})$. O algoritmo e a regra de parada são os do FCM: distâncias (M1), pertinências (M3), protótipos (M4) e critério (M2), até $\lvert J(t)-J(t-1)\rvert<\varepsilon$.

### 7.3 Iteração 1 à mão

Mesmos clientes, mesmo início ($\mathbf{y}_1=A=(1,2)$, $\mathbf{y}_2=C=(3,3)$), $m=2$. Agora cada cliente tem quatro distâncias, uma para cada par de grupo e variável. Para D $=(4,4)$:

```math
d_{1D1}=(4-1)^2=9,\quad d_{1D2}=(4-2)^2=4,\quad d_{2D1}=(4-3)^2=1,\quad d_{2D2}=(4-3)^2=1
```

Os inversos das distâncias são $1/9=0.111$, $1/4=0.25$, 1 e 1, que somam 2.361. Dividindo cada um pelo total,

```math
u_{1D1}=\frac{0.111}{2.361}=0.047,\quad u_{1D2}=\frac{0.25}{2.361}=0.106,\quad u_{2D1}=\frac{1}{2.361}=0.424,\quad u_{2D2}=0.424
```

então $u_{1D}=0.047+0.106=0.153$ e $u_{2D}=0.424+0.424=0.847$. Para B $=(2,1)$ as quatro distâncias são 1, 1, 1 e 4, os inversos 1, 1, 1 e 0.25 (total 3.25), então três pertinências de B valem $4/13=0.308$ e uma vale $1/13=0.077$. A está em cima de $\mathbf{y}_1$ nas duas variáveis e divide a pertinência igualmente entre elas, 0.5 e 0.5; C faz o mesmo com $\mathbf{y}_2$.

| Cliente | $d_{1j1}$ | $d_{1j2}$ | $d_{2j1}$ | $d_{2j2}$ | $u_{1j1}$ | $u_{1j2}$ | $u_{2j1}$ | $u_{2j2}$ | $u_{1j}$ | $u_{2j}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 4 | 1 | 0.500 | 0.500 | 0 | 0 | 1.000 | 0.000 |
| B | 1 | 1 | 1 | 4 | 0.308 | 0.308 | 0.308 | 0.077 | 0.615 | 0.385 |
| C | 4 | 1 | 0 | 0 | 0 | 0 | 0.500 | 0.500 | 0.000 | 1.000 |
| D | 9 | 4 | 1 | 1 | 0.047 | 0.106 | 0.424 | 0.424 | 0.153 | 0.847 |
| E | 25 | 9 | 9 | 4 | 0.078 | 0.217 | 0.217 | 0.488 | 0.295 | 0.705 |
| F | 36 | 9 | 16 | 4 | 0.062 | 0.246 | 0.138 | 0.554 | 0.308 | 0.692 |
| G | 36 | 16 | 16 | 9 | 0.105 | 0.237 | 0.237 | 0.421 | 0.342 | 0.658 |

A ordem dos índices é grupo $i$, cliente $j$, variável $v$, com variável 1 = visitas e variável 2 = gasto.

Cada coordenada de protótipo (M4) usa sua própria coluna de pesos. A coordenada de visitas do protótipo 1 usa os quadrados da coluna $u_{1j1}$: A 0.2500, B 0.0947, C 0, D 0.0022, E 0.0061, F 0.0038, G 0.0111.

```math
y_{11}=\frac{0.2500\cdot1+0.0947\cdot2+0\cdot3+0.0022\cdot4+0.0061\cdot6+0.0038\cdot7+0.0111\cdot7}{0.2500+0.0947+0+0.0022+0.0061+0.0038+0.0111}=\frac{0.5889}{0.3679}=1.601
```

Da mesma forma, $y_{12}=2.914$, $y_{21}=3.815$ e $y_{22}=4.546$. Compare com os primeiros protótipos do FCM, $(2.190, 2.255)$ e $(4.817, 4.204)$: no MFCM, as duas coordenadas de um protótipo são puxadas por clientes diferentes. O critério é $J(1)=8.69$.

### 7.4 Depois da convergência

O MFCM para em $t=16$, quando $\lvert J(16)-J(15)\rvert=0.000099<0.0001$. Algumas das iterações:

| $t$ | $\mathbf{y}_1$ | $\mathbf{y}_2$ | $J(t)$ | $\lvert J(t)-J(t-1)\rvert$ |
| --- | --- | --- | --- | --- |
| 1 | (1.601, 2.914) | (3.815, 4.546) | 8.6884 | - |
| 2 | (1.669, 2.992) | (4.071, 5.200) | 2.2028 | 6.48556 |
| 3 | (1.682, 2.930) | (4.009, 5.275) | 1.0246 | 1.17824 |
| 4 | (1.706, 2.907) | (4.005, 5.293) | 0.9955 | 0.02903 |
| 8 | (1.768, 2.858) | (4.004, 5.299) | 0.9889 | 0.00069 |
| 12 | (1.798, 2.827) | (4.004, 5.299) | 0.9876 | 0.00021 |
| 16 | (1.816, 2.805) | (4.004, 5.299) | 0.9870 | 0.000099 |

As pertinências finais:

| Cliente | $u_{1j1}$ (g1, visitas) | $u_{1j2}$ (g1, gasto) | $u_{2j1}$ (g2, visitas) | $u_{2j2}$ (g2, gasto) | $u_{1j}$ | $u_{2j}$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.467 | 0.470 | 0.034 | 0.028 | 0.937 | 0.063 |
| B | 0.979 | 0.011 | 0.009 | 0.002 | 0.990 | 0.010 |
| C | 0.024 | 0.936 | 0.034 | 0.006 | 0.960 | 0.040 |
| D | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| E | 0.005 | 0.018 | 0.021 | 0.956 | 0.023 | 0.977 |
| F | 0.003 | 0.018 | 0.010 | 0.969 | 0.021 | 0.979 |
| G | 0.016 | 0.043 | 0.049 | 0.892 | 0.059 | 0.941 |

![Pertinências do MFCM](guide/figures/fig22_mfcm_toy_memberships.png)

*Figura 27. As pertinências por variável do MFCM na iteração 1 e depois da convergência. As duas colunas à direita de cada painel são as somas, as pertinências usuais $u_{1j}$ e $u_{2j}$.*

### 7.5 Como ler uma pertinência: peso vezes voto

Cada pertinência por variável pode ser dividida em dois números fáceis de interpretar:

```math
u_{ijv}=w_{jv}\cdot\pi_{ijv},\qquad
w_{jv}=\sum_{h=1}^{k}u_{hjv},\qquad
\pi_{ijv}=\frac{u_{ijv}}{w_{jv}} \qquad \text{(M6)}
```

O peso $w_{jv}$ é a parte da pertinência do objeto $j$ que passa pela variável $v$: o quanto aquela variável fala alto por esse objeto. Os pesos de um objeto somam 1. O voto $\pi_{ijv}$ diz para qual grupo a variável $v$, sozinha, aponta; os votos de uma variável somam 1 nos grupos. Uma conta curta com (M3) mostra que o voto é simplesmente a pertinência do FCM calculada só com aquela variável:

```math
\pi_{ijv}=\frac{(1/d_{ijv})^{1/(m-1)}}{\sum_{h=1}^{k}(1/d_{hjv})^{1/(m-1)}}
```

Tome o cliente D na iteração 1. Suas visitas estão a 9 do protótipo 1 e a 1 do protótipo 2, então as visitas votam $1/(1+9)=0.1$ no grupo 1 e 0.9 no grupo 2. Seu gasto está a 4 e a 1, então o gasto vota $1/(1+4)=0.2$ e 0.8. Os pesos são $w_{D1}=0.047+0.424=0.471$ para visitas e $w_{D2}=0.106+0.424=0.529$ para gasto. As duas variáveis votam principalmente no grupo 2 e falam com pesos parecidos, então D termina com $u_{2D}=0.471\cdot0.9+0.529\cdot0.8=0.847$.

Uma variável ganha peso grande quando o objeto está perto de algum protótipo naquela variável, seja de que grupo for. Ela vota forte no grupo $i$ quando o objeto está bem mais perto do protótipo $i$ do que dos outros naquela variável. Depois da convergência, os pesos explicam cada cliente:

| Cliente | Grupo | Peso das visitas | Peso do gasto | Leitura |
| --- | --- | --- | --- | --- |
| A | 1 | 0.501 | 0.499 | as duas variáveis prendem A ao grupo 1 |
| B | 1 | 0.988 | 0.012 | B pertence ao grupo 1 por causa das visitas |
| C | 1 | 0.058 | 0.942 | C pertence ao grupo 1 por causa do gasto |
| D | 2 | 1.000 | 0.000 | D pertence ao grupo 2 por causa das visitas |
| E | 2 | 0.026 | 0.974 | E pertence ao grupo 2 por causa do gasto |
| F | 2 | 0.013 | 0.987 | idem |
| G | 2 | 0.065 | 0.935 | idem |

Por que a variável visitas leva tudo no caso de D? A coordenada de visitas do protótipo 2 se fixou em 4.004, em cima das 4 visitas de D. Uma distância quase zero dá um inverso quase infinito, então em (M3) esse único par de grupo e variável leva quase toda a pertinência de D. A coordenada de gasto do protótipo 2 se fixou em 5.30, entre os gastos de E, F e G, e é por isso que o gasto carrega as pertinências deles.

> [!TIP]
> **Experimente** na [ferramenta 6, MFCM: peso e voto](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm). Mova o cliente novo pelo plano e acompanhe as quatro barras $u_{ijv}$ e o bloco de peso vezes voto. Ponha o losango sobre uma das linhas finas que marcam as coordenadas dos protótipos: aquela variável leva quase toda a pertinência. Troque o fundo para FCM e compare círculos com cruzes, ou volte para $t=1$ e confira o cliente D.

### 7.6 Dois resumos para cada grupo: as matrizes A e V

Com muitos objetos precisamos de um resumo por grupo. Dois são úteis, e respondem a perguntas diferentes.

A matriz de participação $A=[a_{iv}]$ diz por onde passa a pertinência do grupo $i$:

```math
a_{iv}=\frac{\sum_{j=1}^{n}u_{ijv}}{\sum_{j=1}^{n}\sum_{w=1}^{p}u_{ijw}} \qquad \text{(M7)}
```

Cada linha de $A$ soma 1. Esta é a matriz calculada por `compute_aij` em `methods/MFCM.py`. Para os sete clientes, o grupo 1 é sustentado metade pelas visitas e metade pelo gasto ($a_{11}=0.50$, $a_{12}=0.50$), e o grupo 2 principalmente pelo gasto ($a_{21}=0.29$, $a_{22}=0.71$).

A matriz de votos $V=[\bar{\pi}_{iv}]$ diz o quanto cada variável aponta os membros do grupo $i$ para o próprio grupo. É a média dos votos entre os objetos cuja maior pertinência é o grupo $i$:

```math
\bar{\pi}_{iv}=\frac{1}{\lvert G_i\rvert}\sum_{j\in G_i}\pi_{ijv} \qquad \text{(M8)}
```

em que $G_i$ é o conjunto de objetos atribuídos ao grupo $i$. Um valor perto de 1 quer dizer "sozinha, esta variável já diz que esses objetos pertencem aqui". Um valor perto de $1/k$ quer dizer "esta variável não distingue os grupos".

As duas matrizes podem discordar, e a diferença é informativa. $A$ acompanha as variáveis em que os objetos ficam perto de uma coordenada de protótipo, que podem ser variáveis que separam os grupos ou apenas variáveis em que muitos objetos têm o mesmo valor. $V$ acompanha as variáveis que separam os grupos. Leia $A$ para saber o que sustenta um grupo no cálculo do próprio MFCM, e $V$ para saber o que o distingue dos outros. A seção 9.1 mostra as duas em flores de verdade.

### 7.7 Cuidados

As pertinências do MFCM seguem variáveis isoladas. Um objeto que coincide bem com um protótipo numa variável pertence a esse grupo com grau alto, não importa o que digam suas outras variáveis. Essa é a força do MFCM quando os grupos são definidos por uma variável cada (seção 8.4), e é também o que desenha as cruzes nos seus mapas de pertinência (seção 8.3).

Uma coordenada de protótipo é uma média ponderada dos objetos que aquela variável explica, não a média simples do grupo. Com poucos objetos ela pode cair em cima de um único objeto, como aconteceu com D.

Variáveis com poucos valores distintos, como atributos 0/1, combinam mal com o método. Uma coordenada de protótipo pode cair exatamente num desses valores, muitas distâncias zeram ao mesmo tempo, e as pertinências de todos esses objetos se dividem igualmente entre os pares empatados, o que não traz informação nenhuma.

---

## 8. Comparando as pertinências de FCM, GK e MFCM

### 8.1 Como pontuar um resultado: ARI e índice de Rand fuzzy

Quando as classes verdadeiras são conhecidas, podemos fazer duas perguntas. A partição rígida está certa? O Adjusted Rand Index (ARI) compara os grupos dados pelas maiores pertinências com as classes: 1 quer dizer partições idênticas, e valores perto de 0 querem dizer que não é melhor que o acaso. Os graus de pertinência estão certos? O índice de Rand fuzzy (FR) compara as próprias pertinências com as classes, um par de objetos por vez.

Para dois objetos $a$ e $b$ com vetores de pertinência $\mathbf{u}_a=(u_{1a},\dots,u_{ka})$ e $\mathbf{u}_b$, o grau em que o agrupamento os põe juntos é

```math
E_{ab}=1-\frac{\lVert\mathbf{u}_a-\mathbf{u}_b\rVert^2}{k} \qquad \text{(R1)}
```

As classes dão $E_{ab}=1$ quando os dois objetos são da mesma classe e $1-2/k$ quando não são, o valor que duas pertinências rígidas diferentes dariam. O FR tira a média da concordância em todos os pares:

```math
FR=1-\frac{1}{n(n-1)/2}\sum_{a \lt b}\left\lvert E_{ab}^{\text{agrupamento}}-E_{ab}^{\text{classes}}\right\rvert \qquad \text{(R2)}
```

Isso segue a ideia de Hüllermeier et al. (2012), e o Clustering-py a implementa como `FR_Index` em `metrics.py`. O FR só chega a 1 quando as pertinências são ao mesmo tempo nítidas e corretas, então pertinências corretas mas hesitantes pontuam menos.

**FR à mão.** Três objetos: $a$ e $b$ na classe 1, $c$ na classe 2, $k=2$, com pertinências $\mathbf{u}_a=(0.9,0.1)$, $\mathbf{u}_b=(0.7,0.3)$ e $\mathbf{u}_c=(0.2,0.8)$.

| Par | Mesma classe? | $\lVert\mathbf{u}_a-\mathbf{u}_b\rVert^2$ | $E^{\text{agrupamento}}$ | $E^{\text{classes}}$ | Discordância |
| --- | --- | --- | --- | --- | --- |
| $a,b$ | sim | $0.2^2+0.2^2=0.08$ | $1-0.08/2=0.96$ | 1 | 0.04 |
| $a,c$ | não | $0.7^2+0.7^2=0.98$ | $1-0.98/2=0.51$ | 0 | 0.51 |
| $b,c$ | não | $0.5^2+0.5^2=0.50$ | $1-0.50/2=0.75$ | 0 | 0.75 |

$FR=1-(0.04+0.51+0.75)/3=0.567$. Pertinências nítidas e corretas, $(1,0)$, $(1,0)$ e $(0,1)$, dariam 1. A resposta que não se compromete com nada, $(0.5,0.5)$ para todos, dá 0.333. Compare todo FR com essa linha de base uniforme: um método que não a supera não aprendeu nada sobre as classes.

> [!TIP]
> **Experimente** na [ferramenta 7, índice de Rand fuzzy](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fr). Mexa nas pertinências dos três objetos e acompanhe a tabela de pares. O exemplo "correto e hesitante" mostra um caso com ARI 1 e FR 0.573.

### 8.2 Os sete clientes

Aqui não há classes verdadeiras, então apenas comparamos as pertinências ao grupo 1, o grupo de A, B e C.

| Cliente | K-means | FCM | GK | MFCM |
| --- | --- | --- | --- | --- |
| A | 1 | 0.967 | 1.000 | 0.937 |
| B | 1 | 0.965 | 1.000 | 0.990 |
| C | 1 | 0.923 | 0.000 | 0.960 |
| D | 0 | 0.528 | 0.000 | 0.000 |
| E | 0 | 0.012 | 0.000 | 0.023 |
| F | 0 | 0.011 | 0.000 | 0.021 |
| G | 0 | 0.023 | 0.000 | 0.059 |

![Comparação nos clientes](guide/figures/fig23_comparison_toy.png)

*Figura 28. Pertinência ao grupo 1 de cada cliente nos quatro métodos.*

O FCM é o único método que considera D indeciso. O GK desmorona pelo motivo da seção 6.5: sete pontos são poucos para estimar duas formas. O MFCM tem certeza sobre todo mundo, inclusive D, que ele põe no grupo 2 com certeza porque D coincide exatamente com o protótipo 2 nas visitas.

### 8.3 Onde FCM e GK se saem melhor: grupos definidos pela forma

A Figura 29 compara os três métodos em dois problemas sintéticos com dois grupos cada. A cor de fundo é a pertinência ao grupo 1 que um objeto novo receberia naquela posição (azul 1, cinza 0.5, laranja 0), e a linha preta é a fronteira $u_1=0.5$.

| Dados | FCM ARI / FR | GK ARI / FR | MFCM ARI / FR | FR da resposta uniforme |
| --- | --- | --- | --- | --- |
| dois grupos longos e paralelos | 0.00 / 0.50 | 1.00 / 0.90 | 0.67 / 0.78 | 0.50 |
| dois grupos redondos de dispersões diferentes | 0.98 / 0.88 | 0.98 / 0.86 | 0.46 / 0.70 | 0.50 |

![Mapas de pertinência](guide/figures/fig24_comparison_maps_synthetic.png)

*Figura 29. Mapas de pertinência, em escala. As pertinências do FCM caem em círculos em volta de cada protótipo, as do GK em elipses ajustadas a cada grupo, e as do MFCM ao longo de variáveis isoladas, o que desenha cruzes.*

Nos grupos paralelos, os círculos do FCM cortam no sentido errado, as elipses do GK acompanham as fileiras, e o MFCM acerta a maior parte de cada fileira, exceto perto das retas verticais que passam pelos seus protótipos, onde a primeira variável coincide e toma conta. Nos grupos redondos, que diferem nas duas variáveis juntas, FCM e GK concordam e as cruzes do MFCM o prejudicam.

Andar por uma reta através dos dados torna as diferenças concretas (Figura 30). Atravessando os grupos paralelos, GK e MFCM passam do grupo de baixo para o de cima, enquanto o FCM fica acima de 0.75 o caminho todo: ele não distingue as fileiras. Na reta que liga os dois grupos redondos, as três curvas se parecem.

![Perfis de pertinência](guide/figures/fig25_comparison_profiles.png)

*Figura 30. Pertinência ao grupo 1 ao longo de uma reta. À esquerda: a reta vertical $x=-3$ atravessando os grupos paralelos. À direita: a reta que liga os centros dos grupos redondos.*

### 8.4 Onde o MFCM se sai melhor: grupos definidos por uma variável

O MFCM rende mais quando os grupos diferem em uma única variável e as outras se espalham sem dizer nada sobre os grupos.

**Duas faixas finas e paralelas.** 200 objetos ficam perto da altura 0 e 100 objetos perto da altura $-0.17$ na variável 2, e os dois grupos se espalham uniformemente de $-6$ a 6 na variável 1. A variável 1 não carrega informação sobre os grupos; a variável 2 carrega toda. Em escala (faixa de cima da Figura 31), a distância entre os grupos é minúscula perto do espalhamento da variável 1.

| Método | ARI | FR | |
| --- | --- | --- | --- |
| FCM | -0.00 | 0.51 | abaixo da linha de base uniforme, 0.55 |
| GK | -0.00 | 0.51 | abaixo da linha de base uniforme |
| MFCM | 0.82 | 0.82 | encontra os dois grupos |

![O MFCM vence](guide/figures/fig26_mfcm_wins_two_rows.png)

*Figura 31. Em cima: os dados em escala. Embaixo: mapas de pertinência com o eixo vertical esticado para que as faixas apareçam. FCM e GK cortam em esquerda e direita; o MFCM separa as faixas.*

O FCM falha porque a variável 1 domina a distância euclidiana. O GK falha por um motivo mais sutil. Com duas faixas finas tão próximas, as metades esquerda e direita dos dados são elipses de volume quase igual ao das faixas, e as metades dão um critério um pouco menor (com pertinências rígidas, 93.8 para as metades contra 98.1 para as faixas), então o GK escorrega para as metades mesmo quando começa das faixas verdadeiras. O MFCM acerta porque cada objeto está muito perto do protótipo da sua faixa na variável 2, e em (M3) a variável 2 leva a maior parte da pertinência de cada objeto.

![MFCM animado](guide/figures/anim_mfcm_rows.gif)

*Figura 32. O MFCM nas duas faixas finas. À esquerda: cada objeto colorido pela sua pertinência ao grupo 1. À direita: a matriz de participação A, em que a variável 2 (escura) carrega de 95% a 98% dos dois grupos desde o início.*

A pertinência de quatro objetos nas pontas das duas faixas mostra a diferença (P1 e P2 são da faixa de cima, P3 e P4 da faixa de baixo):

| Objeto | Grupo real | FCM $u_1$ | GK $u_1$ | MFCM $u_1$ | $u_{1j1}$ | $u_{1j2}$ | $u_{2j1}$ | $u_{2j2}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 $(-5.02, -0.003)$ | 1 | 0.937 | 0.926 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P2 $(5.29, -0.003)$ | 1 | 0.056 | 0.077 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P3 $(-4.90, -0.141)$ | 2 | 0.942 | 0.900 | 0.067 | 0.000 | 0.067 | 0.000 | 0.933 |
| P4 $(5.16, -0.165)$ | 2 | 0.051 | 0.119 | 0.006 | 0.000 | 0.006 | 0.007 | 0.987 |

FCM e GK juntam P1 com P3 (esquerda) e P2 com P4 (direita). O MFCM junta P1 com P2 e P3 com P4, e suas pertinências por variável dão o motivo: quase toda a pertinência de cada objeto vem pela variável 2. A matriz de participação concorda, com $a_{12}=0.98$ e $a_{22}=0.95$, e os votos também. Sem nenhum rótulo, o MFCM informa que os dois grupos são definidos pela variável 2, que é como os dados foram construídos. Como a variável 1 carrega quase nada da pertinência, as coordenadas dos protótipos na variável 1 pouco importam: elas se fixam perto de 4.4 e 5.0 e capturam alguns objetos ali, que são as listras verticais finas nos mapas.

![Pertinências por variável do MFCM](guide/figures/fig27_mfcm_per_variable_two_rows.png)

*Figura 33. À esquerda: mapas das quatro pertinências por variável $u_{ijv}$ (eixo vertical esticado). O grupo 1 é reconhecido pela variável 2 ao longo da sua faixa, o grupo 2 pela variável 2 ao longo da sua, e a variável 1 só importa em duas linhas verticais finas. À direita: de onde vem a pertinência de P1 a P4, e a matriz de participação A.*

> [!TIP]
> **Experimente** na [ferramenta 8, onde o MFCM vence](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm-vence). Os três métodos rodam no seu navegador com os mesmos inícios. Diminua o espalhamento da variável 1 até o FCM também acertar, ou engrosse as faixas até ninguém conseguir separá-las, e acompanhe o ARI, o FR e a matriz A do MFCM.

**Três faixas finas e paralelas.** A mesma ideia com três grupos de 200, 100 e 50 objetos, bem espalhados em $x$ (desvios padrão 2.8, 2.5 e 2.2), estreitos em $y$ (0.05, 0.04 e 0.04) e separados só em $y$ (médias 0, $-0.13$ e 0.11). Numa amostra, com 40 inícios aleatórios:

| Método | ARI | FR |
| --- | --- | --- |
| FCM | -0.00 | 0.66 |
| GK | 0.40 | 0.72 |
| MFCM | 0.56 | 0.80 |

A linha de base uniforme é FR = 0.62. A matriz de participação do MFCM dá à variável $y$ entre 0.93 e 0.96 da pertinência de cada grupo.

![MFCM em três faixas](guide/figures/fig28_mfcm_wins_d3.png)

*Figura 34. Três faixas finas (eixo vertical esticado). O FCM corta por $x$; GK e MFCM seguem $y$, o MFCM com mais fidelidade.*

Uma amostra pode ser sorte, então repetimos os dois experimentos em 20 amostras novas de cada tipo, com 15 inícios aleatórios por execução. A tabela dá a média e, entre parênteses, o desvio padrão.

| Dados | FCM ARI / FR | GK ARI / FR | MFCM ARI / FR |
| --- | --- | --- | --- |
| duas faixas finas | 0.00 (0.00) / 0.52 (0.00) | 0.09 (0.25) / 0.54 (0.08) | 0.76 (0.05) / 0.81 (0.02) |
| três faixas finas | -0.01 (0.01) / 0.66 (0.00) | 0.39 (0.09) / 0.72 (0.02) | 0.50 (0.03) / 0.79 (0.01) |

O MFCM vence nas duas medidas nos dois cenários, e seus resultados variam pouco de amostra para amostra. O GK às vezes encontra as duas faixas (daí seu desvio padrão grande ali), mas em geral não.

### 8.5 O que molda as pertinências de cada método

| | FCM | GK | MFCM |
| --- | --- | --- | --- |
| distância | euclidiana ao quadrado (K1) | uma distância adaptativa por grupo (G3) | uma diferença ao quadrado por variável (M1) |
| forma dos mapas de pertinência | círculos | elipses de qualquer orientação | cruzes ao longo de variáveis isoladas |
| o que aprende | protótipos | protótipos e covariâncias | protótipos, coordenada por coordenada |
| funciona melhor quando | os grupos são redondos e de tamanho parecido | os grupos são alongados ou inclinados, com dados suficientes | cada grupo é definido por uma variável e as outras se espalham |
| o que conta ao analista | o quanto cada objeto é ambíguo | também a forma de cada grupo | também qual variável prende cada objeto ao seu grupo |
| tem dificuldade com | grupos alongados, variáveis sem normalizar | grupos pequenos, muitas variáveis | grupos definidos por várias variáveis juntas, variáveis com poucos valores distintos |

---

## 9. Dados reais

### 9.1 Lendo o MFCM nas flores Iris

A Iris tem quatro medidas de 150 flores: comprimento e largura da sépala, comprimento e largura da pétala, todas em centímetros. Os botânicos sabem (e a Figura 5 mostrou) que as pétalas separam bem as espécies e as sépalas não. As pertinências do MFCM conseguem dizer a mesma coisa sem ver as espécies? Rodamos o MFCM com $k=3$ nos z-scores das quatro medidas, ficando com o melhor de 50 inícios aleatórios.

| Método | ARI | FR |
| --- | --- | --- |
| FCM | 0.63 | 0.76 |
| MFCM | 0.46 | 0.81 |

A linha de base uniforme é FR = 0.55. As duas medidas discordam aqui. Os grupos rígidos do FCM coincidem mais com as espécies, enquanto as pertinências do MFCM, mais decididas, pontuam mais no FR. A Figura 35 mostra as duas matrizes-resumo do MFCM e como as espécies se distribuem nos seus grupos.

![MFCM na Iris, matrizes](guide/figures/fig_iris_mfcm_matrices.png)

*Figura 35. À esquerda: a matriz de participação A. No meio: a matriz de votos V. À direita: quantas flores de cada espécie caem em cada grupo do MFCM.*

O grupo 1 reúne 44 das 50 setosas. Sua matriz de participação põe a maior parte da pertinência na largura da pétala (0.48) e no comprimento da pétala (0.29), e seus votos são mais altos no comprimento da pétala (0.90), na largura da pétala (0.86) e no comprimento da sépala (0.83), com a largura da sépala bem atrás (0.23). Isso concorda com o que se sabe da planta: a setosa tem pétalas pequenas, com cerca de 1.5 cm de comprimento contra 4 a 6 cm nas outras duas espécies, e uma largura de sépala que se sobrepõe à delas. O grupo 2, com 35 versicolor e 12 virginica, também é explicado pelas pétalas, com votos de 0.85 no comprimento e 0.73 na largura da pétala.

O grupo 3 conta outra história. Sua pertinência passa principalmente pela largura da sépala ($a_{32}=0.51$), que também é seu voto mais forte (0.84). Esse grupo junta flores de largura de sépala parecida: 37 virginica, 9 versicolor e 6 setosa. Sabendo que a largura da sépala não separa as espécies, um analista que lê A não confiaria nesse grupo como espécie, e teria razão em duvidar. Nesse sentido a matriz é útil mesmo quando o agrupamento é imperfeito: ela mostra em que o agrupamento se baseia.

A divisão em peso e voto da seção 7.5 explica flores individuais (Figura 36). Cada barra tem um bloco por variável. A largura do bloco é o peso $w_{jv}$, e suas cores são os votos da variável nos três grupos.

![MFCM na Iris, flores](guide/figures/fig_iris_mfcm_flowers.png)

*Figura 36. De onde vem a pertinência de quatro flores.*

A flor 1, uma setosa com largura de pétala de 0.2 cm, tem toda a pertinência na largura da pétala, porque a coordenada de largura da pétala do protótipo 1 está em 0.2 cm, o valor mais comum nas setosas. A flor 51, uma versicolor, pertence ao grupo 2 pelo comprimento e pela largura da pétala, ambos votando no grupo 2 com 0.97 ou mais. A flor 78, também versicolor, é o caso interessante: suas pétalas votam no grupo 2 (0.98 no comprimento da pétala), mas sua largura de sépala de 3.0 cm coincide quase exatamente com a coordenada de largura da sépala do protótipo 3, então essa única variável leva 100% da pertinência e a flor vai para o grupo 3. A flor 101, uma virginica, pertence ao grupo 3 pelo comprimento da pétala e pelo comprimento da sépala.

> [!TIP]
> **Experimente** na [ferramenta 9, MFCM nas flores Iris](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#iris). Clique em qualquer flor para ver seu bloco de peso e voto, ou clique numa célula da matriz A para acender as flores cuja pertinência passa por ela. A célula do grupo 3 com a largura da sépala mostra de onde vem o grupo misturado.

### 9.2 Iris: duas espécies que se sobrepõem

As 100 flores de versicolor e virginica se sobrepõem no comprimento e na largura da pétala. Rodamos os três métodos com $k=2$, $m=2$ e 30 inícios aleatórios. As espécies só são usadas para pontuar, depois de associar cada grupo à espécie com que mais concorda.

| Método | ARI | FR | Acurácia | Flores com $0.4 \lt u_1 \lt 0.6$ |
| --- | --- | --- | --- | --- |
| FCM | 0.70 | 0.76 | 92% | 7 |
| GK | 0.40 | 0.67 | 82% | 6 |
| MFCM | 0.57 | 0.73 | 88% | 3 |

A linha de base uniforme é FR = 0.50. O FCM se ajusta melhor, porque as duas espécies formam duas nuvens mais ou menos redondas. O GK estica um grupo ao longo da cauda diagonal dos dados, uma forma que não corresponde às espécies. A matriz de participação do MFCM dá à largura da pétala de 0.63 a 0.65 da pertinência dos dois grupos, contra 0.35 a 0.37 para o comprimento da pétala.

![Iris, dois grupos](guide/figures/fig29_iris_two_groups.png)

*Figura 37. Versicolor (círculos) e virginica (triângulos), em escala. As cores são os grupos encontrados por cada método.*

### 9.3 Câncer de mama (WDBC), 30 variáveis

Os dados Wisconsin Diagnostic Breast Cancer descrevem 569 pacientes por 30 medidas de núcleos celulares (raio, textura, perímetro e outras). O diagnóstico, 357 benignos e 212 malignos, não é dado aos algoritmos. As variáveis têm escalas muito diferentes, então cada uma é convertida em z-score. Usamos $k=2$, $m=2$ e 20 inícios aleatórios.

| Método | ARI | FR | Acurácia | Pacientes com $0.4 \lt u \lt 0.6$ |
| --- | --- | --- | --- | --- |
| FCM | 0.68 | 0.63 | 91.4% | 59 |
| GK | 0.41 | 0.55 | 82.1% | 309 |
| MFCM | 0.04 | 0.54 | 60.5% | 40 |

A linha de base uniforme é FR = 0.53. O FCM separa bem os dois diagnósticos, e seus 59 pacientes incertos ficam na fronteira entre eles (Figura 39), que são os casos que um especialista gostaria de rever. O GK precisa estimar duas matrizes de covariância $30\times30$, com 465 números cada, a partir de 569 pacientes, e suas pertinências se acumulam em volta de 0.5. As pertinências do MFCM se acumulam em 0 e 1, mas as duas pilhas misturam os dois diagnósticos. Aqui o diagnóstico depende de muitas variáveis juntas, a situação apontada como ponto fraco do MFCM na seção 8.5.

![Pertinências na WDBC](guide/figures/fig30_wdbc_memberships.png)

*Figura 38. Distribuição da pertinência ao grupo "tipo maligno", colorida pelo diagnóstico real.*

![WDBC em componentes principais](guide/figures/fig31_wdbc_pca_fcm.png)

*Figura 39. As 30 variáveis projetadas em duas componentes principais, em escala. À esquerda: diagnóstico real. À direita: pertinências do FCM, com os pacientes incertos circulados.*

Agrupamento não é diagnóstico. As pertinências descrevem o quanto os pacientes se parecem nas variáveis medidas. Elas podem apontar os casos que merecem um olhar mais atento, mas as conclusões precisam do especialista e de outras evidências (etapa 6).

---

## 10. Das fórmulas ao código

### 10.1 Os mesmos símbolos no texto e no código

| Texto | Significado | `methods/FCM.py`, `GK.py`, `MFCM.py` | `guide/code/clustering_basics.py` |
| --- | --- | --- | --- |
| $\mathbf{x}_j$ | objeto $j$ (linha $j$ dos dados) | `data[j]` | `X[j]` |
| $n$, $p$ | números de objetos e de variáveis | `data.shape` (`nObj`, `nVar`) | `X.shape` |
| $k$ | número de grupos | `len(centers)` (`nProt`, `c`) | `len(Y0)` |
| primeiros protótipos | $k$ objetos sorteados | `centers`, os índices das linhas | `Y0`, as coordenadas |
| $\mathbf{y}_i$ | protótipo do grupo $i$ | `P[i]` | `Y[i]` |
| $m$ | fuzzificador | `parM` | `m` |
| $d_{ij}$ (K1) ou $d_{\mathbf{N}_i}$ (G3) | distância ao quadrado | `D[j, i]` | `D[j, i]` |
| $u_{ij}$ | pertinência | `U[j, i]` (MFCM: `memb[j, i]`) | `U[j, i]` |
| $J$ | critério (F1, M2) | `J` | `J` |
| $\varepsilon$ | tolerância de parada (F4) | `0.0001` no FCM e no MFCM, `tol=1e-6` no GK | `eps=1e-4` |
| $T$ | número máximo de iterações | `maxIteration = 100`, `max_iter=100`, `max_iteration = 100` | `max_iter=100` |
| $t$ | contador de iterações | `count` | `t`, `iterations` |
| $\mathbf{F}_i$ (G1) | covariância fuzzy do grupo $i$ | `M[i]` em `GK.py` | `F[i]` |
| $\mathbf{N}_i$ (G2) | matriz da norma do GK no grupo $i$ | montada dentro de `update_distances_mahalanobis` | `A[i]` |
| $d_{ijv}$ (M1) | distância por variável | `D[v][j, i]` em `MFCM.py` | `Dv[j, i, v]` |
| $u_{ijv}$ (M3) | pertinência por variável | `Ubefore[v][j, i]` em `MFCM.py` | `Uv[j, i, v]` |
| $u_{ij}=\sum_v u_{ijv}$ (M5) | pertinência do MFCM | `memb[j, i]` (`aggregate_matrix`) | `U[j, i]` |
| $w_{jv}$, $\pi_{ijv}$ (M6) | peso e voto | | `votes(Uv)` |
| $A=[a_{iv}]$ (M7) | matriz de participação | `compute_aij(memberships)` em `MFCM.py` | `share_matrix(Uv)` |
| $V$ (M8) | matriz de votos | | `vote_matrix(Uv)` |
| rótulos rígidos | maior pertinência | `L` (a partir de 1 no FCM, de 0 no GK e no MFCM) | `labels` |
| FR (R2) | índice de Rand fuzzy | `FR_Index(U, ref)` em `metrics.py` | `fuzzy_rand(U, ref)` em `make_figures.py` |

A ordem dos índices se inverte entre o texto e o código. O texto escreve $u_{ij}$ com o grupo primeiro. O código guarda `U[j, i]`, com uma linha por objeto, como `data`, e uma coluna por grupo. O mesmo vale para `D`. Em `MFCM.py`, as quantidades por variável são listas com uma matriz $n\times k$ por variável, então `D[v][j, i]` é $d_{ijv}$. `compute_aij` devolve um array $k\times p$ cuja linha $i$ é a linha $i$ de $A$.

No código do guia, a matriz da norma do GK se chama `A[i]` por herança dos artigos; no texto ela é $\mathbf{N}_i$, e $A$ fica reservada para a matriz de participação do MFCM.

### 10.2 Os laços do repositório, com as equações

Os laços abaixo foram copiados do repositório. Só os comentários, que nomeiam as equações deste guia, foram acrescentados.

FCM, em `methods/FCM.py`:

```python
P = initializePrototypes(data, centers)        # y_i: os objetos listados em `centers`
while abs(Jbefore - J) > 0.0001 and count < maxIteration:   # (F4)
    count += 1                                 # t <- t + 1
    D = updateDistances(data, P)               # (K1)  D[j, i] = d_ij
    U = updateMembership(D, parM)              # (F2)  U[j, i] = u_ij
    P = updatePrototypes(data, U, parM)        # (F3)  P[i] = y_i
    Jbefore = J
    J = updateCriterion(U, D, parM)            # (F1)  J
    Ubefore = U                                # pertinências devolvidas no fim
```

O laço roda enquanto $\lvert J(t)-J(t-1)\rvert>\varepsilon$, com $\varepsilon=0.0001$, e $t \lt T$, em que $T=100$ é `maxIteration`. É a regra de parada (F4) lida ao contrário. `updateMembership` soma $10^{-7}$ a cada distância antes de dividir, o que resolve os objetos que estão exatamente em cima de um protótipo.

GK, em `methods/GK.py`, tem os passos do FCM mais o passo da covariância:

```python
while count < max_iter:                              # T = max_iter = 100
    count += 1
    M = update_matrix_covariance(data, P, U, parM)   # (G1)  M[i] = F_i
    D = update_distances_mahalanobis(data, P, M)     # (G2) + (G3)
    U_new = update_membership(D, parM)               # (F2) com distâncias GK
    P = update_prototypes(data, U_new, parM)         # (F3)
    J_new = update_criterion(U_new, D, parM)         # (F1) com distâncias GK
    if abs(J_new - J) < tol:                         # (F4), eps = tol = 1e-6
        break
    U, J = U_new, J_new
```

Dentro de `update_distances_mahalanobis`, para cada grupo `k`:

```python
matrix = (M[k] + M[k].T) / 2.0                        # F_i, exatamente simétrica
epsilon = 1e-8
matrix = matrix + epsilon * np.eye(matrix.shape[0])   # pequeno reforço: F_i invertível
cov_inv = np.linalg.pinv(matrix)                      # F_i^(-1)
cov_det = np.linalg.det(matrix)                       # det(F_i)
dif = data - P[k]                                     # x_j - y_i, todos os objetos
# (G2) + (G3) com rho_i = 1:  (x_j - y_i)^T [det(F_i)^(1/p) F_i^(-1)] (x_j - y_i)
D[:, k] = np.einsum('ij,jk,ik->i', dif, cov_inv, dif) * (cov_det ** (1 / nVar))
```

MFCM, em `methods/MFCM.py`:

```python
while Jbefore - J > 0.0001 and count < max_iteration:   # (F4)
    count += 1
    D = update_distances(data, P)              # (M1)  D[v][j, i] = d_ijv
    U = update_membership(D, parM)             # (M3)  U[v][j, i] = u_ijv
    P = update_prototypes(data, U, parM)       # (M4)  P[i, v] = y_iv
    Jbefore = J
    J = update_criterion(U, D, parM)           # (M2)
    Ubefore = U

M = np.ones((len(centers), data.shape[1]))     # o mesmo peso para toda variável
memb = aggregate_matrix(Ubefore, M)            # (M5)  memb[j, i] = u_ij
```

`update_membership` devolve uma matriz $n\times k$ por variável, e para cada objeto os $k\cdot p$ valores somam 1, como (M2) exige. Como $J$ nunca aumenta, o laço do MFCM não precisa do valor absoluto usado no FCM. O mesmo arquivo tem `compute_aij(Ubefore)`, a matriz de participação $A$ de (M7). Passá-la para `aggregate_matrix` no lugar da matriz de uns dá uma versão de (M5) em que as pertinências de cada variável são ponderadas pela sua participação.

### 10.3 Rodando os exemplos

Na raiz do repositório, os sete clientes reproduzem as tabelas das seções 5.3 e 7.4:

```python
import numpy as np
from methods.FCM import FCM
from methods.MFCM import MFCM

X = np.array([[1, 2], [2, 1], [3, 3], [4, 4], [6, 5], [7, 5], [7, 6]], dtype=float)  # clientes A..G
centers = [0, 2]            # primeiros protótipos: clientes A e C (índices das linhas)

J, L, U, count, _ = FCM(X, centers, parM=2.0)
print(count, round(J, 4))   # 10 8.9915            -> seção 5.3
print(U.round(3))           # linhas A..G, colunas: grupos 1 e 2

J, L, memb, count, _ = MFCM(X, centers, parM=2.0)
print(count, round(J, 4))   # 16 0.987            -> seção 7.4
print(memb.round(3))        # u_ij, a soma de u_ijv nas variáveis
```

O `methods/MFCM.py` devolve só as pertinências somadas. Para ver $u_{ijv}$, os pesos e votos, as matrizes $A$ e $V$ e o histórico de cada iteração, use as implementações escritas para este guia:

```python
import sys; sys.path.insert(0, "guide/code")
from clustering_basics import mfcm, votes, share_matrix, vote_matrix
res = mfcm(X, X[[0, 2]], m=2.0)
print(res["Uv"].round(3))                 # Uv[j, i, v] = u_ijv, a tabela da seção 7.4
print(share_matrix(res["Uv"]).round(2))   # A, seção 7.6
w, pi = votes(res["Uv"])                  # pesos e votos, seção 7.5
```

Para refazer as figuras, as animações e o `guide/numbers.md` (os scripts precisam de numpy, scipy, matplotlib e Pillow, todos em `requirements.txt`, e leem `datasets/iris.txt` e `datasets/wdbc.data`):

```
python guide/code/make_figures.py                      # acrescente --skip-replication para pular o estudo de replicação, que é demorado
python guide/code/make_animations.py
```

Para gerar um PDF do guia com a mesma aparência do GitHub, instale o pacote `markdown` (`pip install markdown`), tenha o Edge ou o Chrome instalado e rode `python guide/code/build_pdf.py`; o arquivo sai em `guide/clustering_guide.pdf`.

As ferramentas interativas ficam em `docs/index.html`, uma página única em HTML e JavaScript, sem bibliotecas externas. Ela reimplementa K-means, FCM, GK e MFCM em poucas linhas cada, com as mesmas fórmulas deste guia, e traz embutido o resultado do MFCM na Iris calculado por `clustering_basics.py`. Para usá-la sem internet, basta abrir o arquivo no navegador.

### 10.4 Exercícios

<details>
<summary>1. K-means a partir de outro início</summary>

Rode o K-means nos sete clientes começando de $\mathbf{y}_1=B=(2,1)$ e $\mathbf{y}_2=E=(6,5)$. Quantas iterações leva, que grupos encontra e qual é o $J$?

Resposta: a primeira alocação já dá $\lbrace A,B,C\rbrace$ e $\lbrace D,E,F,G\rbrace$ (D: 13 contra 5). Os protótipos viram $(2,2)$ e $(6,5)$ com $J=12$, e a segunda iteração não muda nada. Ele para depois de 2 iterações com o resultado da seção 3.5. Confira na ferramenta 2 escolhendo B e E como início.

</details>

<details>
<summary>2. Pertinências com m = 2 e m = 3</summary>

Com os protótipos finais do K-means, $(2,2)$ e $(6,5)$, calcule as pertinências de C e D ao grupo 1 para $m=2$ e $m=3$.

Resposta: C tem $d_1=2$, $d_2=13$ e D tem $d_1=8$, $d_2=5$. Com $m=2$, $u_{1C}=13/15=0.867$ e $u_{1D}=5/13=0.385$. Com $m=3$ o expoente é $1/2$, então $u_{1C}=1/(1+\sqrt{2/13})=0.718$ e $u_{1D}=1/(1+\sqrt{8/5})=0.442$. Um $m$ maior puxa tudo para 0.5. Confira na ferramenta 3 pondo o losango em C ou em D.

</details>

<details>
<summary>3. Uma pertinência do MFCM à mão</summary>

Com o início da seção 7.3, calcule as quatro pertinências por variável do cliente E $=(6,5)$, depois seus pesos e votos.

Resposta: as distâncias são 25, 9, 9 e 4, os inversos 0.04, 0.111, 0.111 e 0.25 (total 0.512), então as pertinências são 0.078, 0.217, 0.217 e 0.488, com $u_{1E}=0.295$ e $u_{2E}=0.705$. Os pesos são $0.078+0.217=0.295$ para visitas e $0.217+0.488=0.705$ para gasto. As visitas votam $9/34=0.265$ no grupo 1, e o gasto vota $4/13=0.308$ no grupo 1.

</details>

<details>
<summary>4. FR de um agrupamento correto mas hesitante</summary>

Dois objetos da classe 1 têm pertinências $(0.8, 0.2)$, e um objeto da classe 2 tem $(0.2, 0.8)$. Calcule o FR.

Resposta: o primeiro par tem distância 0 e discordância 0. Cada par com o terceiro objeto tem $\lVert\cdot\rVert^2=0.6^2+0.6^2=0.72$, então $E=1-0.36=0.64$ e a discordância é 0.64. $FR=1-(0+0.64+0.64)/3=0.573$. Todo rótulo rígido está certo, mas as pertinências estão longe de nítidas. É o exemplo "correto e hesitante" da ferramenta 7.

</details>

---

## Tabela-resumo

| | K-means | FCM | GK | MFCM |
| --- | --- | --- | --- | --- |
| pertinência | $u_{ij}\in\lbrace 0,1\rbrace$ | $u_{ij}\in[0,1]$ | $u_{ij}\in[0,1]$ | $u_{ijv}\in[0,1]$, $u_{ij}=\sum_v u_{ijv}$ |
| regra | um grupo por objeto | $\sum_i u_{ij}=1$ | $\sum_i u_{ij}=1$ | $\sum_i\sum_v u_{ijv}=1$ |
| distância | euclidiana ao quadrado (K1) | euclidiana ao quadrado (K1) | adaptativa (G1 a G3) | por variável (M1) |
| atualização das pertinências | protótipo mais próximo (K2) | (F2) | (F2) com (G3) | (M3) |
| atualização dos protótipos | média (K3) | média ponderada (F3) | média ponderada (F3) | por variável (M4) |
| critério | (K4) | (F1) | (F1) com (G3) | (M2) |
| para quando | nenhum objeto muda de grupo | $\lvert J(t)-J(t-1)\rvert<\varepsilon$ ou $t=T$ | idem | idem |
| serve para grupos | redondos, de tamanho parecido | redondos, de tamanho parecido | alongados, de qualquer orientação | definidos por variáveis isoladas |
| informação extra | nenhuma | o quanto cada objeto é ambíguo | a forma de cada grupo | pesos, votos, matrizes $A$ e $V$ |
| código | `methods/KMeans.py` | `methods/FCM.py` | `methods/GK.py` | `methods/MFCM.py` |
| ferramenta interativa | [2](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#kmeans) | [3](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fuzzy), [4](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#fcm) | [5](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#gk) | [6](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm), [8](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#mfcm-vence), [9](https://claude.ai/artifact/LkHfLPvZk8ZSxBFfRrmCqD#iris) |

---

## Referências do guia

- Pimentel, B. A. *Ciência de Dados: Aprendizado Não-supervisionado* (slides de aula). Fonte do processo em seis etapas, do exemplo de normalização, da ilustração de grupos com variabilidades iguais ou diferentes e da notação e do algoritmo do K-means.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281-297.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129-137.
- Dunn, J. C. (1973). A fuzzy relative of the ISODATA process and its use in detecting compact well-separated clusters. *Journal of Cybernetics*, 3(3), 32-57.
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum Press.
- Bezdek, J. C., Ehrlich, R., and Full, W. (1984). FCM: The fuzzy c-means clustering algorithm. *Computers & Geosciences*, 10(2-3), 191-203.
- Gustafson, D. E., and Kessel, W. C. (1979). Fuzzy clustering with a fuzzy covariance matrix. *Proceedings of the IEEE Conference on Decision and Control*, 761-766.
- Babuška, R., van der Veen, P. J., and Kaymak, U. (2002). Improved covariance estimation for Gustafson-Kessel clustering. *Proceedings of the IEEE International Conference on Fuzzy Systems*, 1081-1085.
- Pimentel, B. A., and de Souza, R. M. C. R. (2013). A multivariate fuzzy c-means method. *Applied Soft Computing*, 13(4), 1592-1607.
- Hubert, L., and Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193-218.
- Hüllermeier, E., Rifqi, M., Henzgen, S., and Senge, R. (2012). Comparing fuzzy partitions: a generalization of the Rand index and related measures. *IEEE Transactions on Fuzzy Systems*, 20(3), 546-556.
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179-188.
- Street, W. N., Wolberg, W. H., and Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging*, 1905, 861-870.
