# Aplicação: ECG200 (IMFCM)

Esta pasta reproduz a aplicação do IMFCM a batimentos cardíacos do conjunto ECG200: os resultados, as figuras e a seção LaTeX "Application to Electrocardiogram Data". O código é autocontido e não importa nem altera nada da pasta `IMFCM`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `config.py` | Caminhos (`data/`, `results/`, `figures/`, `latex/`); os dados podem ser apontados pela variável `ECG200_DATA` |
| `download_data.py` | Baixa o ECG200 (arquivo UCR) de um espelho público no GitHub |
| `ecg_data.py` | Leitura e pré-processamento: z-score por amostra e PCA com 5 componentes |
| `algorithms.py` | FCM, GK, FCM-S, FCM-D, MFCM e IMFCM (implementações autocontidas) |
| `metrics.py` | Pareamento húngaro, ARI, NMI, OA, AA, kappa, Dice, Jaccard, MAE, FR, métricas ampliadas e internas |
| `core.py` | Grade de $m$, derivadas por diferenças finitas (regra da terceira derivada), melhor de R inicializações, índices de interpretação e pareamento |
| `01_m_selection.py` | Regra da terceira derivada: $\bar{J}$ médio em 30 reamostras bootstrap |
| `02_main_analysis.py` | Análise do PCA, comparação dos algoritmos ($m=2$, 200 inicializações), interpretação, coerência, pertinências e sensibilidade a $m$ |
| `03_bootstrap.py` | 200 reamostras bootstrap: comparação e estabilidade da interpretação |
| `04_m_grid.py` | ARI, maior peso e maior pertinência do IMFCM na grade de $m$ |
| `05_figures.py` | Figuras da seção (PDF vetorial no tamanho final e PNG) |
| `06_tables_and_results.py` | Arquivo consolidado `results/resultados_ecg200.json` e tabela `latex/table_ecg_comparison.tex` |
| `run_all.sh` | Executa todas as etapas em ordem |
| `results/` | Resultados já calculados (JSON) e resumo `resultados_ecg200.md` |
| `figures/` | `fig_ecg200_pca`, `fig_ecg200_interpretation`, `fig_ecg200_m_memberships` (PDF e PNG); `exploratory/` contém figuras da análise preliminar |
| `latex/` | `sec_ecg200_application.tex` (seção), `ecg200_refs.bib` (referências novas) e `table_ecg_comparison.tex` |

## Como reproduzir

```bash
cd Clustering-py/applications/ecg200
pip install -r requirements.txt
bash run_all.sh
```

A execução completa leva alguns minutos em um único núcleo de CPU. Os scripts `01_m_selection.py` e `03_bootstrap.py` gravam o progresso e retomam de onde pararam se forem interrompidos. Para refazer tudo do zero, apague os arquivos de `results/`.

## Verificação

O pipeline foi executado do zero numa pasta limpa, e todos os resultados coincidiram com os entregues: comparação dos algoritmos, pesos e contribuições, correlações do PCA, pertinências, intervalos bootstrap, grade de $m$ e $\bar{J}$. Valores de conferência:

| Saída | Valor esperado |
|---|---|
| `01_m_selection.py` | $\hat{m}$ = 1,3 (primeira e terceira derivadas) e 1,5 (segunda) |
| `02_main_analysis.py`, IMFCM | ARI 0,289, NMI 0,185, OA 0,775 |
| `02_main_analysis.py`, FCM-S | ARI 0,282, AA 0,749 |
| `03_bootstrap.py` | IMFCM melhor em 10% das reamostras (ARI) |
| `04_m_grid.py`, $m=1{,}3$ | ARI −0,009, maior peso 0,917 |

## Observações

- **Implementações:** os algoritmos são reimplementações a partir das equações publicadas, não o código original do artigo. FCM-MFCM e FCM-WD não estão incluídos. Para usar as implementações do repositório, basta substituir as entradas do dicionário `F` em `core.py` por funções com a mesma interface: `f(X, V0, m=m)` retornando uma tupla cujo primeiro elemento é a matriz de pertinências (n por c) e cujo terceiro elemento é o valor do critério. No IMFCM, o quarto elemento deve ser `(U, A, D)`, com as pertinências multivariadas e os pesos.
- **Fuzzificador:** a regra da terceira derivada seleciona $m = 1{,}3$, em que o IMFCM colapsa (pesos concentrados e partição quase rígida). Por isso a seção usa $m = 2{,}0$, e isso está declarado no texto.
- **Integração ao artigo:** a seção ainda não foi inserida no artigo. Num teste de compilação, inserida antes da Conclusão, ela compilou sem erros, mas o artigo passou de 18 para 21 páginas.
- **Referências:** as três entradas de `latex/ecg200_refs.bib` precisam ser conferidas antes do uso.
