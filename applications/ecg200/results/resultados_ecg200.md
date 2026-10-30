# Resultados: aplicação do IMFCM ao ECG200

Este arquivo resume os números usados na seção `sec_ecg200_application.tex`. Os valores completos, incluindo as correlações e contribuições de cada amostra, estão em `resultados_ecg200.json`.

## Protocolo

- **Dados:** ECG200 (arquivo UCR), treino e teste reunidos: 200 batimentos (67 de infarto do miocárdio, MI, e 133 normais), cada um com 96 amostras, indexadas por $\tau = 1, \ldots, 96$.
- **Pré-processamento:** z-score por amostra e PCA com 5 componentes, que explicam 79,0% da variância (33,3%, 20,0%, 15,0%, 5,6% e 5,0%).
- **Parâmetros:** $c = 2$ e $m = 2{,}0$, com 200 inicializações por algoritmo e retenção da execução de menor critério.
- **Bootstrap:** 200 reamostras dos batimentos, com os componentes principais fixos e 20 inicializações por reamostra.
- **Pareamento:** clusters associados às classes pelo algoritmo húngaro.

## Componentes principais (índices $\tau$ começando em 1)

| Componente | Correlação > 0,5 | Correlação < −0,5 | Máximo de \|correlação\| |
|---|---|---|---|
| PC1 | $\tau$ = 36 a 56 | $\tau$ = 14 a 27 e 79 a 89 | 0,96 em $\tau$ = 42 |
| PC2 | $\tau$ = 55 a 65 e 74 a 78 | $\tau$ = 28 a 37 | 0,91 em $\tau$ = 32 |
| PC3 | $\tau$ = 2 a 5 e 8 a 13 | $\tau$ = 64 a 72 | 0,69 em $\tau$ = 10 |

As classes diferem mais em $\tau$ = 25 a 34 e em $\tau$ = 41 a 57 ($|d| > 0{,}8$, máximo de 1,53 em $\tau$ = 29). O $|d|$ entre as classes, por componente, é 1,07 (PC1), 1,09 (PC2), 0,13 (PC3), 0,05 (PC4) e 0,00 (PC5).

## Comparação dos algoritmos ($m = 2{,}0$)

| Algoritmo | ARI | NMI | OA | AA | kappa | Dice | MAE | FR |
|---|---|---|---|---|---|---|---|---|
| FCM | 0,277 | 0,175 | 0,770 | 0,731 | 0,472 | 0,736 | **0,295** | **0,596** |
| GK | 0,195 | 0,129 | 0,725 | 0,712 | 0,407 | 0,703 | 0,305 | 0,592 |
| FCM-S | 0,282 | **0,188** | 0,770 | **0,749** | **0,491** | **0,746** | 0,333 | 0,580 |
| FCM-D | 0,234 | 0,142 | 0,750 | 0,708 | 0,426 | 0,713 | 0,329 | 0,590 |
| MFCM | 0,013 | 0,005 | 0,575 | 0,543 | 0,083 | 0,540 | 0,423 | 0,526 |
| IMFCM | **0,289** | 0,185 | **0,775** | 0,738 | 0,485 | 0,743 | 0,301 | 0,595 |

No bootstrap, o IMFCM foi o melhor em 8% a 11% das reamostras, conforme a métrica. A diferença média de ARI para o FCM foi −0,001 (intervalo de 95% de −0,036 a 0,031), e para o FCM-S, 0,015 (de −0,068 a 0,112). No MAE, o IMFCM foi pior que o FCM (diferença de 0,006, de 0,003 a 0,009) e melhor que FCM-S e FCM-D.

## Seleção de $m$

- **Regra da terceira derivada:** $\hat{m} = 1{,}3$. O pico de $\bar{J}$ ocorre em $m = 2{,}0$.
- **Colapso para $m \le 1{,}7$:** ARI entre −0,009 e −0,004, maior peso entre 0,72 e 0,95, e mediana da maior pertinência entre 0,93 e 1,00.
- **Estabilidade para $2{,}0 \le m \le 3{,}0$:** ARI entre 0,289 e 0,313, correlação de postos com a solução de $m = 2$ de pelo menos 0,976 para $a_{ij}$ e de 1,00 para $\mathrm{CTR}(i,j)$.

## Interpretação ($m = 2{,}0$)

- **Tabela cruzada:** o cluster MI contém 42 MI e 20 normais; o cluster normal, 25 MI e 113 normais.
- **Índice global e decomposição:** $R = 0{,}300$, e a decomposição $T = J + B$ vale com erro relativo de $5{,}2 \times 10^{-16}$.
- **Por componente:**
  - $\mathrm{COR}(j)$: 0,639, 0,044, 0,030, 0,006 e 0,004.
  - $\mathrm{CTR}(j)$: 0,946, 0,034, 0,018, 0,002 e 0,001.
- **Por cluster (PC1 a PC5):**
  - $\mathrm{CTR}(i,j)$ no cluster MI: 0,951, 0,030, 0,016, 0,001 e 0,001.
  - $\mathrm{CTR}(i,j)$ no cluster normal: 0,931, 0,042, 0,024, 0,002 e 0,001.
  - $\mathrm{COR}(i,j)$ no PC1: 0,472 (MI) e 0,167 (normal).
  - $T(i)$, $J(i)$ e $B(i)$: 0,546/0,454, 0,465/0,535 e 0,734/0,266 (MI/normal).
- **Pesos $a_{ij}$:**
  - Cluster MI: 0,163, 0,195, 0,202, 0,226 e 0,214.
  - Cluster normal: 0,200, 0,187, 0,185, 0,216 e 0,211.
- **Coerência com os dados:** a correlação de Spearman entre $a_{ij}$ e $1/\mathrm{DP}$ foi 0,64 (0,90 no cluster MI e 0,70 no normal). Entre $\mathrm{CTR}(i,j)$ e $|d|$, foi 0,89 (0,90 em cada cluster).
- **Estabilidade no bootstrap:**
  - O PC1 teve o maior $\mathrm{CTR}$ em 100% das reamostras.
  - O PC1 teve o menor peso do cluster MI em 100%; o PC3, o menor peso do cluster normal em 62%.
  - A semelhança de Jaccard média foi 0,956 (MI) e 0,980 (normal), e a mediana do ARI em relação à partição original foi 0,965.

## Graus de pertinência

- **Batimentos discordantes:** 45 (25 MI no cluster normal e 20 normais no cluster MI).
- **Maior pertinência:** mediana de 0,72 nos discordantes contra 0,87 nos concordantes; teste de Mann-Whitney unilateral com $p = 3{,}0 \times 10^{-6}$ e AUC de 0,72.
- **Distância à fronteira em PC1:** os discordantes não estão mais próximos dela (medianas de 5,10 e 5,36; $p = 0{,}48$).
- **Posição em PC2:** os discordantes ficam do lado da própria classe.
  - MI no cluster normal: mediana de −5,71, contra 2,40 dos normais desse cluster.
  - Normais no cluster MI: mediana de 2,18, contra −0,57 dos MI desse cluster.

## Observações para a integração

- **Teste de compilação:** a seção foi compilada numa cópia do artigo, inserida antes da Conclusão, sem overfull e sem referências indefinidas. O artigo passa de 18 para 21 páginas.
- **Referências novas:** as três entradas de `ecg200_refs.bib` (Olszewski 2001, Dau et al. 2019, Thygesen et al. 2018) foram escritas sem consulta às fontes e precisam ser conferidas.
- **Implementações:** são minhas, não o código original do artigo. Convém refazer a análise com o seu código antes de submeter.
