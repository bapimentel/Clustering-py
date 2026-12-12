# Auditoria matemática e numérica (manuscrito × código)

Referência: `C:/Users/bappi/Downloads/main.tex`. É o arquivo com as seções citadas no prompt como `main(2).tex`; não havia um arquivo com esse nome. Código: `methods/RMFCM.py`, `methods/Auto_RMFCM.py`, `methods/registry.py`, `metrics.py` do repositório. Nada no repositório nem no manuscrito foi alterado. Os testes estão em `tests/test_math.py` e rodam com `python -P tests/run_tests.py`; resultado: **28 testes, 0 falhas**.

## 1. Correspondência das fórmulas

| Item | Manuscrito | Código | Situação |
|---|---|---|---|
| Objetivo | $J_\lambda=\sum u^m d+\lambda\sum\delta^m\sum_j d$ | `_weights` = $u^m+\lambda z^m$; $J=\langle W,D\rangle$ | igual (teste `run_rmfcm_matches_repository`, `reduced_objective...`) |
| Restrição | $\sum_{i,j}u_{ijk}=1$ (conjunta) | $Z$ normalizado entre grupos; $U=Z\cdot$(partilha intragrupo) | igual |
| Atualização de $U$ (Prop. 1) | $\delta\propto S^{-q}$, $u\propto\delta\,d^{-q}/\sum d^{-q}$ | caminho rápido e caminho com zeros | igual; comparado com minimização numérica independente (SLSQP) |
| Notação | $A=(\sum d^{-q})^{-1/q}$, $B=\sum d$ | no código, `S` $=\sum d^{-q}$ e `A` $=\sum d$ | **nomes trocados**, mesma matemática (documentado em `core.py`) |
| Protótipos (Prop. 2) | $w=u^m+\lambda\delta^m$; denominador nulo mantém a coordenada anterior | `_prototypes_from_weights` com `ok = denominador>0` | igual |
| Dissimilaridades nulas | massa uniforme nas coordenadas nulas; custo nulo recebe toda a massa, dividida igualmente | idem | igual (testes `zero_dissimilarities_rules`, `threshold_example_1_over_196`) |
| Partição rígida | $\arg\max_i\delta_{ik}$ | `np.argmax` (empate → menor índice) | igual; empate documentado |
| Parada | $|J_t-J_{t-1}|\le10^{-6}\max(10^{-12},|J_{t-1}|)$, 300 atualizações | idem | igual |
| Auto-$\lambda$ | $\sigma$ com ddof=0; MAD bruto; $\mathcal J^+=\{MAD>0\}$; $\lambda=Hp^{-m}$; $\mathcal J^+$ vazio → $\lambda=0$ | `auto_lambda` idem | igual, **com uma condição**: `auto_lambda` conta colunas constantes em $p$. O estudo remove colunas constantes antes (`core.drop_constant`), como `datasets_real` já fazia. `core.calibrate` confere, em cada réplica, que o valor coincide com o da função do repositório |
| Critério auxiliar | $C(\lambda)=\lambda^{-1/2}[\rho_{\min}p^{-m}+\lambda\rho_{\max}]$, mínimo em $Hp^{-m}$ | — | verificado numericamente (`auxiliary_criterion_minimizer`) |

## 2. Propriedades verificadas

- **Exemplo 3.4.** $x=(0,0)$, $v_1=(0,10)$, $v_2=(1,1)$: $A_1=0$, $B_1=100$, $A_2=1/2$, $B_2=2$. O RMFCM troca de $v_1$ para $v_2$ em $\lambda=1/196$; abaixo do limiar, no limiar (empate exato) e acima, como esperado.
- **Limites.** $0\le A\le p^{-m}B$, com igualdade para distâncias iguais.
- **$\lambda$ e razões intragrupo.** Com protótipos fixos, as razões $u_{ijk}/u_{irk}$ não dependem de $\lambda$; verificado com tolerância $10^{-10}$.
- **$p=1$.** O RMFCM equivale ao FCM com o objetivo multiplicado por $1+\lambda$.
- **$\lambda$ grande.** As massas agregadas tendem às pertinências do FCM a protótipos fixos.
- **$\sqrt S$ não é métrica.** A desigualdade triangular é violada para $\lambda<1/4$ ($p=m=2$), com os deslocamentos $(1,0)$, $(0,1)$ e $(1,1)$.
- **Duplicação uniforme ($q=2,5,10$).** $A'=q^{1-m}A$, $B'=qB$, $H'=H$, $\lambda'=q^{-m}\lambda$, $S'=q^{1-m}S$, as mesmas massas agregadas, a mesma partição final e $J'=q^{1-m}J$ na otimização completa.
- **Calibração.** É invariante a translação, permutação e escala global, e não é invariante à escala de uma variável. Casos verificados: a matriz $(-2..2)$, $(0,0,0,0,1)$, $(7,..)$ dá $p=2$, $\mathcal J^+=\{1\}$, $H=1$, $\lambda=1/4$; duas colunas não constantes com MAD nulo dão $\lambda=0$ e $H$ indefinido; dados todos constantes são recusados; uma coluna binária balanceada com $n$ par tem MAD $=0{,}5$.
- **$T=J+B$.** Vale com os protótipos ótimos para as pertinências finais (`interpretation_ssq`).

## 3. Discrepâncias e decisões

1. **FARI/FJ.** O manuscrito e o código (`metrics.fuzzy_pair_counts`) usam $a=(\sum N^2-n)/2$. No contraexemplo do prompt (três objetos, classes de tamanhos 1 e 2, pertinências 0,5), $a=-0{,}25$: a contagem fica negativa e não é uma contagem de pares. Decisão: preservar a métrica legada e reportar separadamente a extensão por coassociação ($a=\tfrac12[\sum N^2-\sum z^2]$), que dá contagens não negativas que somam $\binom n2$ e coincide com o ARI/Jaccard no caso crisp. **Nenhuma conclusão do estudo usa FARI/FJ.** Não foi possível conferir o texto original de Anderson et al. (2010) neste ambiente; a extensão por coassociação é um controle, não uma atribuição à referência.
2. **FR.** No caso crisp, $FR=1-(2/c)(1-RI)$, verificado. O FR não é ajustado e cresce com $c$; por isso só é reportado por $c$.
3. **MFCM do repositório.** Soma $10^{-7}$ às distâncias, usa tolerância absoluta $10^{-4}$, no máximo 100 iterações e devolve as pertinências da iteração anterior. Não é exatamente o RMFCM com $\lambda=0$. Decisão: o controle estrutural é o **MFCM0** (o RMFCM com $\lambda=0$, mesmo otimizador). O MFCM legado é reportado como concorrente.
4. **FCM-MFCM ($\eta=0{,}5$, $p=2$).** $E_j=\tfrac12\sum_\ell d_\ell$ para todo $j$, o que dá as mesmas pertinências agregadas do FCM (teste `fcm_mfcm_equals_fcm_for_p2`). Decisão: só entra nas condições com $p>2$.
5. **Critérios de parada dos concorrentes.** São absolutos ($10^{-4}$; GK $10^{-6}$), portanto dependem da escala. Ficam preservados, e isso é declarado nas análises de escala (E06).
6. **$E_V$.** O $E_V$ do manuscrito usa protótipos induzidos por $\delta$. O estudo reporta $E_V^{ind}$ para todos os métodos e $E_V^{nat}$ (protótipos nativos da última atualização) para a família RMFCM, além das versões normalizadas pelo desvio padrão marginal populacional.
7. **Inicialização.** São índices de objetos sorteados de $\{0,\dots,n-1\}$; o código legado usava $\{1,\dots,n-1\}$. É a mesma para todos os métodos e para as condições pareadas com o mesmo $n$. FCM-D, FCM-WD e GK usam `np.random` nas pertinências iniciais; a semente é fixada por (bloco, réplica, inicialização).
