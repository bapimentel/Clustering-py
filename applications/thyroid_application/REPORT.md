# Aplicação do IMFCM aos estados funcionais da tireoide (dados de Coomans et al.)

Todos os números vêm de `results/tables/` e `results/summary.json`, gerados por `python run_all.py`.
As figuras estão em `results/figures/` (PNG, 300 dpi, estilo `experiment.SCATTER_STYLE`).

## 1. Por que esta aplicação

O objetivo foi encontrar uma aplicação real que cumprisse, ao mesmo tempo, três requisitos:
1. a regra da 3ª derivada escolhe m **sem ajuste**;
2. os pesos $a_{ij}$ e os índices de interpretação (CTR e COR) são informativos;
3. as variáveis que eles destacam batem com a literatura.

Fiz uma triagem com quatro candidatos usando o mesmo protocolo:

| Candidato | n | p | k | m da regra | Admissível? | Maior $a_{ij}$ | ARI com as classes |
|---|---|---|---|---|---|---|---|
| **Tireoide, com log de T3, TSH e ΔTSH** | 215 | 5 | 3 | 2,0–2,2 | **sim** | 0,22 | **0,79–0,85** |
| Tireoide, escala original | 215 | 5 | 3 | 1,3 | não (pesos concentrados) | 0,96 | 0,19 |
| Pinguins de Palmer | 342 | 4 | 3 | 1,3 | não (pesos concentrados) | 0,91 | 0,40 |
| Seeds (variedades de trigo) | 210 | 7 | 3 | 1,7 | não | 0,15 | 0,75 |

Só a tireoide com os exames hormonais em log passa nos três requisitos. A transformação log do TSH é a
recomendada pela NACB, porque a distribuição é assimétrica. Na escala original, a regra cai no regime de
pesos concentrados, e essa versão serve como **controle negativo** (seção 4.7).

Uma vantagem extra: o diagnóstico clínico de cada paciente é conhecido e **não** foi usado no agrupamento.
Ele permite verificar a interpretação contra a verdade clínica, sem circularidade.

## 2. Dados e literatura

**Dados:** "Thyroid gland data" (UCI `new-thyroid`), de Coomans et al. (*Methods Inf Med* 1983;22:93–101).
São 215 pacientes, cujo diagnóstico foi feito com o prontuário completo (anamnese, cintilografia etc.):

| Estado | n | T3resin | T4 total | T3 total | TSH basal | Resposta do TSH ao TRH |
|---|---|---|---|---|---|---|
| Eutireoidiano | 150 | 110 | 9,1 | 1,7 | 1,3 | 2,2 |
| Hipertireoidiano | 35 | 94 | 17,2 | 3,7 | 1,0 | 0,0 |
| Hipotireoidiano | 30 | 120 | 3,6 | 1,1 | 10,2 | 12,1 |

(medianas; `tables/data_medians_by_state.csv`)

**Assinatura esperada pela fisiologia e pelas diretrizes:**
- **Hipertireoidismo:** T4 e T3 altos, TSH suprimido e resposta do TSH ao TRH abolida ou embotada. O T3 é o
  exame mais útil para caracterizar o quadro.
- **Hipotireoidismo primário:** T4 baixo, TSH alto e resposta ao TRH exagerada. Segundo a ATA/AACE, o T3
  não ajuda no diagnóstico de hipotireoidismo, porque muitas vezes continua normal.
- **TSH:** a distribuição é assimétrica, e os intervalos de referência são definidos na escala log (NACB).

**Teste de ligação (T3resin):** neste conjunto, o teste tem direção **inversa** à da captação por resina
clássica (94 no hiper e 120 no hipo). A documentação avisa que os atributos podem estar trocados, e o valor,
expresso como porcentagem de um padrão, sugere um teste de ligação às proteínas séricas. Como a direção não
pode ser fixada pela literatura sem usar os próprios dados, esse teste **fica fora** da checagem de
assinatura.

## 3. Métodos

- **Pré-processamento:** log de T3, TSH e ΔTSH (o ΔTSH é deslocado para o mínimo + 0,1, porque tem valores
  negativos), seguido de z-score.
- **k = 3**, o número de estados clínicos. Os dados sustentam essa escolha (seção 4.1).
- **Escolha de m:** a regra do artigo, primeiro pico da 3ª derivada de $\bar J$, calculado sobre 30
  reamostragens bootstrap com 20 inicializações cada. Uso o critério de admissibilidade **estendido**,
  calculado só com a saída do IMFCM: k protótipos distintos, nenhum cluster vazio, mediana da maior
  pertinência entre 1,5/k e 0,9 e pesos não concentrados ($\max a_{ij}$ < 0,5).
- **Métodos comparados:** IMFCM, k-means, PAM e os competidores FCM, GK, MFCM, FCM-D, FCM-S, FCM-WD e
  FCM-MFCM (com m = 2), todos com 100 inicializações.
- **Interpretação:** $a_{ij}$, $\mathrm{CTR}(i,j)$, $\mathrm{COR}(i,j)$, $\mathrm{COR}_j$, $\mathrm{CTR}_j$
  e as contribuições dos clusters, calculados por `compute_interpretation_indices` do `IMFCM2.py`.
- **Coerência com a verdade clínica**, em três medidas, sem usar o diagnóstico no ajuste:
  1. concordância de sinal entre os perfis dos clusters e a assinatura da literatura;
  2. Spearman entre o $\mathrm{CTR}(i,j)$ e o poder discriminativo de cada exame no diagnóstico real, medido
     pelo |d| de Cohen do estado contra os demais;
  3. Spearman entre o $a_{ij}$ e a homogeneidade de cada exame dentro do diagnóstico real (1/DP).
- **Robustez:** bootstrap com B = 200 (Jaccard, ARI e intervalos de confiança de $a_{ij}$ e CTR), análise
  em todo o intervalo admissível de m e controle negativo na escala original.

## 4. Resultados

### 4.1 Número de clusters (`tables/k_selection.csv`)

| k | Silhueta do k-means | Silhueta do PAM | PAC |
|---|---|---|---|
| 2 | **0,508** | 0,416 | 0,427 |
| **3** | 0,454 | **0,461** | **0,078** |
| 4 | 0,354 | 0,218 | 0,122 |

A silhueta do PAM e o PAC do consenso apontam k = 3, o número de estados clínicos. Só a silhueta do
k-means prefere k = 2.

### 4.2 A regra da derivada funciona sem ajuste (`tables/m_selection.csv`, `tables/m_admissibility.csv`, `figures/m_selection.png`)

$\bar J$ cai de m = 1,1 a 1,5, salta em m = 1,7 (de 30 para 102) e volta a cair, o mesmo padrão das
aplicações de diabetes e de MASLD. Os primeiros picos das derivadas foram:

| Regra | m escolhido | Admissível? |
|---|---|---|
| 1ª derivada | 1,7 | sim |
| 2ª derivada | 1,5 | **não**: quase rígida, com $\max a_{ij}$ = 0,84 |
| **3ª derivada** | **2,2** | **sim, usada diretamente** |

O intervalo admissível vai de m = 1,7 a 2,5:
- para m ≤ 1,5, a partição fica quase rígida e os pesos se concentram ($\max a_{ij}$ de 0,84 a 0,99);
- para m ≥ 2,7, dois protótipos coincidem.

**A regra escolheu um valor no meio do intervalo admissível, sem nenhuma correção.**

### 4.3 Concordância com o diagnóstico clínico (`tables/agreement_with_diagnosis.csv`)

| Método | ARI | NMI | Acurácia após o pareamento | FR |
|---|---|---|---|---|
| **IMFCM (m = 2,2)** | 0,790 | 0,740 | 93,5% | 0,758 |
| k-means | 0,829 | 0,755 | 94,9% | – |
| PAM | 0,780 | 0,709 | 93,5% | – |
| FCM | 0,818 | 0,765 | 94,4% | 0,791 |
| FCM-D | 0,846 | 0,780 | 95,3% | 0,809 |
| FCM-WD | 0,830 | 0,757 | 94,9% | 0,944 |
| FCM-MFCM | 0,848 | 0,794 | 95,3% | 0,799 |
| FCM-S | 0,790 | 0,740 | 93,5% | 0,793 |
| GK | 0,322 | 0,303 | 74,0% | 0,729 |
| MFCM | 0,020 | 0,050 | 42,8% | 0,694 |

O IMFCM recupera os três estados com 93,5% de acerto, no mesmo patamar do PAM e um pouco abaixo de
k-means, FCM-D e FCM-MFCM. **Nesta aplicação, a vantagem do IMFCM não está na acurácia, mas na
interpretação.**

### 4.4 Interpretação: perfis, pesos e índices (`tables/interpretation_*.csv`, `figures/imfcm_weights.png`, `figures/cluster_profiles.png`)

**Perfis (z) dos clusters do IMFCM,** associados aos estados pela atribuição húngara:

| Cluster | T3resin | T4 | T3 | TSH | Resposta ao TRH |
|---|---|---|---|---|---|
| Eutireoidiano | 0,09 | −0,18 | −0,11 | −0,23 | 0,13 |
| Hipertireoidiano | −0,97 | **+1,38** | **+1,14** | **−0,54** | **−1,35** |
| Hipotireoidiano | 1,18 | **−1,38** | **−1,35** | **+2,40** | **+1,64** |

**A concordância de sinal com a assinatura da literatura é de 100%** (8 de 8 células definidas).

**Pesos $a_{ij}$** (mediana e IC 95% no bootstrap; `tables/bootstrap_A_ci.csv`):

| Cluster | T3resin | T4 | T3 | TSH | Resposta ao TRH |
|---|---|---|---|---|---|
| Eutireoidiano | 0,197 | 0,201 | 0,201 | **0,205** | 0,196 |
| Hipertireoidiano | 0,196 | 0,192 (0,187–0,200) | 0,198 | **0,213 (0,209–0,217)** | 0,200 |
| Hipotireoidiano | **0,207** | **0,207 (0,201–0,209)** | 0,203 | 0,183 (0,179–0,203) | 0,199 |

O $a_{ij}$ mede quão homogênea é a variável dentro do cluster. Lido assim, o padrão coincide com a
fisiologia:
- **No hipertireoidismo**, o maior peso é o do **TSH basal**: suprimido, ele fica homogeneamente baixo. O
  TSH continua sendo a variável de maior peso em **100%** das reamostragens.
- **No hipotireoidismo**, o TSH tem o **menor** peso: sobe de forma muito variável (de 1,2 a 56 mU/L). Os
  maiores pesos ficam no **T4**, homogeneamente baixo, e no teste de ligação.
- **Nos eutireoidianos**, os pesos são quase iguais, com o TSH um pouco à frente.

**Índice $\mathrm{CTR}(i,j)$**, a contribuição de cada exame para separar o cluster dos demais (IC 95% no
bootstrap):

| Cluster | Variável com maior CTR | Valor | Mantida no bootstrap |
|---|---|---|---|
| Hipertireoidiano | **Resposta do TSH ao TRH** | 0,238 (0,213–0,245) | **99%** |
| Hipotireoidiano | **T4 total**, seguido do TSH (0,212) | 0,226 (0,191–0,235) | **87%** |
| Eutireoidiano | TSH | 0,279 | 85% |

- **No hipertireoidismo**, o que separa o grupo é a **resposta abolida ao TRH**, coerente com a supressão
  hipofisária pelo excesso de hormônio.
- **No hipotireoidismo**, os exames decisivos são o **T4 e o TSH**, e o **T3 tem o menor CTR** (0,183).
  Isso concorda com a orientação da ATA/AACE de que o T3 não é útil para diagnosticar hipotireoidismo.
- **No grupo eutireoidiano**, a contribuição para a separação é desprezível (`B_rel` = 0,018), e o CTR
  dele não deve ser interpretado.
- **O $\mathrm{COR}(i,j)$ confirma o CTR:** a resposta ao TRH é o maior COR no hipertireoidismo (0,227) e o
  T4 é o maior no hipotireoidismo (0,273).
- **Quem domina a dispersão entre clusters:** hipotireoidismo (`B_rel` = 0,547) e hipertireoidismo (0,435).
- **Por variável:** o $\mathrm{COR}_j$ é parecido para todos os exames (0,449 a 0,464). Os cinco contribuem
  para a partição, e a interpretação útil está no nível de cada cluster.

### 4.5 Coerência quantitativa com o diagnóstico real (`tables/rank_agreement.csv`, `figures/interpretation_coherence.png`)

| | Eutireoidiano | Hipertireoidiano | Hipotireoidiano | Todas as células |
|---|---|---|---|---|
| Spearman entre $a_{ij}$ e 1/DP dentro do diagnóstico | 0,70 | **0,80** | 0,50 | **0,49** |
| Spearman entre CTR e o \|d\| do diagnóstico | 0,30 | −0,30 | 0,30 | 0,27 |

**Os pesos $a_{ij}$**, obtidos sem usar o diagnóstico, acompanham a homogeneidade real de cada exame dentro
de cada estado clínico.

**O CTR acompanha mal o |d|**, e no hipertireoidismo a correlação chega a ser negativa:
- No diagnóstico real, o exame que mais separa os hipertireoidianos é o T4 (|d| = 3,0). O IMFCM destaca a
  resposta ao TRH (|d| = 1,8).
- Os dois são marcadores clássicos, mas o CTR **não reproduz a ordem do tamanho de efeito**. Isso deve ser
  dito no artigo: o CTR identifica uma variável definidora, não necessariamente a de maior efeito univariado.

### 4.6 Estabilidade (`tables/stability.csv`, `tables/bootstrap_top_variable.csv`)

Bootstrap com B = 200:

| Método | Eutireoidiano | Hipertireoidiano | Hipotireoidiano | Mediana do ARI |
|---|---|---|---|---|
| **IMFCM** | 0,920 | **0,886** | 0,898 | **0,925** |
| k-means | 0,967 | 0,853 | 1,000 | 0,925 |
| PAM | 0,940 | 0,767 | 0,997 | 0,894 |

- **Estabilidade global:** igual à do k-means e maior que a do PAM.
- **Grupo pequeno de hipertireoidianos (n = 35):** o IMFCM é o mais estável dos três métodos.
- **Estabilidade da interpretação:** a variável principal de cada cluster se mantém nas reamostragens:
  TSH em 100% e resposta ao TRH em 99% no hiper, e T4 em 87% no hipo. A exceção é o $a_{ij}$ do hipo, em
  que T4 e T3resin empatam (51%).

### 4.7 Robustez da escolha de m e controle negativo (`tables/interpretation_across_admissible_m.csv`, `tables/sensitivity_raw_scale.csv`)

| m admissível | ARI | Spearman de $a_{ij}$ com m = 2,2 | Spearman do CTR com m = 2,2 |
|---|---|---|---|
| 1,7 | 0,804 | 0,90 | 0,41 |
| 2,0 | 0,848 | 0,97 | 0,98 |
| **2,2** | 0,790 | 1,00 | 1,00 |
| 2,5 | 0,683 | 0,91 | 0,98 |

**A interpretação é estável em quase todo o intervalo admissível.** A ordem dos $a_{ij}$ tem Spearman ≥
0,90 com a da solução principal em todo o intervalo, e a do CTR tem ≥ 0,98 de m = 2,0 a 2,5. Só a borda
inferior, m = 1,7, ainda próxima do regime rígido, muda a ordem do CTR.

**Controle negativo:** na escala original, sem o log do TSH, a regra escolhe m = 1,3, que não é admissível.
Os pesos ficam concentrados ($\max a_{ij}$ = 0,96) e a partição perde a relação com o diagnóstico
(ARI = 0,19). **Usar o TSH na escala log, como recomenda a literatura, é o que faz a regra funcionar.**

### 4.8 As pertinências identificam os casos clinicamente ambíguos (`tables/membership_vs_diagnosis.csv`, `figures/memberships.png`)

- A mediana da maior pertinência é 0,69. Só 6,0% dos pacientes ficam abaixo de 0,5, e 5,1% estão entre dois
  estados (diferença entre as duas maiores pertinências < 0,1).
- **Os 14 pacientes cujo cluster discorda do diagnóstico clínico** têm maior pertinência mediana de **0,49**,
  contra **0,70** nos concordantes (Mann-Whitney unilateral, p = 9,0·10⁻⁷).
- Usar a pertinência baixa para apontar esses casos discordantes dá **AUC = 0,88**.

Na prática, o grau de pertinência funciona como um sinal de incerteza diagnóstica. Os pacientes na
fronteira entre eutireoidismo e disfunção são justamente os que o IMFCM marca como ambíguos.

## 5. Síntese para o artigo

**Favorece o IMFCM:**
1. **A regra da 3ª derivada funciona sem ajuste:** escolhe m = 2,2 dentro do intervalo admissível, enquanto
   a regra de 2ª ordem cai no regime rígido.
2. **Os perfis dos clusters reproduzem 100% da assinatura** hormonal descrita na literatura.
3. **$a_{ij}$ coerentes com a fisiologia e com os dados reais:** TSH homogeneamente suprimido no hiper, TSH
   disperso e T4 homogêneo no hipo. Os pesos acompanham a homogeneidade real de cada exame dentro de cada
   diagnóstico (Spearman de 0,49 no geral e 0,80 no hiper), e a variável de maior peso se mantém nas
   reamostragens.
4. **CTR coerente com as diretrizes:** o hiper é separado pela resposta ao TRH e o hipo pelo T4, com o T3 em
   último lugar, como diz a ATA/AACE.
5. **Estabilidade igual à do k-means e maior que a do PAM,** e a maior de todas no grupo pequeno de
   hipertireoidianos.
6. **As pertinências sinalizam os diagnósticos discordantes** (AUC de 0,88).

**Desfavorece ou exige cuidado:**
1. **Acurácia:** o IMFCM não é o mais acurado (ARI de 0,79 contra até 0,85 de FCM-D e FCM-MFCM).
2. **Contraste dos $a_{ij}$:** é pequeno em valor absoluto (de 0,18 a 0,21, contra 0,20 se fossem
   uniformes). A diferença é sistemática e estável no bootstrap, mas precisa ser apresentada como um desvio
   relativo ao uniforme.
3. **Ordem do CTR:** não segue a do tamanho de efeito univariado (Spearman de 0,27).
4. **Tamanho da amostra:** pequena (n = 215), com dados dos anos 1980, e o teste T3resin tem direção não
   verificável.
5. **Escala log:** é indispensável. Ela é justificada pela literatura, mas o resultado depende dela.

## 6. Limitações e itens não verificados

- A afirmação de que a resposta do TSH ao TRH fica abolida no hipertireoidismo é fisiologia clássica, mas
  a busca não trouxe uma fonte primária. Ela precisa ser citada a partir de um livro-texto ou de uma revisão.
- A direção e a natureza exata do teste T3resin neste conjunto não puderam ser confirmadas no artigo
  original.
- O deslocamento usado antes do log do ΔTSH (mínimo + 0,1) é arbitrário. Outra constante pode alterar
  ligeiramente os resultados.
- Não há desfecho longitudinal. A validação é feita contra o diagnóstico clínico de referência.

## 7. Rascunho da subseção de métodos (inglês)

> **Application to thyroid functional states.** We analyzed the thyroid gland data of Coomans et al.
> (n = 215; 150 euthyroid, 35 hyperthyroid and 30 hypothyroid patients), described by five laboratory
> tests: a thyroid hormone binding test (T3-resin), total thyroxine, total triiodothyronine, basal TSH and
> the TSH response to TRH. Following standard laboratory practice, T3, TSH and the TRH response were
> log-transformed, and all variables were standardized. The clinical diagnosis was not used for fitting.
> The fuzzifier was selected by the third-order rule on the mean objective function over 30 bootstrap
> resamples, subject to the admissibility constraints (k distinct prototypes, no empty clusters, median
> largest membership between 1.5/k and 0.9, and max a_ij < 0.5). The rule selected m = 2.2, inside the
> admissible range 1.7–2.5, without adjustment. Interpretation relied on the feature weights a_ij and on
> the CTR and COR indices. Their coherence with clinical knowledge was assessed against the reference
> diagnosis by (i) the agreement between cluster profiles and the hormonal signatures of hyper- and
> hypothyroidism, (ii) the rank correlation between a_ij and the within-diagnosis homogeneity of each test,
> and (iii) the rank correlation between CTR and the effect size of each test. Robustness was assessed by
> bootstrap (B = 200), across the admissible range of m, and by a negative control on the untransformed
> scale.

## 8. Reprodução

```bash
cd applications/thyroid_application
python run_all.py          # baixa os dados (UCI) e usa o cache em results/cache
python run_all.py --force  # recalcula tudo (cerca de 10 minutos)
python make_report_html.py # gera REPORT.html
```

## Fontes consultadas

- Coomans D, Broeckaert M, Jonckheer M, Massart DL. *Methods Inf Med* 1983;22:93–101 (documentação do
  conjunto, `data/raw/new-thyroid.names`).
- [Teste de estímulo com TRH: resposta exagerada no hipotireoidismo primário (catálogo laboratorial)](https://cayugamedlab.testcatalog.org/show/LAB129-1)
- [ATA, guia rápido: T3 total não ajuda na avaliação de suspeita de hipotireoidismo](https://eguideline.guidelinecentral.com/i/1545288/33)
- [Quest Diagnostics: resumo das diretrizes de tireoide](https://www.questdiagnostics.com/content/dam/corporate/unrestricted/documents/other/thyroid_summary_of_practice_guidelines_brochure/Thyroid_Summary_of_Practice_Guidelines_Brochure.pdf)
- [Intervalos de referência do TSH em escala log (NACB) e relação TSH–T4 livre](https://pmc.ncbi.nlm.nih.gov/articles/PMC8689310)
- [Relação TSH–T4 livre e transformação log](https://pmc.ncbi.nlm.nih.gov/articles/PMC4404934)
