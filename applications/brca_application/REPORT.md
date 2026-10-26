# Aplicação do IMFCM aos subtipos moleculares do câncer de mama (TCGA)

Todos os números vêm de `results/tables/` e `results/summary.json`, gerados por `python run_all.py`.
Figuras em `results/figures/` (PNG, 600 dpi, estilo `experiment.SCATTER_STYLE`), copiadas para `paper/` com o
prefixo `brca_`.

**Versão IMFCM4.** O IMFCM desta aplicação é o `methods/IMFCM4.py` (protótipo corrigido da Proposição 1 e índices
de interpretação por variável da Seção 4). Os competidores não mudaram. A versão anterior, com o IMFCM2, está no
histórico do git.

## 1. Por que esta aplicação

- **Relevância:** o câncer de mama é o câncer mais frequente em mulheres, e seus subtipos moleculares
  (luminal A, luminal B, HER2-enriquecido e basal; Perou et al., 2000; Sørlie et al., 2001) orientam prognóstico e
  tratamento.
- **Dados modernos e de alto impacto:** TCGA BRCA PanCancer Atlas (2018), obtidos pela API pública do cBioPortal.
  Não é uma base da UCI.
- **Verdade independente:** além do subtipo PAM50, cada tumor tem o status de receptores por imuno-histoquímica (IHC)
  feito pela patologia (ER, PR, HER2, com o FISH resolvendo os HER2 equívocos), que não entra no agrupamento.
- **Assinaturas conhecidas a priori:** a literatura descreve quais genes caracterizam cada subtipo.

**Variáveis (p = 5):** expressão, em log2(RSEM + 1) e padronizada, de ESR1 e PGR (grupo estrogênio), ERBB2 e GRB7
(grupo HER2, mesmo amplicon em 17q12) e MKI67 (proliferação). São os genes dos três grupos do escore de 21 genes
(Paik et al., 2004, NEJM), e quatro deles correspondem aos marcadores de IHC usados na clínica (ER, PR, HER2, Ki-67).

**Coorte:** 945 tumores primários com subtipo PAM50 LumA (499), LumB (197), Her2 (78) ou Basal (171); o Normal-like
(n = 36) fica fora. 753 têm ER, PR e HER2 clínicos completos.

## 2. Método

- k = 4 (número de subtipos). m pela regra da 3ª derivada de $\bar J$ (30 reamostragens bootstrap × 20 inicializações),
  **usado diretamente, sem critério de admissibilidade**.
- IMFCM (IMFCM4) com 100 inicializações; competidores do artigo com m = 2 e o mesmo número de inicializações.
- Interpretação: $a_{ij}$, $\mathrm{CTR}(i,j)$, $\mathrm{COR}(i,j)$ e $B_{rel}$; clusters associados aos subtipos pelo
  algoritmo húngaro.
- Coerência: sinais dos perfis contra a assinatura da literatura; Spearman entre $a_{ij}$ e a homogeneidade (1/DP)
  dentro do subtipo e entre CTR e |d de Cohen|; concordância com os grupos de IHC.
- Robustez: 200 reamostragens bootstrap e os valores de m vizinhos (1,5 a 2,5).

## 3. Resultados

### 3.1 A regra da derivada (`figures/m_selection.png`)

$\bar J$ tem o pico em m = 1,7, na saída do regime crisp, como nas simulações do artigo, e a regra escolhe
**m = 2,0**. Com m = 1,5 a partição é quase crisp (mediana da maior pertinência 0,99), os pesos se concentram
(max $a_{ij}$ = 0,79) e o ARI cai para 0,27. Entre m = 1,7 e 2,5, o ARI fica entre 0,410 e 0,434, e a ordem dos
$a_{ij}$ e do CTR se mantém (Spearman ≥ 0,97 nos dois). O m escolhido (2,0) tem o menor ARI dessa faixa.

### 3.2 Concordância com os subtipos (`tables/agreement.csv`)

| Método | ARI (PAM50) | NMI | Acurácia | FR | ARI (grupos de IHC) |
|---|---|---|---|---|---|
| FCM-MFCM | **0,419** | 0,506 | **71,3%** | 0,756 | 0,333 |
| FCM | **0,419** | **0,515** | 71,2% | 0,755 | 0,337 |
| **IMFCM** | 0,411 | 0,509 | 70,5% | 0,755 | 0,336 |
| FCM-S | 0,401 | 0,469 | 69,5% | 0,756 | 0,355 |
| FCM-WD | 0,395 | 0,461 | 69,6% | **0,867** | 0,323 |
| GK | 0,377 | 0,434 | 68,4% | 0,730 | **0,358** |
| FCM-D | 0,359 | 0,450 | 64,8% | 0,759 | 0,333 |
| MFCM | 0,027 | 0,032 | 33,9% | 0,751 | 0,023 |

**Com o IMFCM4, o IMFCM fica em 3º no ARI e em 2º no NMI**, a menos de 0,01 do melhor (com o IMFCM2 ele era o
primeiro, com ARI 0,436). O ARI moderado vem da separação entre luminal A e B, que a literatura descreve como um
contínuo de proliferação (Parker et al., 2009). Na tabela antiga do artigo, o ARI do FCM-MFCM aparecia como 0,420;
o valor é 0,41949, isto é, 0,419.

### 3.3 Validação pela patologia (`tables/clusters_vs_ihc.csv`)

| Cluster do IMFCM | HER2+ | HR+/HER2− | Triplo-negativo |
|---|---|---|---|
| LumA | 25 | 208 | 0 |
| LumB | 41 | 242 | 3 |
| **Her2** | **79** | 2 | 0 |
| **Basal** | 12 | 25 | **116** |

- 98% dos tumores do cluster Her2 com IHC são HER2+ na patologia (79 de 81).
- 76% do cluster Basal são triplo-negativos (116 de 153), próximo dos 77% de Bertucci et al. (2008). Os demais são,
  sobretudo, HR+.

### 3.4 Interpretação (`figures/profiles.png`, `figures/imfcm_weights.png`)

Os perfis dos clusters acertam **100%** dos sinais esperados pela literatura (14 de 14 células com expectativa definida).
Os $a_{ij}$ variam pouco (0,18 a 0,22); o CTR é concentrado: em cada cluster, os três genes de maior CTR somam de 86%
a 98% de $B_i$.

| Cluster | $a_{ij}$: maior / menor (% mantido no bootstrap) | CTR: maior (% mantido) | Leitura e literatura |
|---|---|---|---|
| **Her2** | MKI67 (100%) / **ERBB2** (92%) e GRB7 | **ERBB2** 0,468 (100%), depois GRB7 0,435 | O amplicon HER2 define o subtipo (maior CTR). ERBB2 e GRB7 recebem o **menor** peso porque o nível de amplificação varia muito entre os tumores: são os genes menos homogêneos do subtipo (1/DP = 0,76 e 0,70). |
| **Basal** | GRB7 (54%) / **ESR1** (100%) | **ESR1** 0,422 (100%), depois PGR 0,305 | A negatividade dos receptores hormonais define o grupo. O menor peso em ESR1 reflete a minoria de tumores basais com ER (Bertucci et al., 2008): no cluster, os ER+ pela IHC têm pertinência menor que os ER− (mediana 0,60 contra 0,75). |
| **LumB** | ERBB2 (80%) / **PGR** (81%), com MKI67 quase igual | **ESR1** 0,458 (96%), depois PGR 0,320 | Luminal pelo receptor de estrogênio. O PR é baixo e heterogêneo no luminal B (Prat et al., 2013). MKI67 quase não contribui (0,006); o cluster tem a menor parcela de B (0,076). |
| **LumA** | ERBB2/ESR1 (empatados; 52,5%) / **MKI67** (100%) | **MKI67** 0,449 (93%), depois PGR 0,313 e ESR1 0,219 | Proliferação baixa e receptores hormonais altos (Cheang et al., 2009). MKI67 é o gene menos homogêneo do subtipo. |

Coerência quantitativa: Spearman entre CTR e |d| de 0,63 no conjunto (1,00 no LumA e no Basal, 0,90 no Her2 e 0,40
no LumB); entre $a_{ij}$ e 1/DP de 0,35 (0,90 no LumA, 0,80 no Her2, −0,30 no LumB e −0,90 no Basal).

### 3.5 Estabilidade e pertinências

- Jaccard bootstrap de 0,92 a 0,99 por cluster; ARI mediano no bootstrap de 0,91.
- Os 279 tumores com cluster diferente do PAM50 têm pertinência máxima menor (mediana 0,55 contra 0,64;
  Mann-Whitney p = 3,7 × 10⁻¹²; AUC = 0,64). 210 deles são trocas entre luminal A e B.

## 4. Limitações

1. **Circularidade parcial com o PAM50:** os cinco genes fazem parte da assinatura PAM50. Por isso, a validação
   principal deve ser a da patologia (IHC), que é independente.
2. **Escolha do painel:** o painel tem justificativa a priori (Oncotype DX), mas foi escolhido depois de testar outros
   (seção de triagem em `applications/nhanes_thyroid_application/REPORT.md`). O texto do artigo agora declara isso.
   A triagem foi feita com o IMFCM2; só o painel de quatro genes de IHC foi reconferido com o IMFCM4 (m = 1,3,
   partição quase crisp, max $a_{ij}$ = 0,94, ARI 0,27).
3. **Contraste dos $a_{ij}$ moderado** (0,18 a 0,22), embora estável nas reamostragens; no LumB e no Basal, o peso não
   segue a homogeneidade (1/DP).
4. **Luminal A × B:** a separação é parcial, como esperado pela biologia.
5. **Desempenho:** com o IMFCM4, o IMFCM não tem mais o melhor ARI; a aplicação vale pela interpretação, não pela
   concordância.

## 5. Comparação com a aplicação da tireoide (UCI)

A aplicação da tireoide ainda usa o IMFCM2 e não foi refeita com o IMFCM4.

| | Tireoide (Coomans, UCI) | Câncer de mama (TCGA) |
|---|---|---|
| Atualidade e relevância | 1983, exames obsoletos | 2018, tema central da oncologia |
| Regra de m | m = 2,2, sem ajuste | m = 2,0, sem ajuste |
| Desempenho do IMFCM | intermediário | 3º no ARI, a menos de 0,01 do melhor |
| Verdade independente | diagnóstico clínico | IHC da patologia (e PAM50, parcialmente circular) |
| $a_{ij}$ coerente | sim (contraste pequeno) | em 2 de 4 subtipos (contraste moderado); CTR coerente em 3 de 4 |

**Recomendação:** usar o câncer de mama como aplicação principal. A tireoide pode ficar como validação curta ou no
material suplementar.

## Referências citadas

Bertucci et al. (2008) Int J Cancer 123:236–240 · Cheang et al. (2009) J Natl Cancer Inst 101:736–750 ·
Paik et al. (2004) N Engl J Med 351:2817–2826 · Parker et al. (2009) J Clin Oncol 27:1160–1167 ·
Perou et al. (2000) Nature 406:747–752 · Prat et al. (2013) J Clin Oncol 31:203–209 ·
Sørlie et al. (2001) PNAS 98:10869–10874 · TCGA Network (2012) Nature 490:61–70.
