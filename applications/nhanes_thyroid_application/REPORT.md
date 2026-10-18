# Teste de viabilidade: perfil tireoidiano do NHANES 2007–2012 com IMFCM

**Veredito: não recomendo como aplicação do artigo.** A regra da 3ª derivada funciona, e os perfis e o CTR são
coerentes com a literatura, mas os pesos $a_{ij}$ não diferenciam os clusters: o maior peso é o T3 livre em
todos eles. Como o $a_{ij}$ é o ponto central da interpretação do IMFCM, a base não sustenta o argumento.

## Dados

- NHANES 2007–2008, 2009–2010 e 2011–2012 (CDC/NCHS; não é da UCI). Adultos com 20 anos ou mais, não gestantes,
  com os cinco exames: **n = 8.652**.
- Variáveis do agrupamento: log TSH, T4 livre, T4 total, T3 livre e T3 total, padronizados.
- Validação externa, fora do agrupamento: uso de levotiroxina (n = 572), uso de estrogênio (n = 278, sem
  levotiroxina) e anti-TPO positivo sem tratamento (n = 700).

Os grupos externos têm as assinaturas descritas na literatura (médias em z):

| Grupo | TSH | T4 livre | T4 total | T3 livre | T3 total | Referência |
|---|---|---|---|---|---|---|
| Levotiroxina | −0,10 | +0,85 | +0,66 | −0,47 | −0,52 | Peterson et al. (2016), com o próprio NHANES |
| Estrogênio | 0,00 | −0,22 | +0,48 | −0,09 | +0,63 | Arafah (2001): TBG alta |
| Anti-TPO+ | +0,41 | −0,12 | −0,10 | −0,03 | −0,04 | Hollowell et al. (2002) |

## Resultados (k = 4; o critério de admissibilidade foi dispensado)

- **Regra de m:** a 3ª derivada escolhe m = 2,0 para k = 2, 3 e 4. A curva de $\bar J$ tem o mesmo pico na saída
  do regime crisp (m = 1,7) visto nas simulações. Para k = 4, m = 2,0 seria admissível mesmo pelo critério antigo.
- **Clusters × grupos externos:** cada grupo se concentra num cluster diferente (levotiroxina, OR = 5,1;
  estrogênio, OR = 2,5; anti-TPO+, OR = 1,7). Os perfis desses clusters acertam 100% dos sinais esperados.
- **CTR:** coerente para levotiroxina (T4 total e livre lideram; Spearman com |d| = 0,80) e estrogênio (T3 total
  lidera; 0,70); incoerente para anti-TPO+ (−0,20).
- **$a_{ij}$:** entre 0,19 e 0,21, com o T3 livre como maior peso em todos os clusters (100% das reamostragens).
  Spearman entre $a_{ij}$ e a homogeneidade dentro do grupo: 0,02 no conjunto. Resultado igual com k = 3.
- **Limitações adicionais:** os grupos externos são minorias (3% a 8%), então os clusters são eixos de um contínuo
  populacional, não grupos clínicos nítidos (AUC da pertinência de 0,58 a 0,68). O IMFCM não supera os
  competidores (o GK concentra melhor os usuários de levotiroxina).

## Outras bases testadas na mesma triagem

| Base | p | m da regra | Resultado |
|---|---|---|---|
| SDSS DR18 (estrela, galáxia, quasar; cores ugriz) | 4 | 1,3 | Partição crisp e pesos concentrados (até 0,92); ARI 0,34. Descartada. |
| TCGA BRCA, ESR1/PGR/ERBB2/MKI67 | 4 | 1,3 | Crisp, pesos concentrados; ARI 0,27. Descartada. |
| TCGA BRCA, + KRT5 ou + FOXA1 | 5 | 2,0 / 1,3 | Pesos uniformes ou concentrados; ARI ≤ 0,41. Descartadas. |
| **TCGA BRCA, ESR1/PGR/ERBB2/GRB7/MKI67** | 5 | 2,0 | **Coerente; desenvolvida em `applications/brca_application`.** |

O painel escolhido não é arbitrário: são os genes dos grupos estrogênio, HER2 e proliferação do escore de 21 genes
(Paik et al., 2004). Mesmo assim, a escolha veio depois de testar outros painéis, o que deve ser declarado.

Código: `core.py`, `selection.py`, `run_selection.py`, `validation.py` e `run_all.py`; tabelas em `results/tables`.
