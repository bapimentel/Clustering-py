# Datasets 43–46: versões brutas (sem padronização) dos cenários 39–42

| ID | Baseado em | delta | rho | Variâncias (s1, s2, s3) | Grupos | Resultado do FCM-MF |
|----|-----------|-------|-----|--------------------------|--------|---------------------|
| 43 | 39 | 20 | 0.95 (grupo 3: −0.95) | 3.75, 18.75, 15000 | distintos | superior em ARI, NMI e FR |
| 44 | 40 | 20 | 0.70 (grupo 3: −0.70) | 3.75, 18.75, 15000 | distintos | superior em ARI, NMI e FR |
| 45 | 41 | 2  | 0.95 | 1, 1, 1 | idênticos | perde (FCM-PFCV, GK, FCM-M, FCM-CM, FCM-SM…) |
| 46 | 42 | 2  | 0.50 | 1, 1, 1 | idênticos | perde (FCM-PFCV, GK, FCM-CM, FCM-SM, FCM-WD…) |

- n = 100 objetos por grupo em todos os datasets.
- 43 → 44 e 45 → 46: muda apenas a correlação.
- 43/44 → 45/46: muda a variância (grupos distintos → idênticos).
- Os dados são gerados por `datasets.selectDataset(43..46)`.

## Organização

- `results/43` … `results/46`: um `.txt` por método (colunas ARI, NMI, FR; 100 linhas = 100 rodadas de Monte Carlo).
  Compatível com `stistics.coletar_txt('43', methods, {"ARI", "NMI", "FR"})`.
- `results/43.png` … `results/46.png`: rodada 1 de Monte Carlo de cada dataset (43/44 com zoom nos grupos 1 e 2).
- `results/43-46_summary/results_43_46.html`: tabelas (média, desvio-padrão, melhor em negrito, * = Wilcoxon p < 0.05 contra todos),
  figuras e p-valores do FCM-MF contra cada método.
- `results/43-46_summary/configs.json`: parâmetros e seeds.

## Protocolo

- mc = 100, rep = 100 para todos os 10 métodos; m = 2; melhor rodada escolhida pelo menor J.
- Em cada rodada de Monte Carlo i, todos os métodos recebem o mesmo dataset e os mesmos centros iniciais
  (`np.random.seed(first_seed + i)` antes de gerar os dados e `random.seed(first_seed + i)` antes de sortear os centros),
  o que permite o teste de Wilcoxon pareado.
- FCM-MF com a regularização relativa à escala global dos dados
  (`methods/FCM_MahalanobisFisher.py`: `Si = Si + lam * trace(cov(X)) / p * I`).
