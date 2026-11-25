# Números citados no guia (gerados por make_figures.py)

## Exemplo de normalização (aula)
| Objeto | filhos | renda | filhos (min-max) | renda (min-max) |
| --- | --- | --- | --- | --- |
| A | 2 | 1500 | 0.0000 | 0.0000 |
| B | 3 | 2200 | 0.1667 | 0.4667 |
| C | 8 | 2000 | 1.0000 | 0.3333 |
| D | 7 | 3000 | 0.8333 | 1.0000 |
bruto: d(A,B)=700.0007 d(A,C)=500.0360; normalizado: d(A,B)=0.4955 d(A,C)=1.0541; quadrado normalizado: 0.2456, 1.1111

## K-means nos 7 clientes (início: A e C)
### iteração 1: protótipos antes = [[1.0, 2.0], [3.0, 3.0]]
| Cliente | d até y1 | d até y2 | group |
| --- | --- | --- | --- |
| A | 0.00 | 5.00 | 1 |
| B | 2.00 | 5.00 | 1 |
| C | 5.00 | 0.00 | 2 |
| D | 13.00 | 2.00 | 2 |
| E | 34.00 | 13.00 | 2 |
| F | 45.00 | 20.00 | 2 |
| G | 52.00 | 25.00 | 2 |
novos protótipos = [[1.5, 1.5], [5.4, 4.6]], J = 19.4000

### iteração 2: protótipos antes = [[1.5, 1.5], [5.4, 4.6]]
| Cliente | d até y1 | d até y2 | group |
| --- | --- | --- | --- |
| A | 0.50 | 26.12 | 1 |
| B | 0.50 | 24.52 | 1 |
| C | 4.50 | 8.32 | 1 |
| D | 12.50 | 2.32 | 2 |
| E | 32.50 | 0.52 | 2 |
| F | 42.50 | 2.72 | 2 |
| G | 50.50 | 4.52 | 2 |
novos protótipos = [[2.0, 2.0], [6.0, 5.0]], J = 12.0000

### iteração 3: protótipos antes = [[2.0, 2.0], [6.0, 5.0]]
| Cliente | d até y1 | d até y2 | group |
| --- | --- | --- | --- |
| A | 1.00 | 34.00 | 1 |
| B | 1.00 | 32.00 | 1 |
| C | 2.00 | 13.00 | 1 |
| D | 8.00 | 5.00 | 2 |
| E | 25.00 | 0.00 | 2 |
| F | 34.00 | 1.00 | 2 |
| G | 41.00 | 2.00 | 2 |
novos protótipos = [[2.0, 2.0], [6.0, 5.0]], J = 12.0000

## K-means passo a passo em 3 nuvens (90 pontos)
J por iteração: 471.1, 423.0, 416.6, 369.1, 120.6, 109.3, 109.3
mínimos locais: J bom=109.3 (7 it), J ruim=420.4 (2 it)
elbow J(k): k=1: 903.8, k=2: 429.4, k=3: 109.3, k=4: 92.8, k=5: 79.5, k=6: 67.3, k=7: 60.1, k=8: 54.5
D distances to final K-means prototypes: [8.0, 5.0], fuzzy u1 = 0.3846; projection s = 0.560
## Por que m: um objeto, d1 = 1, d2 = 4
| u1 | J (m=1) | J (m=1.5) | J (m=2) | J (m=3) |
| --- | --- | --- | --- | --- |
| 0.0 | 4.000 | 4.000 | 4.000 | 4.000 |
| 0.2 | 3.400 | 2.952 | 2.600 | 2.056 |
| 0.4 | 2.800 | 2.112 | 1.600 | 0.928 |
| 0.6 | 2.200 | 1.477 | 1.000 | 0.472 |
| 0.8 | 1.600 | 1.073 | 0.800 | 0.544 |
| 1.0 | 1.000 | 1.000 | 1.000 | 1.000 |
melhor u1: m=1.5: 0.9412, m=2: 0.8000, m=3: 0.6667, m=5: 0.5858

## FCM nos 7 clientes (m = 2, início A e C, eps = 1e-4)
| Cliente | d1 | d2 | u1 | u2 | u1^2 | u2^2 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 5 | 1.000 | 0.000 | 1.0000 | 0.0000 |
| B | 2 | 5 | 0.714 | 0.286 | 0.5102 | 0.0816 |
| C | 5 | 0 | 0.000 | 1.000 | 0.0000 | 1.0000 |
| D | 13 | 2 | 0.133 | 0.867 | 0.0178 | 0.7511 |
| E | 34 | 13 | 0.277 | 0.723 | 0.0765 | 0.5233 |
| F | 45 | 20 | 0.308 | 0.692 | 0.0947 | 0.4793 |
| G | 52 | 25 | 0.325 | 0.675 | 0.1054 | 0.4561 |
grupo 1: sum w = 1.8046; sum w*x = [3.9512, 4.0697]; y = [2.1895, 2.2552]
grupo 2: sum w = 3.2914; sum w*x = [15.8551, 13.8355]; y = [4.8171, 4.2035]
parcelas de J: A=0.0000, B=1.4286, C=0.0000, D=1.7333, E=9.4043, F=13.8462, G=16.8831; J(1) = 43.2954
| t | y1 | y2 | J(t) | abs(J(t) - J(t-1)) |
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
| Cliente | u1 | u2 | group |
| --- | --- | --- | --- |
| A | 0.967 | 0.033 | 1 |
| B | 0.965 | 0.035 | 1 |
| C | 0.923 | 0.077 | 1 |
| D | 0.528 | 0.472 | 1 |
| E | 0.012 | 0.988 | 2 |
| F | 0.011 | 0.989 | 2 |
| G | 0.023 | 0.977 | 2 |

## Pétalas da Iris, k=3: FCM ARI = 0.851, K-means ARI = 0.886; flores com maior pertinência < 0.6: 7
## GK à mão
c1=[2. 2.], c2=[8. 2.], F1=[[2.0, 0.0], [0.0, 0.5]], F2=[[0.5, 0.0], [0.0, 0.5]], detF1=1.0000, detF2=0.2500, A1=[[0.5, 0.0], [0.0, 2.0]], A2=[[1.0, 0.0], [0.0, 1.0]]
Q: Euclid d = [np.float64(9.0), np.float64(9.0)], u1 = 0.5000; GK d = [np.float64(4.5), np.float64(9.0)], u1 = 0.6667; GK J part = 3.0000
R: Euclid d = [np.float64(4.0), np.float64(40.0)], u1 = 0.9091; GK d = [np.float64(8.0), np.float64(40.0)], u1 = 0.8333; GK J part = 6.6667
distâncias GK dos membros do grupo 1: [np.float64(2.0), np.float64(2.0), np.float64(2.0), np.float64(2.0)]
exercício: F = [[2.5, 1.5], [1.5, 2.5]], det = 4.0000, A = [[1.25, -0.75], [-0.7500000000000001, 1.25]], d(2,2) = 4.0000, d(-1,1) = 4.0000

## Faixas paralelas: FCM ARI = 0.001, GK ARI = 1.000
covariâncias do GK: [[[4.509, -0.001], [-0.001, 0.122]], [[4.805, 0.178], [0.178, 0.153]]]; dets [0.5495, 0.7048]
## MFCM nos 7 clientes (m = 2, início A e C)
| Cliente | d11 | d12 | d21 | d22 | u11 | u12 | u21 | u22 | u1 | u2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 4 | 1 | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 1.000 | 0.000 |
| B | 1 | 1 | 1 | 4 | 0.3077 | 0.3077 | 0.3077 | 0.0769 | 0.615 | 0.385 |
| C | 4 | 1 | 0 | 0 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.000 | 1.000 |
| D | 9 | 4 | 1 | 1 | 0.0471 | 0.1059 | 0.4235 | 0.4235 | 0.153 | 0.847 |
| E | 25 | 9 | 9 | 4 | 0.0781 | 0.2169 | 0.2169 | 0.4881 | 0.295 | 0.705 |
| F | 36 | 9 | 16 | 4 | 0.0615 | 0.2462 | 0.1385 | 0.5538 | 0.308 | 0.692 |
| G | 36 | 16 | 16 | 9 | 0.1053 | 0.2368 | 0.2368 | 0.4211 | 0.342 | 0.658 |
y[1][visitas]: sum w = 0.36785, sum w*x = 0.58887, value = 1.6008; weights = [0.25, 0.0947, 0.0, 0.0022, 0.0061, 0.0038, 0.0111]
y[1][gasto]: sum w = 0.51963, sum w*x = 1.51431, value = 2.9142; weights = [0.25, 0.0947, 0.0, 0.0112, 0.0471, 0.0606, 0.0561]
y[2][visitas]: sum w = 0.64637, sum w*x = 2.46604, value = 3.8152; weights = [0.0, 0.0947, 0.25, 0.1794, 0.0471, 0.0192, 0.0561]
y[2][gasto]: sum w = 1.15754, sum w*x = 5.26192, value = 4.5458; weights = [0.0, 0.0059, 0.25, 0.1794, 0.2382, 0.3067, 0.1773]
J(1) = 8.6884
| t | y1 | y2 | J(t) | abs(J(t) - J(t-1)) |
| --- | --- | --- | --- | --- |
| 1 | (1.601, 2.914) | (3.815, 4.546) | 8.6884 | - |
| 2 | (1.669, 2.992) | (4.071, 5.200) | 2.2028 | 6.48556 |
| 3 | (1.682, 2.930) | (4.009, 5.275) | 1.0246 | 1.17824 |
| 4 | (1.706, 2.907) | (4.005, 5.293) | 0.9955 | 0.02903 |
| 5 | (1.726, 2.892) | (4.004, 5.298) | 0.9921 | 0.00339 |
| 6 | (1.743, 2.879) | (4.004, 5.299) | 0.9906 | 0.00152 |
| 7 | (1.757, 2.868) | (4.004, 5.299) | 0.9896 | 0.00099 |
| 8 | (1.768, 2.858) | (4.004, 5.299) | 0.9889 | 0.00069 |
| 9 | (1.778, 2.849) | (4.004, 5.299) | 0.9884 | 0.00049 |
| 10 | (1.786, 2.841) | (4.004, 5.299) | 0.9881 | 0.00036 |
| 11 | (1.793, 2.833) | (4.004, 5.299) | 0.9878 | 0.00028 |
| 12 | (1.798, 2.827) | (4.004, 5.299) | 0.9876 | 0.00021 |
| 13 | (1.804, 2.821) | (4.004, 5.299) | 0.9874 | 0.00017 |
| 14 | (1.808, 2.815) | (4.004, 5.299) | 0.9873 | 0.00014 |
| 15 | (1.813, 2.810) | (4.004, 5.299) | 0.9871 | 0.00012 |
| 16 | (1.816, 2.805) | (4.004, 5.299) | 0.9870 | 0.00010 |
| Cliente | u11 | u12 | u21 | u22 | u1 | u2 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.467 | 0.470 | 0.034 | 0.028 | 0.937 | 0.063 |
| B | 0.979 | 0.011 | 0.009 | 0.002 | 0.990 | 0.010 |
| C | 0.024 | 0.936 | 0.034 | 0.006 | 0.960 | 0.040 |
| D | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| E | 0.005 | 0.018 | 0.021 | 0.956 | 0.023 | 0.977 |
| F | 0.003 | 0.018 | 0.010 | 0.969 | 0.021 | 0.979 |
| G | 0.016 | 0.043 | 0.049 | 0.892 | 0.059 | 0.941 |
relevance r_iv (rows = groups, cols = visits, spending): [[0.5, 0.5], [0.288, 0.712]]; column sums of u_ijv: [[1.495, 1.496], [1.156, 2.853]]
A: weight of visits/spending w = [0.501, 0.499]; votes (rows = group 1, 2; cols = visits, spending) = [[0.932, 0.943], [0.068, 0.057]]
B: weight of visits/spending w = [0.988, 0.012]; votes (rows = group 1, 2; cols = visits, spending) = [[0.991, 0.849], [0.009, 0.151]]
C: weight of visits/spending w = [0.058, 0.942]; votes (rows = group 1, 2; cols = visits, spending) = [[0.417, 0.993], [0.583, 0.007]]
D: weight of visits/spending w = [1.0, 0.0]; votes (rows = group 1, 2; cols = visits, spending) = [[0.0, 0.544], [1.0, 0.456]]
E: weight of visits/spending w = [0.026, 0.974]; votes (rows = group 1, 2; cols = visits, spending) = [[0.185, 0.018], [0.815, 0.982]]
F: weight of visits/spending w = [0.013, 0.987]; votes (rows = group 1, 2; cols = visits, spending) = [[0.25, 0.018], [0.75, 0.982]]
G: weight of visits/spending w = [0.065, 0.935]; votes (rows = group 1, 2; cols = visits, spending) = [[0.25, 0.046], [0.75, 0.954]]
toy vote matrix V = [[0.78, 0.929], [0.829, 0.843]]
iteration 1, customer D: w = [0.471, 0.529], votes = [[0.1, 0.2], [0.9, 0.8]]
A: group 1, share of visits/spending in its membership = [0.498, 0.502]
B: group 1, share of visits/spending in its membership = [0.989, 0.011]
C: group 1, share of visits/spending in its membership = [0.025, 0.975]
D: group 2, share of visits/spending in its membership = [1.0, 0.0]
E: group 2, share of visits/spending in its membership = [0.022, 0.978]
F: group 2, share of visits/spending in its membership = [0.01, 0.99]
G: group 2, share of visits/spending in its membership = [0.052, 0.948]
protótipos finais: [[1.816, 2.805], [4.004, 5.299]]

## Comparação nos 7 clientes (pertinência ao grupo 1, o grupo de A)
| Cliente | K-means | FCM | GK | MFCM |
| --- | --- | --- | --- | --- |
| A | 1 | 0.967 | 1.000 | 0.937 |
| B | 1 | 0.965 | 1.000 | 0.990 |
| C | 1 | 0.923 | 0.000 | 0.960 |
| D | 0 | 0.528 | 0.000 | 0.000 |
| E | 0 | 0.012 | 0.000 | 0.023 |
| F | 0 | 0.011 | 0.000 | 0.021 |
| G | 0 | 0.023 | 0.000 | 0.059 |
GK final covariances: [[[0.25, -0.25], [-0.25, 0.25]], [[2.6397, 1.5598], [1.5598, 1.0399]]], J = 5.5860, it = 53

## Índice de Rand fuzzy à mão (a, b na classe 1; c na classe 2)
FR(fuzzy) = 0.5667; FR(crisp correct) = 1.0000; FR(uniform) = 0.3333

## Comparação sintética (melhor de 30 inícios, m = 2)
Faixas paralelas | FCM: ARI = 0.001, FR = 0.499, J = 515.454, prototypes = [[-2.182, 0.926], [1.343, 1.197]]
Faixas paralelas | GK: ARI = 1.000, FR = 0.898, J = 286.337, prototypes = [[-0.337, -0.047], [-0.148, 2.181]]
Faixas paralelas | MFCM: ARI = 0.671, FR = 0.780, J = 13.452, prototypes = [[-0.062, -0.075], [1.325, 2.165]]
Grupos redondos | FCM: ARI = 0.980, FR = 0.884, J = 198.998, prototypes = [[-0.142, -0.03], [3.979, 0.974]]
Grupos redondos | GK: ARI = 0.980, FR = 0.863, J = 193.236, prototypes = [[-0.161, -0.015], [3.949, 0.964]]
Grupos redondos | MFCM: ARI = 0.460, FR = 0.697, J = 17.199, prototypes = [[-0.529, -0.536], [4.252, 0.979]]
Faixas paralelas: FR da resposta uniforme (todas as pertinências 1/2) = 0.497
Grupos redondos: FR da resposta uniforme (todas as pertinências 1/2) = 0.497

## MFCM vence: duas faixas finas paralelas que diferem só na variável 2 (200 + 100 objetos)
FCM: protótipos = [[-2.866, -0.059], [3.304, -0.063]]
GK: protótipos = [[-2.806, -0.054], [3.194, -0.061]]
MFCM: protótipos = [[4.436, -0.002], [5.008, -0.178]]
| Método | ARI | FR |
| --- | --- | --- |
| FCM | -0.00 | 0.51 |
| GK | -0.00 | 0.51 |
| MFCM | 0.82 | 0.82 |
FR da resposta uniforme = 0.554
matriz de participação A do MFCM (linhas = grupos, colunas = variável 1, variável 2): [[0.022, 0.978], [0.052, 0.948]]
matriz de votos V do MFCM: [[0.577, 0.92], [0.484, 0.893]]
P1: weights w_jv = [0.0, 1.0], votes pi_ijv (rows groups) = [[0.529, 1.0], [0.471, 0.0]]
P2: weights w_jv = [0.0, 1.0], votes pi_ijv (rows groups) = [[0.099, 1.0], [0.901, 0.0]]
P3: weights w_jv = [0.0, 1.0], votes pi_ijv (rows groups) = [[0.53, 0.067], [0.47, 0.933]]
P4: weights w_jv = [0.007, 0.993], votes pi_ijv (rows groups) = [[0.04, 0.006], [0.96, 0.994]]
| Objeto | (x1, x2) | grupo real | FCM u1 | GK u1 | MFCM u1 | u11 | u12 | u21 | u22 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | (-5.02, -0.003) | 1 | 0.937 | 0.926 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P2 | (5.29, -0.003) | 1 | 0.056 | 0.077 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P3 | (-4.90, -0.141) | 2 | 0.942 | 0.900 | 0.067 | 0.000 | 0.067 | 0.000 | 0.933 |
| P4 | (5.16, -0.165) | 2 | 0.051 | 0.119 | 0.006 | 0.000 | 0.006 | 0.007 | 0.987 |

## MFCM vence: três faixas finas paralelas (uma amostra, semente 42, melhor de 40 inícios, m = 2)
matriz de participação A do MFCM nas três faixas (linhas = grupos, colunas = x, y): [[0.036, 0.964], [0.036, 0.964], [0.07, 0.93]]
matriz de votos V do MFCM: [[0.378, 0.831], [0.331, 0.882], [0.432, 0.827]]
protótipos do MFCM: [[-2.348, -0.008], [1.83, -0.135], [0.598, 0.097]]
| Método | ARI | FR |
| --- | --- | --- |
| FCM | -0.00 | 0.66 |
| GK | 0.40 | 0.72 |
| MFCM | 0.56 | 0.80 |
FR da resposta uniforme = 0.618

## Estudo de replicação (20 amostras novas por conjunto, melhor de 15 inícios, m = 2): média (dp)
| Dados | FCM ARI / FR | GK ARI / FR | MFCM ARI / FR |
| --- | --- | --- | --- |
| duas faixas finas | 0.00 (0.00) / 0.52 (0.00) | 0.09 (0.25) / 0.54 (0.08) | 0.76 (0.05) / 0.81 (0.02) |
| três faixas finas | -0.01 (0.01) / 0.66 (0.00) | 0.39 (0.09) / 0.72 (0.02) | 0.50 (0.03) / 0.79 (0.01) |

## MFCM na Iris, 4 variáveis (z-score, k = 3, melhor de 50 inícios, m = 2)
MFCM ARI = 0.457, FR = 0.811; FCM ARI = 0.630, FR = 0.764; uniform FR = 0.553
confusão (linhas setosa, versicolor, virginica; colunas grupos 1-3 do MFCM): [[44, 0, 6], [6, 35, 9], [1, 12, 37]]
protótipos em cm: [[5.03, 2.4, 1.49, 0.2], [6.0, 2.6, 4.87, 1.3], [6.38, 3.0, 5.91, 2.06]]
| A (participação) | compr. sépala | larg. sépala | compr. pétala | larg. pétala |
| --- | --- | --- | --- | --- |
| grupo 1 | 0.15 | 0.08 | 0.29 | 0.48 |
| grupo 2 | 0.17 | 0.16 | 0.32 | 0.35 |
| grupo 3 | 0.19 | 0.51 | 0.16 | 0.13 |
| V (voto) | compr. sépala | larg. sépala | compr. pétala | larg. pétala |
| --- | --- | --- | --- | --- |
| grupo 1 | 0.83 | 0.23 | 0.90 | 0.86 |
| grupo 2 | 0.53 | 0.43 | 0.85 | 0.73 |
| grupo 3 | 0.58 | 0.84 | 0.51 | 0.63 |
médias das espécies (cm): [[5.01, 3.42, 1.46, 0.24], [5.94, 2.77, 4.26, 1.33], [6.59, 2.97, 5.55, 2.03]]
flor 1 [5.1, 3.5, 1.4, 0.2] (setosa): u = [1.0, 0.0, 0.0], w = [0.0, 0.0, 0.0, 1.0], votes (rows groups) = [[0.99, 0.14, 1.0, 1.0], [0.01, 0.2, 0.0, 0.0], [0.0, 0.66, 0.0, 0.0]]
flor 51 [7.0, 3.2, 4.7, 1.4] (versicolor): u = [0.006, 0.94, 0.054], w = [0.01, 0.03, 0.61, 0.35], votes (rows groups) = [[0.07, 0.05, 0.0, 0.01], [0.26, 0.1, 0.98, 0.97], [0.67, 0.85, 0.02, 0.02]]
flor 78 [6.7, 3.0, 5.0, 1.7] (versicolor): u = [0.0, 0.0, 1.0], w = [0.0, 1.0, 0.0, 0.0], votes (rows groups) = [[0.03, 0.0, 0.0, 0.03], [0.17, 0.0, 0.98, 0.44], [0.8, 1.0, 0.02, 0.53]]
flor 101 [6.3, 3.3, 6.0, 2.5] (virginica): u = [0.002, 0.023, 0.975], w = [0.25, 0.01, 0.74, 0.01], votes (rows groups) = [[0.0, 0.09, 0.0, 0.03], [0.06, 0.14, 0.01, 0.12], [0.93, 0.77, 0.99, 0.85]]

## Iris versicolor x virginica (comprimento e largura da pétala)
MFCM relevance on Iris (rows: group 1 = versicolor-like, group 2 = virginica-like; cols: petal length, petal width): [[0.346, 0.654], [0.371, 0.629]]
| Método | ARI | FR | accuracy | flores com 0.4 < u1 < 0.6 |
| --- | --- | --- | --- | --- |
| FCM | 0.70 | 0.76 | 92% | 7 |
| GK | 0.40 | 0.67 | 82% | 6 |
| MFCM | 0.57 | 0.73 | 88% | 3 |
FR da resposta uniforme = 0.495

## WDBC (569 x 30, z-score, melhor de 20 inícios, m = 2)
| Método | ARI | FR | accuracy | pacientes com 0.4 < u < 0.6 | iterations |
| --- | --- | --- | --- | --- | --- |
| FCM | 0.68 | 0.63 | 91.4% | 59 | 12 |
| GK | 0.41 | 0.55 | 82.1% | 309 | 31 |
| MFCM | 0.04 | 0.54 | 60.5% | 40 | 43 |
FR da resposta uniforme = 0.532

PCA explained variance PC1, PC2: [0.443, 0.19]
