# Aplicação: subtipos moleculares do câncer de mama (TCGA) com IMFCM

945 tumores primários do TCGA BRCA PanCancer Atlas (cBioPortal), expressão de ESR1, PGR, ERBB2, GRB7 e MKI67.
O subtipo PAM50 e o status de receptores por imuno-histoquímica servem só para a validação.

```bash
cd applications/brca_application
python run_all.py   # baixa os dados (curl.exe) e roda tudo; usa o cache em results/cache
```

| Arquivo | Conteúdo |
|---|---|
| `core.py` | download, coorte, variáveis e assinatura esperada; ajuste do IMFCM com `methods/IMFCM4.py`; competidores importados de `thyroid_application/core.py` |
| `figures.py` | figuras no estilo do artigo |
| `run_all.py` | regra de m, ajustes, interpretação, validação, bootstrap e figuras |

Resultados e discussão em `REPORT.md`.
