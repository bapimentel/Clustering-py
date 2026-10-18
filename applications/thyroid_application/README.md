# Aplicação: estados funcionais da tireoide com IMFCM

Dados de Coomans et al. (1983; UCI `new-thyroid`): 215 pacientes, cinco exames de função tireoidiana e
diagnóstico clínico (eutireoidismo, hipertireoidismo e hipotireoidismo), usado só para a validação.
Nesta aplicação, a regra da 3ª derivada escolhe m sem ajuste, e os pesos $a_{ij}$ e os índices CTR e COR do
IMFCM são confrontados com a fisiologia descrita na literatura.

```bash
cd applications/thyroid_application
python run_all.py           # baixa os dados e roda tudo (usa o cache em results/cache)
python make_report_html.py  # gera REPORT.html a partir do REPORT.md
```

| Arquivo | Conteúdo |
|---|---|
| `core.py` | dados, métodos, regra de m com admissibilidade, interpretação e medidas de coerência |
| `figures.py` | figuras no estilo do artigo |
| `run_all.py` | pipeline completo |
| `make_report_html.py` | conversão do relatório para HTML, com as figuras embutidas |

Os resultados e a discussão estão em `REPORT.md` e `REPORT.html`.
