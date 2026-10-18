# Teste de viabilidade: perfil tireoidiano do NHANES 2007–2012

Resultado negativo para o artigo (os pesos $a_{ij}$ não diferenciam os clusters); detalhes e triagem de outras
bases em `REPORT.md`.

```bash
cd applications/nhanes_thyroid_application
python run_selection.py   # regra de m para k = 2..5 (k = 5 não foi concluído)
python run_all.py 4       # ajuste, interpretação e validação externa para k = 4
```
