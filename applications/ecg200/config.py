import os
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('ECG200_DATA', os.path.join(BASE, 'data'))
RESULTS = os.path.join(BASE, 'results')
FIGURES = os.path.join(BASE, 'figures')
LATEX = os.path.join(BASE, 'latex')
for _d in (DATA, RESULTS, FIGURES, LATEX):
    os.makedirs(_d, exist_ok=True)
