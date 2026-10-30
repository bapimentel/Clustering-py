#!/usr/bin/env bash
# Replicates the ECG200 application (section, figures and results). Every step writes to ./results, ./figures or ./latex.
set -e
cd "$(dirname "$0")"
python download_data.py
python 01_m_selection.py
python 02_main_analysis.py
python 03_bootstrap.py
python 04_m_grid.py
python 05_figures.py
python 06_tables_and_results.py
