# Controlled synthetic study of RMFCM and Auto-RMFCM

This folder holds an independent study. It reuses `methods/` and `metrics.py` from the repository without changing them; the earlier results in `results/` and `results_real/` are left untouched. The instructions for the study are in `Prompt_Experimentos_Sinteticos_RMFCM_Auto_RMFCM_Revisado.md`. The mathematical reference is the manuscript (`main.tex`, with the sections cited as `main(2).tex`).

## Reproduction (Windows PowerShell, from this folder)

```powershell
python -P tests/run_tests.py                 # 28 deterministic tests (formulation, calibration, metric audit)
python -P design.py                          # manifest: config/design.json, data/scenario_manifest.csv
python -P population.py                      # Bayes error / separation per condition
python -P run_experiments.py --stage main --block pilot --reps 0-29 --inits 20 --families motivating,motivating_fixedmean,motivating_trace,E08
python -P pilot_report.py                    # pre-registered rules -> R and B
powershell -File run_all.ps1                 # whole confirmation chain (block 'confirm', R = 100, B = 100)
python -P analyze.py confirm; python -P analyze_more.py confirm; python -P diagnostics.py all
python -P plot_results.py all; python -P make_report.py
```

Environment: Python 3.12, numpy, scipy, scikit-learn, pandas, statsmodels and matplotlib, all already used by the repository. One BLAS thread per process (`OMP_NUM_THREADS=1`); 15 worker processes on a machine with 16 logical CPUs.

## Files

| File | Content |
|---|---|
| `core.py` | Calibration rule with the eligible set J+; the reduced costs A, B, S; the same alternating loop as `methods/RMFCM.py` (tested to be identical), which also returns U, native V, J_local, J_global and gamma |
| `generators.py` | Gaussian mixtures with paired latent noise, fixed group sizes, extra columns (E08/E03), contamination, other latent shapes, dependence permutation, transformations; posterior and Bayes error |
| `design.py` | Pre-registered manifest of 448 conditions, 427 of them unique, deduplicated by population parameters |
| `run_experiments.py` | Runs and resumes `(condition, replica)` tasks; stages `main`, `grid`, `msens` |
| `evaluate.py` | ARI, NMI, FR, FARI/FJ (legacy and co-association), FS, minority P/R/F1, EV (induced and native), EU |
| `analyze.py`, `analyze_more.py` | Paired contrasts, bootstrap CIs, Wilcoxon or sign tests, Holm correction, factorial model, grid / regret / non-inferiority, m-sensitivity, E08 |
| `diagnostics.py` | Decision maps at fixed prototypes, fixed-prototype study, trajectories |
| `config/protocol.json` | Hypotheses, rules and margins registered before the pilot, plus the decision taken from the pilot |
| `results/raw/*.csv` | One row per (condition, replica, method) |
| `results/summaries/` | Aggregated tables |
| `report/` | `audit.md`, `report.md`, `synthetic_experiments.tex`, `supplementary.tex`, traceability matrix |
