$ErrorActionPreference = "Continue"
Set-Location C:\Users\bappi\Documents\Github\Clustering-py\experiments\synthetic_controlled
$env:OMP_NUM_THREADS = "1"
python -P population.py
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families motivating,motivating_fixedmean,motivating_trace --workers 15
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families E08 --workers 15
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families factorial --workers 15
python -P run_experiments.py --stage grid --block confirm --reps 0-99 --inits 100 --families motivating,E08 --max_priority 1 --workers 15
python -P run_experiments.py --stage msens --block confirm --reps 0-99 --inits 100 --ids C01,C03,C04,C05 --workers 15
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families E01,E02,E03,E07 --workers 15
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families E06,factorial_swap --workers 15
python -P run_experiments.py --stage main --block confirm --reps 0-99 --inits 100 --families E04,E05 --workers 15
