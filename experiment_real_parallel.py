"""Run one method of the real-data experiments in its own process (command line).

run_experiment_real_parallel.bat opens one window per method, each running this
script, so the methods share the CPU cores. Every process sweeps the datasets
--first-dataset .. --last-dataset under the 8 preprocessing conditions of the study
(experiment_real.study_conditions) and writes to results_real/<METHOD>/, one folder
per method, so parallel processes never write the same CSV files:
    sweep_full_id<id>.csv     one row per condition (read by analysis_real.py)
    sweep_summary_id<id>.csv  best condition of the method
    sweep_pivot_id<id>.csv    mean ARI per condition

Example:
    python experiment_real_parallel.py --method FCM --first-dataset 1 --last-dataset 49
"""
import argparse
import time
from pathlib import Path

from datasets_real import REAL_DATASETS
from experiment_real import RESULTS_DIR, study_conditions, sweep_and_summarize
from methods.registry import AVAILABLE_METHODS


if __name__ == "__main__":
    # =======================================================================
    # PARALLEL RUN BY METHOD
    #
    # Each Python process receives exactly one method through --method.
    # The .bat file opens an independent process for each method.
    # The outputs go to results_real/<METHOD>/ so that parallel processes
    # never overwrite the same CSV files.
    # =======================================================================

    parser = argparse.ArgumentParser(
        description='Run a single clustering method on every dataset and condition.'
    )
    parser.add_argument(
        '--method',
        required=True,
        choices=AVAILABLE_METHODS,
        help='Method run by this process.'
    )
    parser.add_argument(
        '--mc',
        type=int,
        default=1,
        help='Number of external resamplings. Default: 1.'
    )
    parser.add_argument(
        '--nrep',
        type=int,
        default=200,
        help='Number of initializations per resampling. Default: 200.'
    )
    parser.add_argument(
        '--first-dataset',
        type=int,
        default=13,
        help='First dataset id. Default: 13.'
    )
    parser.add_argument(
        '--last-dataset',
        type=int,
        default=max(REAL_DATASETS),
        help=f'Last dataset id, inclusive. Default: {max(REAL_DATASETS)}.'
    )
    parser.add_argument(
        '--out-dir',
        default=str(RESULTS_DIR),
        help='Output folder; this method writes to <folder>/<METHOD> (default: results_real).'
    )
    args = parser.parse_args()

    method = args.method
    METHODS = [method]
    DATASETS = list(range(args.first_dataset, args.last_dataset + 1))
    mc = args.mc
    nRep = args.nrep

    # The 8 conditions of the real-data study.
    CONDITIONS = study_conditions()

    # Folder of this method only: no collision between processes.
    METHOD_RESULTS_DIR = Path(args.out_dir) / method
    METHOD_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('====================================================')
    print(f'PROCESS OF METHOD: {method}')
    print(f'Datasets: {DATASETS[0]} to {DATASETS[-1]}')
    print(f'mc={mc} | nRep={nRep}')
    print(f'Output: {METHOD_RESULTS_DIR}')
    print('====================================================')

    start = time.time()

    for indexData in DATASETS:
        sweep_and_summarize(
            indexData,
            METHODS,
            mc,
            nRep,
            conditions=CONDITIONS,
            out_dir=str(METHOD_RESULTS_DIR),
        )

    end = time.time()
    print('\n====================================================')
    print(f'Method {method} finished.')
    print(f'Total time: {end - start:.1f}s')
    print(f'Results in: {METHOD_RESULTS_DIR}')
    print('====================================================')
