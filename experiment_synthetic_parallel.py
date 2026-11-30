"""Run one method of the synthetic experiments in its own process (command line).

run_experiment_synthetic_parallel.bat opens one window per method, each running this
script, so several methods use different CPU cores at the same time. Example:

    python experiment_synthetic_parallel.py --method FCM --dataset 39 --mc 100 --nrep 100

The scores of every Monte Carlo replication are saved to results/<dataset>/<method>.txt
(see experiment_synthetic.py for how a replication works).
"""
import argparse
import random
import time

import numpy as np

from experiment_synthetic import RESULTS_DIR, SEED, experiment
from methods.registry import AVAILABLE_METHODS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run one clustering method of the synthetic experiments in its own process."
    )
    parser.add_argument("--method", required=True, choices=AVAILABLE_METHODS)
    parser.add_argument("--dataset", type=int, default=39,
                        help="dataset id (see datasets_synthetic.py). Default: 39.")
    parser.add_argument("--mc", type=int, default=100,
                        help="Monte Carlo replications. Default: 100.")
    parser.add_argument("--nrep", type=int, default=100,
                        help="random initializations per replication. Default: 100.")
    parser.add_argument("--no-pca", action="store_true",
                        help="do not project the real datasets (ids 4-22) onto 2 principal components.")
    parser.add_argument("--plot", action="store_true",
                        help="save a scatter plot of the first sample as <results-dir>/<dataset>.png.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR),
                        help="output folder. Default: results/ next to this file.")

    args = parser.parse_args()

    method = args.method
    indexData = args.dataset
    mc = args.mc
    nRep = args.nrep
    temPCA = not args.no_pca

    np.random.seed(SEED)
    random.seed(SEED)

    print("=" * 60)
    print(f"Method:   {method}")
    print(f"Dataset:  {indexData}")
    print(f"MC:       {mc}")
    print(f"nRep:     {nRep}")
    print(f"PCA:      {temPCA}")
    print("=" * 60)

    start = time.time()

    experiment(
        indexData,
        mc,
        nRep,
        method,
        temPCA=temPCA,
        save_plot=args.plot,
        save_results=True,
        results_dir=args.results_dir,
    )

    end = time.time()
    print("=" * 60)
    print(f"Method finished: {method}")
    print(f"Total time: {end - start:.1f} s")
    print("=" * 60)
