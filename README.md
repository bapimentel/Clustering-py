
# Clustering-py

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Clustering-py** is a modular Python framework for executing, evaluating, and analyzing clustering algorithms — with a focus on fuzzy clustering methods. This project supports parameter tuning, metric logging, and reproducible experimental design using synthetic and real datasets.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Experiments](#-experiments)
- [Implemented Methods](#-implemented-clustering-methods)
- [Datasets](#-datasets-loader-datasetspy)
- [Results](#-results)
- [Statistical Analysis and Visualization](#-statistical-analysis-and-visualization)
- [Citing](#-citing)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧠 Overview

`Clustering-py` provides a flexible experimental environment for clustering tasks. It enables:

- Application of different fuzzy clustering methods (e.g., IMFCM, FCM variants)
- Tuning of algorithm parameters such as the fuzzifier \( m \)
- Monte Carlo simulations for robust statistical results
- Logging and analysis of clustering quality metrics
- Method comparison over multiple datasets

---

## 📁 Project Structure

```
├── csv/              # Raw CSV files for data input
├── datasets/         # Dataset handling and loading scripts
├── methods/          # Implementations of clustering algorithms
├── results/          # Generated results (metrics, outputs, logs)
├── experiment.py     # Main experimental pipeline
├── metrics.py        # Evaluation metrics (e.g., ARI, NMI, Silhouette)
├── stistics.py       # Statistical analysis and helper functions
├── report.ipynb      # Jupyter Notebook for visualization/reporting
```

---

## ⚙️ Installation

```bash
git clone https://github.com/bapimentel/Clustering-py.git
cd Clustering-py
pip install -r requirements.txt
```

---


## 🚀 Usage

You can run experiments in two ways:

### 1. Run with a fixed default fuzzifier value (m = 2.0)

Use the `experiment()` function for standard benchmarking:

```python
from experiment import experiment

mc = 100         # Monte Carlo simulations
nRep = 100       # Repetitions per configuration
indexData = 38   # Dataset ID
methods = ['IMFCM']

for m in methods:
    experiment(indexData, mc, nRep, m)
```

### 2. Run with fuzzifier parameter sweep

Use `experiment_parM()` to test multiple values of m:

```python
from experiment import experiment_parM

mc = 100
nRep = 100
indexData = 38
methods = ['IMFCM']
m_values = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]

for m in methods:
    experiment_parM(indexData, mc, nRep, m, m_values)
```

Both approaches save their results to the `results/` directory, where you can analyze them using `stistics.py` or `report.ipynb`.


```python
from experiment import experiment_parM
experiment_parM(indexData=32, mc=100, nRep=100, method='IMFCM', parM=[1.1, 1.3, ..., 5])
```

---


## 🧪 Experiments

The `experiment()` and `execute()` functions define how clustering methods are tested in a reproducible way using Monte Carlo simulations and random initializations of cluster centers.

### 🧬 How Experiments Work

Each experiment runs multiple independent clustering trials and records evaluation metrics to assess algorithm performance. Here's how it works:



### 🔁 Function: `experiment(indexData, mc, nRep, method)`

- **`indexData`**: ID of the dataset to use.
- **`mc`**: Number of Monte Carlo simulations (outer loop).
- **`nRep`**: Number of repetitions per simulation (inner loop).
- **`method`**: Clustering method to evaluate (e.g., `IMFCM`, `FCM_D`, etc.).

For each Monte Carlo repetition:

1. A **synthetic dataset** is selected.
2. **`nRep` random initializations** of cluster centers are created.
3. The clustering algorithm is called repeatedly using these centers via the `execute()` function.
4. The best result (with lowest objective function \( J \)) is selected.
5. Evaluation metrics are computed:
   - ARI (Adjusted Rand Index)
   - NMI (Normalized Mutual Information)
   - Silhouette Score
   - Davies-Bouldin Index
   - FR Index (Fuzzy-specific internal measure)
6. The process repeats `mc` times to compute **mean and standard deviation** across all trials.



### ⚙️ Function: `execute(nRep, dataset, centersAll, exec_time, method, parM=2)`

This function handles **repetitions within a Monte Carlo trial**:

- It runs the selected method `nRep` times, each time with a different random initialization.
- Among all repetitions, it selects the configuration that achieved the **minimum objective function \( J \)**.
- Returns the best labels, membership matrix, runtime, and other metadata.



### 🎯 Metrics Tracked per Trial

- `ARI`, `NMI`, `FR`
- Silhouette and Davies-Bouldin Index
- Objective function value \( J \)
- The fuzzifier value \( m \) used (especially important when running `experiment_parM()`)



### 📝 Output

At the end of each experiment:

- All metrics across Monte Carlo simulations are **aggregated**.
- The script prints **mean and standard deviation** of each metric.
- (Optionally) the metrics can be saved or used for further analysis via `stistics.py`.



💡 You can run the experiment using the default `m=2.0` or test multiple `m` values using `experiment_parM()`. See [Usage](#-usage) for code examples.


---

## 🧠 Implemented Clustering Methods

| Method Name      | Description                                                                                                              |
|------------------|--------------------------------------------------------------------------------------------------------------------------|
| `KMeans`         | Standard K-Means algorithm (hard clustering baseline). MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1, 281–297. [[Link]](https://projecteuclid.org/euclid.bsmsp/1200512992) |
| `GK`             | Gustafson and Kessel algorithm. Gustafson, D. E., & Kessel, W. C. (1979). *Fuzzy clustering with a fuzzy covariance matrix*. IEEE Conference on Decision and Control. [[Link]](https://ieeexplore.ieee.org/abstract/document/4046215) |
| `FCM`            | Fuzzy C-Means algorithm. Bezdek, J. C., Ehrlich, R., & Full, W. (1984). *FCM: The fuzzy c-means clustering algorithm*. Computers & Geosciences, 10(2–3), 191–203. [[Link]](https://doi.org/10.1016/0098-3004(84)90020-7) |
| `FCM_D`          | FCM with weighted distance by cluster and variable. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004)|
| `FCM_S`          | FCM with weighted distance by variable. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004) |
| `MFCM`           | Multivariate Fuzzy C-Means algorithm. Pimentel, B. A., & de Souza, R. M. C. R. (2013). *A multivariate fuzzy c-means method*. *Applied Soft Computing*, 13(4), 1592–1607. [[Link]](https://doi.org/10.1016/j.asoc.2012.12.024)|
| `FCM_WD`         | FCM using Weighted Distance and Membership degree. Pimentel, B. A., de Amorim Silva, R., & Costa, J. C. S. (2022). *Fuzzy C-means clustering algorithms with weighted membership and distance*. *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*, 30(4), 567–594. [[Link]](https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143)|
| `FCM_MFCM`         | Hybrid algorithm with FCM and MFCM. Pimentel, B. A., & Costa, J. C. S. (2022). *A hybrid algorithm for fuzzy clustering based on global and local membership degree*. In *2022 International Joint Conference on Neural Networks (IJCNN)* (pp. 1–8). IEEE. [[Link]](https://ieeexplore.ieee.org/document/9892394)|
| `IMFCM`          | Integrated MFCM – In preparation.     |

---

## 📂 Datasets Loader (`datasets.py`)

The `datasets.py` module handles the selection and loading of both real-world and synthetic datasets used throughout the experiments.

### 🔍 Function: `selectDataset(id)`

This function loads a dataset based on a numeric identifier. It returns a list containing:

- `X`: the unlabeled dataset as a NumPy array
- `y`: the reference labels (ground truth)
- `nClusters`: the number of expected clusters in the data
- `name`: the name/description of the dataset
- *(Optional)* `params`: for synthetic datasets, the parameters used in data generation

### 📚 Dataset Categories

- **Real-world datasets** (IDs 1–22): Collected from UCI, OpenML, or domain-specific repositories. Examples include Iris, Wine, Sonar, Heart, and more.
- **Synthetic datasets** (IDs 23–38): Programmatically generated with known structures such as:
  - Gaussian mixtures (2D/3D)
  - Beta, Arcsine, and Gumbel distributions
  - Exponential, spherical, and elliptical arrangements
  - Controlled class overlaps and variance

### 🛠️ Normalization Utilities

- `normalize()`: Applies z-score normalization to each column
- `normalize2()`: Applies min-max normalization per column

> These are not applied by default but can be enabled for preprocessing by uncommenting the relevant lines inside `selectDataset()`.

### 🧪 Example:

```python
from datasets import selectDataset

X, y, n_clusters, name = selectDataset(14)[:4]
print(f"Loaded {name} with {n_clusters} clusters and shape: {X.shape}")
```

This setup makes it easy to inject new datasets or simulate distributions for controlled testing of clustering algorithms.

---

## 📈 Results

The `results/` directory contains the outputs generated from each experiment. It is organized by dataset ID and experiment type:

### 📂 Folder Structure

```
results/
├── 31/              # Standard experiment for dataset 31
├── 31_m/            # Parameter variation experiment (m variation) for dataset 31
├── 32/
├── 32_m/
├── ...
├── PSO2/            # Results of experiments using IMFCM_PSO2 method
├── Normalizado/     # Possibly for normalized datasets or preprocessed results
├── 27.png           # Synthetic dataset visualization
├── 28.png
...
```

---

## 📊 Statistical Analysis and Visualization

### 📊 How to Use `stistics.py`

The `stistics.py` script allows you to analyze and visualize the results produced by the experiments. You can use it to compute statistics, perform hypothesis testing, generate plots, and print LaTeX tables for publication.

#### Example Usage:

```python
from stistics import *

# Define dataset and algorithms
dataset = '32'
methods = ['GK', 'FCM', 'FCM_D', 'FCM_S', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM']
metricas_desejadas = {"ARI", "NMI", "FR"}

# Collect metric data from result files
resultados = coletar_txt(dataset, methods, metricas_desejadas)

# Compute mean and standard deviation
estatisticas = coletar_estatisticas_resultados(resultados)

# Perform Wilcoxon test comparing IMFCM to other methods
p_valores_imfcm = teste_wilcoxon(resultados, metodo='IMFCM')

# (Optional) Compare IMFCM_PSO2 as well
p_valores_imfcm_pso = teste_wilcoxon(resultados, metodo='IMFCM_PSO2')

# Plot objective function J and its derivatives
plot_analysis_J_all(dataset)

# Plot ARI, NMI and FR for different m values
plot_metrics(dataset)

# Visualize Nemenyi critical difference test
plot_nemenyi_test(resultados)

# Generate LaTeX tables with mean and standard deviation
print_latex_tables(estatisticas, methods, dataset)
```

All plots and summaries are saved inside the `results/` directory or displayed during execution. You can customize the dataset and metrics as needed.


The `stistics.py` script offers a complete statistical evaluation pipeline for analyzing the clustering results stored in the `results/` directory. Here’s what it provides:

- **Result Aggregation** of `.txt` files by method and metric
- **Descriptive Statistics** (mean, standard deviation)
- **Wilcoxon Signed-Rank Tests** for pairwise comparisons
- **Metric Sensitivity Plots** for ARI, NMI, FR over fuzzifier \( m \)
- **Visualization of Objective Function \( J(m) \)** and its derivatives
- **Nemenyi Tests and CD Plots** via `autorank`
- **LaTeX Table Generator** for publication-ready statistical reporting

---

## 📚 Citing

Pimentel, B. A. (2025). *Clustering-py: A Python toolkit for clustering* [Computer software]. GitHub. Available at: [https://github.com/bapimentel/Clustering-py](https://github.com/bapimentel/Clustering-py) (Accessed: September 13, 2025).

---

## 🤝 Contributing

Fork, branch, commit, pull request!

---

## 📄 License

This project is licensed under the MIT License.
