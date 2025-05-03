
# Clustering-py

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Clustering-py** is a modular Python framework for executing, evaluating, and analyzing clustering algorithms — with a focus on fuzzy clustering methods such as **IMFCM (Improved Fuzzy C-Means)**. This project supports parameter tuning, metric logging, and reproducible experimental design using synthetic and real datasets.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Experiments](#-experiments)
- [Evaluation](#-evaluation)
- [Results](#-results)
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

Clone the repository and install required Python packages:

```bash
git clone https://github.com/bapimentel/Clustering-py.git
cd Clustering-py
pip install -r requirements.txt
```

You may need to create `requirements.txt` manually with contents like:

```txt
numpy
scipy
matplotlib
seaborn
scikit-learn
pandas
```

---

## 🚀 Usage

You can run the experiment pipeline from `experiment.py`:

```bash
python experiment.py
```

Or create a custom experiment script like:

```python
if __name__ == "__main__":
    import time
    from experiment import experiment_parM

    mc = 100         # Monte Carlo simulations
    nRep = 100       # Repetitions per configuration
    indexData = 38   # Dataset ID
    methods = ['IMFCM']
    parM = [1.1, 1.3, 1.5, 1.7, 2.0, 2.2, 2.5, 2.7, 3.0, 3.2, 3.5, 3.7, 4.0, 4.3, 4.5, 4.7, 5.0]

    start = time.time()
    for m in methods:
        experiment_parM(indexData, mc, nRep, m, parM)
    end = time.time()
    print(f"Total execution time: {end - start:.2f} seconds")
```

---


## 🧪 Experiments


### 🧠 Implemented Clustering Methods

The following clustering methods are implemented in the `methods/` directory:

| Method Name      | Description                                                             |
|------------------|-------------------------------------------------------------------------|
| FCM            | Fuzzy C-Means algorithm.                                                |
| FCM_D          | FCM with weighted distance by cluster and variable.                     |
| FCM_S          | FCM with weighted distance by variable.                                 |
| FCM_MFCM       | Combination of FCM and MFCM.                                            |
| FCM_WD         | FCM using Weighted Distance and Membership degree.                      |
| GK             | Gustafson and Kessel algorithm.                                         |
| IMFCM          | Improved FCM – main method proposed in the project.                     |
| KMeans         | Standard K-Means algorithm (hard clustering baseline).                  |
| MFCM           | Multivariate Fuzzy C-Means algorithm.                                   |

The reference of each clustering method is given as follows:

| Method       | Reference                                                                                                              |
|------------------|--------------------------------------------------------------------------------------------------------------------------|
| `KMeans`         | MacQueen, J. (1967, January). Some methods for classification and analysis of multivariate observations. In Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, Volume 1: Statistics (Vol. 5, pp. 281-298). University of California press.                                                                |
| `GK`             | Gustafson, D. E., & Kessel, W. C. (1979). Fuzzy clustering with a fuzzy covariance matrix. *IEEE Conference on Decision and Control*. [[Link]](https://ieeexplore.ieee.org/abstract/document/4046215) |
| `FCM`            | Bezdek, J. C., Ehrlich, R., & Full, W. (1984). FCM: The fuzzy c-means clustering algorithm. *Computers & Geosciences, 10*(2–3), 191–203. [[Link]](https://www.sciencedirect.com/science/article/abs/pii/0098300484900207) |
| `FCM_D`          |  de Carvalho, F. D. A., Tenório, C. P., & Junior, N. L. C. (2006). Partitional fuzzy clustering methods based on adaptive quadratic distances. Fuzzy Sets and Systems, 157(21), 2833-2857. [[Link]](https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557) |
| `FCM_S`          |  de Carvalho, F. D. A., Tenório, C. P., & Junior, N. L. C. (2006). Partitional fuzzy clustering methods based on adaptive quadratic distances. Fuzzy Sets and Systems, 157(21), 2833-2857. [[Link]](https://www.sciencedirect.com/science/article/abs/pii/S0165011406002557) |
| `MFCM`           |  Pimentel, B. A., & De Souza, R. M. (2013). A multivariate fuzzy c-means method. Applied Soft Computing, 13(4), 1592-1607. [[Link]](https://www.sciencedirect.com/science/article/abs/pii/S1568494612005686) |
| `FCM_MFCM`       | Pimentel, B. A., & Costa, J. C. S. (2022, July). A hybrid algorithm for fuzzy clustering based on global and local membership degree. In 2022 International Joint Conference on Neural Networks (IJCNN) (pp. 1-8). IEEE. [[Link]](https://ieeexplore.ieee.org/abstract/document/9892394) |
| `FCM_WD`         |  Pimentel, B. A., de Amorim Silva, R., & Costa, J. C. S. (2022). Fuzzy C-means clustering algorithms with weighted membership and distance. International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems, 30(04), 567-594. [[Link]](https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143) |
| `IMFCM`          | Improved FCM – main method proposed in this project. (2025). In preparation.                                                                 |



Experiments are designed to:

- Test different values of the fuzzifier parameter \( m \)
- Evaluate clustering performance across multiple random initializations
- Save detailed logs and metric values for reproducibility
- Compare algorithms consistently over multiple datasets

---

## 📊 Evaluation

The following clustering evaluation metrics are supported:

- **Adjusted Rand Index (ARI)**
- **Normalized Mutual Information (NMI)**
- **Silhouette Score**
- **Execution Time**

All metrics are computed via `metrics.py`, and summarized using helper functions in `stistics.py`.

---


## 📈 Results

The `results/` directory contains the outputs generated from each experiment. It is organized by dataset ID and experiment type:

### 📂 Folder Structure

Each folder corresponds to a specific dataset or experiment type:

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

### 🗂️ Folder Types

- **`XX/`**: Regular experiments using dataset `XX` with default or fixed fuzzifier values.
- **`XX_m/`**: Experiments that explore different values of the fuzzifier parameter \( m \), using the same dataset `XX`.
- **`.png` files**: Plots of synthetic datasets (2D or 3D scatter plots) to visualize the data distribution and cluster formation.

### 📝 Contents of Each Folder

Each dataset folder typically contains:

- `IMFCM.txt`, `FCM.txt`, etc.: Metric results (e.g., ARI, NMI, Silhouette) for each method tested.
- `summary.txt` or similar: Aggregated metrics (mean, std) across multiple runs.
- For `_m/` folders: Results of parameter variation experiments, analyzing the impact of different \( m \) values.

These results allow comparative evaluation of clustering performance across algorithms and fuzzifier configurations. They also support sensitivity analysis for parameter tuning in fuzzy clustering.

For visual inspection, the generated `.png` files help to illustrate the complexity or separability of synthetic datasets used in the experiments.


Results are saved as `.csv` or `.txt` files inside the `results/` directory. You can analyze and visualize them using the provided `report.ipynb` notebook.

Typical post-analysis includes:

- Ranking algorithms by mean ARI or NMI
- Plotting performance over fuzzifier values
- Computing standard deviations across runs

---

## 📚 Citing

If you use this project in your research, please cite the corresponding work:

> Pimentel, B.A., et al. *Meta-Learning for Parameter Recommendation in Fuzzy Clustering*. (Under Review / Published Paper)

You may include the following BibTeX entry (adjust as needed):

```bibtex
@article{pimentel2025fuzzy,
  title={Meta-Learning for Parameter Recommendation in Fuzzy Clustering},
  author={Pimentel, Bruno A. and Others},
  journal={Journal of Intelligent Systems},
  year={2025}
}
```

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a new feature branch (`git checkout -b feature-name`)
3. Commit your changes (`git commit -am 'Add feature'`)
4. Push to the branch (`git push origin feature-name`)
5. Create a Pull Request

Please follow PEP8, write clean modular code, and include tests if possible.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

> Developed and maintained by [Bruno Pimentel](https://github.com/bapimentel) • Clustering and Meta-Learning Researcher • Recife, Brazil 🇧🇷
