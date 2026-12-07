# Clustering-py

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Guide](https://img.shields.io/badge/guide-clustering%20step%20by%20step-2a78d6.svg)](#guide-clustering-step-by-step)
[![Interactive tools](https://img.shields.io/badge/tools-interactive-1baf7a.svg)](https://bapimentel.github.io/Clustering-py/)

<table>
<tr>
<td width="42%" align="center">
<a href="https://bapimentel.github.io/Clustering-py/#fcm"><img src="guide/figures/anim_fcm_toy.gif" alt="FCM iteration by iteration" width="100%"></a>
</td>
<td>
<h3>📘 Want to learn clustering from scratch?</h3>
<p>This repository includes a <b>step-by-step guide</b> that starts with the question "why group data?" and goes all the way to K-means, Fuzzy C-Means (FCM), Gustafson-Kessel (GK) and Multivariate Fuzzy C-Means (MFCM). Every formula comes with an example you can work out with pencil and paper, and <b>nine interactive tools</b> let you drag points, change the fuzzifier and watch each iteration happen in the browser.</p>
<p><b><a href="#guide-clustering-step-by-step">▶ Start the guide</a></b> &nbsp;·&nbsp; <b><a href="https://bapimentel.github.io/Clustering-py/">Open the interactive tools</a></b></p>
<p><sub>The tools are served by GitHub Pages from <a href="docs/index.html">docs/index.html</a>. You can also download that file and open it in your browser: the same page works offline.</sub></p>
</td>
</tr>
</table>

**Clustering-py** is a modular Python framework to run, evaluate and analyze clustering algorithms, with a focus on fuzzy clustering methods. It lets you tune parameters, record metrics and build reproducible experiments with synthetic and real datasets.

---

## 📌 Contents

**Part I: the framework**

- [Overview](#-overview)
- [Project structure](#-project-structure)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Experiments](#-experiments)
- [Implemented methods](#-implemented-clustering-methods)
- [Datasets](#-datasets)
- [Results](#-results)
- [Statistical analysis and plots](#-statistical-analysis-and-plots)
- [How to cite](#-how-to-cite)
- [How to contribute](#-how-to-contribute)
- [License](#-license)

**Part II: [clustering guide, step by step](#guide-clustering-step-by-step)**

- [How to read this guide](#how-to-read-this-guide)
- [1. Why group data?](#1-why-group-data)
- [2. The clustering process in six steps](#2-the-clustering-process-in-six-steps)
- [3. Hard clustering: K-means](#3-hard-clustering-k-means)
- [4. The bridge from hard to fuzzy](#4-the-bridge-from-hard-to-fuzzy)
- [5. Fuzzy C-Means (FCM)](#5-fuzzy-c-means-fcm)
- [6. Gustafson-Kessel (GK)](#6-gustafson-kessel-gk)
- [7. Multivariate Fuzzy C-Means (MFCM)](#7-multivariate-fuzzy-c-means-mfcm)
- [8. Scoring a clustering: ARI, NMI and the fuzzy Rand index](#8-scoring-a-clustering-ari-nmi-and-the-fuzzy-rand-index)
- [9. Testing a method: repetitions and Monte Carlo](#9-testing-a-method-repetitions-and-monte-carlo)
- [10. Comparing the memberships of FCM, GK and MFCM](#10-comparing-the-memberships-of-fcm-gk-and-mfcm)
- [11. Real data](#11-real-data)
- [12. From formulas to code](#12-from-formulas-to-code)
- [Summary table](#summary-table)
- [Guide references](#guide-references)

---

# Part I: the framework

## 🧠 Overview

`Clustering-py` provides a flexible experimental environment for clustering tasks. With it you can:

- apply different fuzzy clustering methods (for example, IMFCM and variants of FCM);
- tune the parameters of the algorithms, such as the fuzzifier $`m`$;
- run Monte Carlo simulations to obtain robust statistical results;
- record and analyze clustering quality metrics;
- compare methods on several datasets.

---

## 📁 Project structure

```
├── applications/     # Applications to real data (breast cancer, ECG, thyroid)
├── datasets/         # Files of the real and synthetic datasets
├── docs/             # Interactive tools of the guide (a single web page, docs/index.html)
├── guide/            # Figures, animations, code and numbers of the guide
├── IMFCM/            # Subproject of the IMFCM method (has its own README)
├── methods/          # Implementations of the clustering algorithms
├── results/          # Results of the experiments with synthetic data
├── results_real/     # Results of the experiments with real data
├── datasets_synthetic.py   # Synthetic datasets (and a few older real ones) by id: selectDataset
├── datasets_real.py        # 49 real UCI datasets and their preprocessing
├── experiment_synthetic.py # Experiments with synthetic data (Monte Carlo)
├── experiment_synthetic_parallel.py, experiment_synthetic_parM_parallel.py   # Parallel versions
├── experiment_real.py      # Experiments with real data
├── experiment_real_parallel.py, experiment_real_datasets_parallel.py         # Parallel versions
├── analysis_synthetic.py   # Statistical analysis, hypothesis tests and plots (results/)
├── analysis_real.py        # Consolidates results_real/ into a spreadsheet
├── methods/registry.py     # Single list of methods, used by every script
├── metrics.py        # Fuzzy Rand index (FR_Index); ARI, NMI and Silhouette come from scikit-learn
└── requirements.txt  # Dependencies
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

There are two ways to run the experiments.

### 1. With the fuzzifier fixed at the default value (m = 2.0)

Use the `experiment()` function for standard comparisons:

```python
from experiment_synthetic import experiment

mc = 100         # Monte Carlo simulations
nRep = 100       # repetitions per configuration
indexData = 38   # dataset identifier
methods = ['IMFCM']

for m in methods:
    experiment(indexData, mc, nRep, m, save_results=True)
```

### 2. Varying the fuzzifier

Use `experiment_parM()` to test several values of m:

```python
from experiment_synthetic import experiment_parM

mc = 100
nRep = 100
indexData = 38
methods = ['IMFCM']
m_values = [1.1, 1.3, 1.5, 1.7, 2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5]

for m in methods:
    experiment_parM(indexData, mc, nRep, m, m_values)
```

Both ways save the results in the `results/` folder, where they can be analyzed with `analysis_synthetic.py`.

```python
from experiment_synthetic import experiment_parM
experiment_parM(indexData=32, mc=100, nRep=100, method='IMFCM', list_m=[1.1, 1.3, 1.5, 2, 3, 5])
```

Figures are always saved to files under `results/` and never opened in a window, so a run never stops waiting for you to close a plot.

---

## 🧪 Experiments

The `experiment()` and `execute()` functions define how the clustering methods are tested in a reproducible way, with Monte Carlo simulations and random initializations of the cluster centers.

### 🧬 How the experiments work

Each experiment runs several independent clusterings and records evaluation metrics to measure the performance of the algorithm.

### 🔁 Function `experiment(indexData, mc, nRep, method)`

- **`indexData`**: dataset identifier.
- **`mc`**: number of Monte Carlo simulations (outer loop).
- **`nRep`**: number of repetitions per simulation (inner loop).
- **`method`**: clustering method evaluated (for example, `IMFCM`, `FCM_D`).

In each Monte Carlo repetition:

1. a **synthetic dataset** is selected;
2. **`nRep` random initializations** of the cluster centers are created;
3. the algorithm is called several times with these centers, through the `execute()` function;
4. the best result (the one with the lowest value of the objective function $`J`$) is chosen;
5. the evaluation metrics are computed:
    - ARI (Adjusted Rand Index);
    - NMI (Normalized Mutual Information);
    - Silhouette;
    - Davies-Bouldin index;
    - FR index (fuzzy Rand index);
6. the process is repeated `mc` times, and the script computes the **mean and standard deviation** over all rounds.

> [!TIP]
> The guide explains this design step by step, with its equations, a diagram of the complete flow and an example, in [part 9, Testing a method: repetitions and Monte Carlo](#9-testing-a-method-repetitions-and-monte-carlo). The scores ARI, NMI and FR are explained, with an example by hand, in [part 8](#8-scoring-a-clustering-ari-nmi-and-the-fuzzy-rand-index).

### ⚙️ Function `execute(nRep, dataset, centersAll, exec_time, method, parM=2)`

This function handles the **repetitions inside one Monte Carlo round** (it lives in `methods/registry.py`):

- runs the chosen method `nRep` times, each with a different random initialization;
- among all repetitions, keeps the configuration with the **lowest value of the objective function $`J`$**;
- returns the best labels, the membership matrix, the execution time and other metadata.

### 🎯 Metrics recorded in each round

- `ARI`, `NMI`, `FR`;
- Silhouette and Davies-Bouldin index;
- value of the objective function $`J`$;
- value of the fuzzifier $`m`$ used (important mainly in `experiment_parM()`).

### 📝 Output

At the end of each experiment:

- the metrics of all Monte Carlo simulations are **aggregated**;
- the script prints the **mean and standard deviation** of each metric;
- optionally, the metrics can be saved or analyzed with `analysis_synthetic.py`.

💡 You can run the experiment with the default value `m=2.0` or test several values of `m` with `experiment_parM()`. See examples in [Usage](#-usage).

---

## 🧠 Implemented clustering methods

| Method | Description |
|------------------|--------------------------------------------------------------------------------------------------------------------------|
| `KMeans` | Standard K-means algorithm (hard clustering reference). MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1, 281–297. [[Link]](https://projecteuclid.org/euclid.bsmsp/1200512992) |
| `GK` | Gustafson and Kessel algorithm. Gustafson, D. E., & Kessel, W. C. (1979). *Fuzzy clustering with a fuzzy covariance matrix*. IEEE Conference on Decision and Control. [[Link]](https://ieeexplore.ieee.org/abstract/document/4046215) |
| `FCM` | Fuzzy C-Means algorithm. Bezdek, J. C., Ehrlich, R., & Full, W. (1984). *FCM: The fuzzy c-means clustering algorithm*. Computers & Geosciences, 10(2–3), 191–203. [[Link]](https://doi.org/10.1016/0098-3004(84)90020-7) |
| `FCM_D` | FCM with a distance weighted per cluster and per variable. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004) |
| `FCM_S` | FCM with a distance weighted per variable. de Carvalho, F. A. T., Tenório, C. P., & Cavalcanti Júnior, N. L. (2006). *Partitional fuzzy clustering methods based on adaptive quadratic distances*. *Fuzzy Sets and Systems*, 157(21), 2833–2857. [[Link]](https://doi.org/10.1016/j.fss.2006.06.004) |
| `MFCM` | Multivariate Fuzzy C-Means. Pimentel, B. A., & de Souza, R. M. C. R. (2013). *A multivariate fuzzy c-means method*. *Applied Soft Computing*, 13(4), 1592–1607. [[Link]](https://doi.org/10.1016/j.asoc.2012.12.024) |
| `FCM_WD` | FCM with weighted membership and distance. Pimentel, B. A., de Amorim Silva, R., & Costa, J. C. S. (2022). *Fuzzy C-means clustering algorithms with weighted membership and distance*. *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*, 30(4), 567–594. [[Link]](https://www.worldscientific.com/doi/abs/10.1142/S0218488522500143) |
| `FCM_MFCM` | Hybrid algorithm with FCM and MFCM. Pimentel, B. A., & Costa, J. C. S. (2022). *A hybrid algorithm for fuzzy clustering based on global and local membership degree*. In *2022 International Joint Conference on Neural Networks (IJCNN)* (pp. 1–8). IEEE. [[Link]](https://ieeexplore.ieee.org/document/9892394) |
| `IMFCM` | Integrated MFCM. In preparation. |

The complete list of the methods accepted by the scripts is in `methods/registry.py`.

---

## 📂 Datasets

The `datasets_synthetic.py` module selects and loads the real and synthetic datasets used in the synthetic experiments. The experiments with real data use `datasets_real.py`.

### 🔍 Function `selectDataset(id)`

Loads a dataset from a numeric identifier and returns a list with:

- `X`: the data without labels, as a NumPy array;
- `y`: the reference labels (true classes);
- `nClusters`: the expected number of clusters;
- `name`: the name or description of the dataset;
- *(optional)* `params`: for synthetic datasets, the parameters used to generate the data.

### 📚 Data categories

- **Real data** (IDs 4 to 22; not every number is in use): obtained from UCI, OpenML or specific repositories. Examples: Iris (16), Wine (14), Sonar (11), Heart (4) and others.
- **Synthetic data** (IDs 23 to 46): generated by a program, with a known structure, such as:
    - Gaussian mixtures (2D and 3D);
    - Beta, arcsine and Gumbel distributions;
    - exponential, spherical and elliptical arrangements;
    - controlled overlap between classes and controlled variance.

### 🛠️ Normalization

- `normalize()`: applies z-score normalization to each column;
- `normalize2()`: applies min-max normalization to each column.

> These functions are not applied by default, but they can be enabled by uncommenting the corresponding lines inside `selectDataset()`.

### 🧪 Example

```python
from datasets_synthetic import selectDataset

X, y, n_clusters, name = selectDataset(14)[:4]
print(f"Loaded {name} with {n_clusters} clusters and shape {X.shape}")
```

With this organization it is easy to add new datasets or to simulate distributions to test the algorithms in a controlled way.

---

## 📈 Results

The `results/` folder keeps the outputs of each experiment, organized by dataset identifier and by type of experiment.

### 📂 Folder structure

```
results/
├── 31/              # Standard experiment on dataset 31
├── 31_m/            # Experiment varying m on dataset 31
├── 32/
├── 32_m/
├── ...
├── PSO2/            # Results of the IMFCM_PSO2 method
├── Normalizado/     # Normalized data or preprocessed results
├── 27.png           # Plot of a synthetic dataset
├── 28.png
...
```

---

## 📊 Statistical analysis and plots

### 📊 How to use `analysis_synthetic.py`

The `analysis_synthetic.py` script analyzes and plots the results produced by the experiments. With it you compute statistics, run hypothesis tests, draw plots and print LaTeX tables ready for publication.

#### Example

```python
from analysis_synthetic import *

# Dataset and algorithms
dataset = '32'
methods = ['GK', 'FCM', 'FCM_D', 'FCM_S', 'MFCM', 'FCM_MFCM', 'FCM_WD', 'IMFCM']
desired_metrics = {"ARI", "NMI", "FR"}

# Collect the metrics from the result files
results = collect_txt(dataset, methods, desired_metrics)

# Mean and standard deviation
statistics = collect_statistics(results)

# Wilcoxon test comparing IMFCM with the other methods
p_values_imfcm = wilcoxon_test(results, method='IMFCM')

# (Optional) Also compare IMFCM_PSO2: add it to `methods` once results/<dataset>/IMFCM_PSO2.txt exists
# p_values_imfcm_pso = wilcoxon_test(results, method='IMFCM_PSO2')

# Plot of the objective function J and its derivatives
plot_analysis_J_all(dataset)

# ARI, NMI and FR for different values of m
plot_metrics(dataset)

# Nemenyi test (critical difference)
plot_nemenyi_test(results, dataset)

# LaTeX tables with mean and standard deviation
print_latex_tables_statistics(statistics, methods, dataset, results)
```

The plots are saved in the `results/` folder, without opening windows, and the summaries are printed in the terminal. You can change the dataset and the metrics as needed.

`analysis_synthetic.py` offers a complete statistical evaluation of the results stored in `results/`:

- **aggregation** of the `.txt` files by method and metric;
- **descriptive statistics** (mean and standard deviation);
- **Wilcoxon signed-rank test** for pairwise comparisons;
- **sensitivity plots** of ARI, NMI and FR to the fuzzifier $`m`$;
- **plots of the objective function $`J(m)`$** and its derivatives;
- **Nemenyi tests and critical difference plots** with `autorank`;
- **LaTeX table generator** for statistical reports ready for publication.

---

## 📚 How to cite

Pimentel, B. A. (2025). *Clustering-py: A Python toolkit for clustering* [Computer software]. GitHub. Available at: [https://github.com/bapimentel/Clustering-py](https://github.com/bapimentel/Clustering-py) (accessed September 13, 2025).

---

## 🤝 How to contribute

Fork the repository, create a branch, commit and open a pull request!

---

## 📄 License

This project is distributed under the MIT license.

---

# Guide: clustering step by step

This guide explains clustering from the beginning, for readers of any background. It starts from the question "why group data?", works through K-means by hand and then turns K-means, one small change at a time, into three fuzzy methods: Fuzzy C-Means (FCM), Gustafson-Kessel (GK) and Multivariate Fuzzy C-Means (MFCM). Every formula comes with a small example you can check with pencil and paper.

School arithmetic is enough: adding, multiplying, dividing and squaring. The structure follows the lecture *Data Science: Unsupervised Learning* (B. Pimentel).

> [!TIP]
> **Learn by playing.** The guide has [nine interactive tools](https://bapimentel.github.io/Clustering-py/) that run in the browser, with nothing to install. In them you drag customers, change the fuzzifier, step through the iterations and watch the memberships change right away. Each part of the text points to the matching tool in a box like this one. The page is served by GitHub Pages from the [`docs/`](docs/index.html) folder of this repository. You can also download [`docs/index.html`](docs/index.html) and open it in your browser: it is the same page and it works offline.

| | Tool | What you do | Part |
| --- | --- | --- | --- |
| 1 | [Distance and normalization](https://bapimentel.github.io/Clustering-py/#distancia) | change the scale of the variables and see who ends up closer to whom | 2 |
| 2 | [K-means step by step](https://bapimentel.github.io/Clustering-py/#kmeans) | choose the start, step through assignment and update, drag customers | 3 |
| 3 | [From hard to fuzzy](https://bapimentel.github.io/Clustering-py/#fuzzy) | drag a new customer and change the fuzzifier $`m`$ | 4 |
| 4 | [FCM iteration by iteration](https://bapimentel.github.io/Clustering-py/#fcm) | follow the membership pies and the criterion $`J`$ until it stops | 5 |
| 5 | [GK: the distance that adapts](https://bapimentel.github.io/Clustering-py/#gk) | stretch and rotate a group and compare the GK distance with the Euclidean one | 6 |
| 6 | [MFCM: weight and vote](https://bapimentel.github.io/Clustering-py/#mfcm) | move a customer and see through which variable the membership flows | 7 |
| 7 | [Fuzzy Rand index](https://bapimentel.github.io/Clustering-py/#fr) | adjust memberships and follow FR pair by pair | 8 |
| 8 | [Where MFCM wins](https://bapimentel.github.io/Clustering-py/#mfcm-vence) | change the data strips and run FCM, GK and MFCM live | 10 |
| 9 | [MFCM on the Iris flowers](https://bapimentel.github.io/Clustering-py/#iris) | click a flower or a cell of the matrix A | 11 |

---

## How to read this guide

Parts 1 and 2 explain why we group data and what a clustering project looks like. Part 3 teaches K-means, in which each object belongs to exactly one group. Part 4 is the bridge: it changes K-means little by little until each object can belong to several groups with a degree. Parts 5, 6 and 7 present the three fuzzy methods. Part 8 shows how to score a clustering when the true classes are known, with ARI, NMI and the fuzzy Rand index, and part 9 shows how to test a method fairly, with repeated random starts and Monte Carlo replications. Part 10 compares the memberships of the methods on the same data, including the cases in which each method is the best choice, and part 11 applies them to real data. Part 12 links each symbol of the text to the variables of the code in `methods/`.

In parts 3 to 7, and again in part 10, we use the same seven customers, called A to G, to compare the methods with identical numbers.

The symbols follow the lecture. The last column shows each one in the customer example. Numbers use a decimal point, as in Python.

| Symbol | Meaning | In the example |
| --- | --- | --- |
| $`n`$ | number of objects | 7 customers |
| $`p`$ | number of variables, indexed by $`v`$ | 2: visits ($`v=1`$`) and spending (`$`v=2`$) |
| $`k`$ | number of groups, indexed by $`i`$ (FCM papers write $`c`$) | 2 |
| $`\mathbf{x}_j=(x_{j1},\dots,x_{jp})`$ | object $`j`$ | $`\mathbf{x}_A=(1,2)`$ |
| $`\mathbf{y}_i=(y_{i1},\dots,y_{ip})`$ | prototype, or centroid, of group $`i`$ | $`\mathbf{y}_1=(2,2)`$ |
| $`d_{ij}=d(\mathbf{x}_j,\mathbf{y}_i)`$ | squared distance between object $`j`$ and prototype $`i`$ | $`d(\mathbf{x}_C,\mathbf{y}_1)=2`$ |
| $`u_{ij}`$ | membership degree of object $`j`$ in group $`i`$ | $`u_{1C}=0.923`$ (FCM) |
| $`u_{ijv}`$ | membership of object $`j`$ in group $`i`$ through variable $`v`$ (MFCM) | $`u_{2D1}=1.000`$ |
| $`m`$ | fuzzifier, a number greater than 1 | 2 |
| $`J`$ | objective function (the criterion) | |
| $`t`$, $`\varepsilon`$, $`T`$ | iteration counter, stopping tolerance, maximum number of iterations | $`\varepsilon=0.0001`$, $`T=100`$ |

All numbers and figures of the guide are produced by `guide/code/make_figures.py` and `guide/code/make_animations.py`. The first script also writes every intermediate table to `guide/numbers.md`, so you can check any value.

---

## 1. Why group data?

### 1.1 Data hide patterns

Stores record purchases, hospitals record tests, sensors record readings every second. A table with thousands of rows is hard to read, and what makes it useful are the patterns inside it: customers who buy in similar ways, patients with similar profiles, flowers that seem to belong to the same species. Once we see a pattern, we can act on it. A store can create an offer for each type of customer, and a doctor can compare a new patient with similar past cases.

### 1.2 When the answers come with the data

Machine learning has two large families (Figure 1). In **supervised learning**, each example comes with the answer we want to predict, called a label or class. The lecture uses a bank that knows the income and the spending of past customers and knows whether each one repaid the loan:

| Income | Spending | Class |
| --- | --- | --- |
| 2000 | 1500 | good payer |
| 3000 | 3200 | defaulter |
| 8000 | 6000 | good payer |

Income and spending are the descriptive variables, and the class is the target. From many rows like these, an algorithm learns a rule, for example "customers who spend almost everything they earn tend not to pay", and applies it to new customers.

![Families of machine learning](guide/figures/fig01_learning_types.png)

*Figure 1. Supervised learning predicts a label it saw in the examples. Unsupervised learning works without labels, and clustering is its main task.*

### 1.3 Labels often do not exist

In many real problems nobody annotated the labels. The lecture lists the most common reasons. Sometimes the label simply does not exist in any record: no database has a column called "type of customer". Sometimes it is expensive to compute, because each label requires a long simulation or a laboratory test. Sometimes it costs money, because an expert has to look at each case, and sometimes it would take too long, as with millions of images. And often we do not know in advance which groups exist. Finding them is the goal.

### 1.4 Unsupervised learning

Unsupervised learning extracts information from data without labels. It looks for similarities and differences between the objects and forms groups that describe the data. Figure 2 shows the same customers twice. On the left the labels are known and a straight line separates them. On the right the labels are gone, and we look for customers who are alike.

![Supervised and unsupervised](guide/figures/fig02_supervised_vs_unsupervised.png)

*Figure 2. Left: with labels, we learn a rule that predicts them. Right: without labels, we group nearby customers. Both axes use the same scale.*

The lecture defines clustering as the process of forming groups (clusters) from a set of objects, so that objects in the same group are similar and objects in different groups are different.

### 1.5 There is more than one right answer

Look at the eight shapes of Figure 3. You can group them by color, by shape or by size, and each grouping is right. The lecture makes the same point with a group of people, who can be divided by gender, by "school or family" or by age. The grouping we want depends on our goal, and we express the goal through the variables we choose and the criterion we optimize.

![The same objects, three groupings](guide/figures/fig03_many_groupings.png)

*Figure 3. One set of objects, three valid groupings.*

### 1.6 Who belongs to which group?

Once the groups exist, each object has to be related to them, and there are two ways to answer. In **hard** clustering, each object belongs to exactly one group: the answer is yes or no. In **fuzzy** clustering, each object belongs to every group with a degree between 0 and 1, and its degrees add up to 1. A fuzzy answer sounds like "customer D is 53% in group 1 and 47% in group 2". MFCM adds one more piece of information: through which variable the object belongs.

We start with hard clustering, which is simpler, and build the fuzzy methods on top of it.

---

## 2. The clustering process in six steps

The lecture organizes a clustering project in six steps (Figure 4). This guide spends most of its time on steps 2, 3 and 4. Steps 5 and 6 come back in parts 8 to 11.

![Six steps](guide/figures/fig04_clustering_process.png)

*Figure 4. The six steps. When the result looks wrong, we go back to an earlier step.*

### 2.1 Step 1: choose the variables

The variables should carry as much information about the objects as possible, they should match the goal of the analysis, and irrelevant ones should be left out. Figure 5 uses the Iris data, 150 flowers of three species measured in centimeters. With the sepal measurements, the species overlap. With the petal measurements, they separate, and a clustering of the petals has a much easier job.

![Variable selection on Iris](guide/figures/fig05_feature_selection_iris.png)

*Figure 5. Both panels are to scale (one centimeter has the same length on both axes). The species are shown only for illustration; the clustering does not use them.*

### 2.2 Step 2: measure the distance between two objects

A proximity measure says how similar two objects are. The most common one is the Euclidean distance, the length of the straight segment between two points:

```math
d_E(\mathbf{x}_a,\mathbf{x}_b)=\sqrt{\sum_{v=1}^{p}\left(x_{av}-x_{bv}\right)^2}
```

K-means and the fuzzy methods skip the square root. The squared distance keeps the same order (whatever is closer stays closer) and simplifies the algebra:

```math
d(\mathbf{x}_j,\mathbf{y}_i)=\sum_{v=1}^{p}\left(x_{jv}-y_{iv}\right)^2 \qquad \text{(K1)}
```

For $`\mathbf{x}_A=(1,2)`$ and $`\mathbf{x}_D=(4,4)`$, the squared distance is $`(1-4)^2+(2-4)^2=9+4=13`$, and the Euclidean distance is $`\sqrt{13}=3.61`$.

**Why normalize.** A distance adds the differences of all variables, so a variable measured with large numbers can drown out the others. The lecture example has four people described by number of children and income:

| Person | Children | Income |
| --- | --- | --- |
| A | 2 | 1500 |
| B | 3 | 2200 |
| C | 8 | 2000 |
| D | 7 | 3000 |

With the raw values,

```math
d_E(A,B)=\sqrt{(3-2)^2+(2200-1500)^2}=\sqrt{1+490000}=700.00
```

```math
d_E(A,C)=\sqrt{(8-2)^2+(2000-1500)^2}=\sqrt{36+250000}=500.04
```

and A looks closer to C, even though C has six more children than A. The left panel of Figure 6 shows why: to scale, one child is worth the same as one unit of income, and the axis of children almost disappears.

Min-max normalization brings each variable into the interval from 0 to 1:

```math
x'_{jv}=\frac{x_{jv}-\min_v}{\max_v-\min_v}
```

Children go from 2 to 8, so A becomes 0, B becomes $`1/6=0.1667`$, C becomes 1 and D becomes $`5/6=0.8333`$. Income goes from 1500 to 3000, so A becomes 0, B 0.4667, C 0.3333 and D 1. Now

```math
d_E(A,B)=\sqrt{0.1667^2+0.4667^2}=\sqrt{0.2456}=0.50,\qquad d_E(A,C)=\sqrt{1^2+0.3333^2}=\sqrt{1.1111}=1.05
```

and B is the closest to A, which agrees with common sense.

![Normalization](guide/figures/fig06_normalization.png)

*Figure 6. Both panels are to scale, which is how the distance sees the data. Left: raw values, in which income decides alone. Right: normalized values, in which both variables count.*

Another common choice is the z-score, $`x'_{jv}=(x_{jv}-\bar{x}_v)/s_v`$: subtract the mean of the variable and divide by its standard deviation. We use the z-score on the real data of part 11. The seven customers need neither, because their two variables already go from 1 to 7.

> [!TIP]
> **Try it** in [tool 1, distance and normalization](https://bapimentel.github.io/Clustering-py/#distancia). Switch between raw values, min-max and z-score, click a person to measure from them and edit the table. Try setting B's income to 1600 and watch the order change.

### 2.3 Step 3: decide what a good group is

The criterion is the expert's idea of a good group, written as a function $`J`$ called the criterion function or objective function. It also defines the prototype, the point that represents each group. "A good group is compact around its prototype" becomes "make the total distance between the objects and the prototypes of their groups as small as possible", which is the criterion of K-means.

Different criteria give different groups on the same data. In Figure 7, a criterion that expects groups with the same variability, round and of similar size, cuts the data into left and right. A criterion that lets each group have its own variability finds the two rows. K-means and FCM behave like the first; GK, like the second.

![Criterion and variability](guide/figures/fig07_criterion_variability.png)

*Figure 7. The same twelve points under two criteria (adapted from the lecture).*

### 2.4 Step 4: choose the algorithm

The algorithm looks for the groups that optimize the criterion. Figure 8 shows the partitional family. Hard methods put each object in one group. Soft methods let an object be split among groups, as probabilities (EM and Gaussian mixtures), as typicalities (possibilistic C-means) or as membership degrees (the fuzzy methods).

![Families of algorithms](guide/figures/fig08_algorithm_families.png)

*Figure 8. This guide covers K-means and three fuzzy methods.*

### 2.5 Step 5: validate the result

The lecture asks for non-empty groups, prototypes that represent their groups, a sensible number of groups and internal quality measures, computed only from the data (the silhouette and the Davies-Bouldin index are two examples). When the true classes are known, as in benchmark data, the groups can also be compared with them. We use three of these measures, all computed by Clustering-py: the Adjusted Rand Index (ARI) and the normalized mutual information (NMI), which compare hard groups with the classes, and the fuzzy Rand index (FR), which compares membership degrees with the classes. Part 8 explains the three, with an example by hand, and part 9 explains how to repeat the test so that the result does not depend on luck.

### 2.6 Step 6: interpret

The analyst reads tables and plots, uses their experience and checks the conclusions against other evidence. Membership degrees help here because they show which objects are ambiguous, and the per-variable memberships of MFCM show which variables hold each group together (parts 7 and 11).

---

## 3. Hard clustering: K-means

K-means is the best-known hard method. It rests on a single idea: each object goes to the nearest prototype.

### 3.1 Notation

As in the lecture, $`\Omega=\lbrace 1,\dots,n\rbrace`$ is the set of objects, $`P=\lbrace C_1,\dots,C_k\rbrace`$ is a partition into $`k`$ groups, $`\mathbf{x}_j`$ is an object described by $`p`$ variables, $`\mathbf{y}_i`$ is the prototype of group $`C_i`$ and $`d(\mathbf{x}_j,\mathbf{y}_i)`$ is the squared distance (K1).

### 3.2 The criterion

K-means looks for the partition and the prototypes with the smallest sum of squared distances between each object and its prototype:

```math
J=\sum_{i=1}^{k}\sum_{j\in C_i} d(\mathbf{x}_j,\mathbf{y}_i) \qquad \text{(K4)}
```

A small $`J`$ means compact groups.

### 3.3 Two steps: assign, then update

First, each object joins the group of the nearest prototype:

```math
i^{\ast}=\underset{i=1,\dots,k}{\arg\min}\; d(\mathbf{x}_j,\mathbf{y}_i) \qquad \text{(K2)}
```

Then each prototype moves to the centroid, the mean, of its group:

```math
\mathbf{y}_i=\frac{1}{\lvert C_i\rvert}\sum_{j\in C_i}\mathbf{x}_j \qquad \text{(K3)}
```

To compute a centroid by hand, take the mean of each variable separately. For the group $`\lbrace A,B,C\rbrace`$ with $`A=(1,2)`$, $`B=(2,1)`$ and $`C=(3,3)`$:

```math
\mathbf{y}=\left(\frac{1+2+3}{3},\;\frac{2+1+3}{3}\right)=(2,\,2)
```

Why the mean? Of all points, the mean is the one with the smallest sum of squared distances to the members of the group. You can check it with the numbers 1, 2 and 6, whose mean is 3. The sum of squared distances to 3 is $`4+1+9=14`$; to 2 it is $`1+0+16=17`$, and to 4 it is $`9+4+4=17`$.

<details>
<summary>The proof in one line</summary>

The sum $`S(y)=\sum_{j}(x_j-y)^2`$ is a parabola in $`y`$. Its derivative, $`S'(y)=-2\sum_j(x_j-y)`$, is zero when $`\sum_j x_j = n\,y`$, that is, when $`y`$ is the mean. With several variables, the same argument holds for each variable separately.

</details>

### 3.4 The algorithm and when it stops

The lecture writes the algorithm like this:

1. Choose $`k`$ and the maximum number of iterations $`T`$. Draw $`k`$ objects at random as the first prototypes. Set $`t\leftarrow 0`$.
2. While the stopping criterion is not met:
    1. put each object in the group of the nearest prototype (K2);
    2. recompute the prototypes (K3);
    3. compute $`J(t+1)`$ (K4) and set $`t\leftarrow t+1`$.

The usual stopping rule is "no object changed group", because then the prototypes and $`J`$ also stop changing. Two other rules are common: stop when $`J`$ decreases by less than a small tolerance $`\varepsilon`$, or stop after $`T`$ iterations, as a safety limit. `methods/KMeans.py` stops when the prototypes no longer move, which is equivalent to the first rule.

The loop always ends. The assignment step cannot increase $`J`$, since each object goes to a closer prototype or stays where it is. Neither can the update step, since the mean is the best possible prototype. $`J`$ never goes up, it cannot go below zero, and the number of possible partitions is finite.

### 3.5 A complete example by hand

Seven customers are described by visits per month and spending in hundreds. Both variables go from 1 to 7, so there is no need to normalize.

| Customer | Visits per month ($`x_{j1}`$) | Spending, hundreds ($`x_{j2}`$) |
| --- | --- | --- |
| A | 1 | 2 |
| B | 2 | 1 |
| C | 3 | 3 |
| D | 4 | 4 |
| E | 6 | 5 |
| F | 7 | 5 |
| G | 7 | 6 |

We look for $`k=2`$ groups and start, on purpose, with a bad choice: customers A and C, both in the lower corner, so $`\mathbf{y}_1=(1,2)`$ and $`\mathbf{y}_2=(3,3)`$. Before going on, try to guess where the two prototypes will end up.

**Iteration 1.** We compute the squared distances to $`(1,2)`$ and $`(3,3)`$. For D they are $`(4-1)^2+(4-2)^2=13`$ and $`(4-3)^2+(4-3)^2=2`$, so D goes to group 2.

| Customer | $`d(\mathbf{x}_j,\mathbf{y}_1)`$ | $`d(\mathbf{x}_j,\mathbf{y}_2)`$ | group |
| --- | --- | --- | --- |
| A | 0 | 5 | 1 |
| B | 2 | 5 | 1 |
| C | 5 | 0 | 2 |
| D | 13 | 2 | 2 |
| E | 34 | 13 | 2 |
| F | 45 | 20 | 2 |
| G | 52 | 25 | 2 |

The new prototypes are the means of the two groups:

```math
\mathbf{y}_1=\left(\tfrac{1+2}{2},\tfrac{2+1}{2}\right)=(1.5,\,1.5),\qquad
\mathbf{y}_2=\left(\tfrac{3+4+6+7+7}{5},\tfrac{3+4+5+5+6}{5}\right)=(5.4,\,4.6)
```

With these prototypes, A and B contribute $`0.5+0.5`$ to $`J`$, and C, D, E, F and G contribute $`8.32+2.32+0.52+2.72+4.52`$, so $`J(1)=19.40`$.

**Iteration 2.** Now C is closer to the first prototype ($`4.50`$ against $`8.32`$), so it changes group.

| Customer | $`d(\mathbf{x}_j,\mathbf{y}_1)`$ | $`d(\mathbf{x}_j,\mathbf{y}_2)`$ | group |
| --- | --- | --- | --- |
| A | 0.50 | 26.12 | 1 |
| B | 0.50 | 24.52 | 1 |
| C | 4.50 | 8.32 | 1 (changed) |
| D | 12.50 | 2.32 | 2 |
| E | 32.50 | 0.52 | 2 |
| F | 42.50 | 2.72 | 2 |
| G | 50.50 | 4.52 | 2 |

The prototypes become $`(2,2)`$, the mean of A, B and C, and $`(6,5)`$, the mean of D, E, F and G. So $`J(2)=(1+1+2)+(5+0+1+2)=12.00`$.

**Iteration 3.** The distances to $`(2,2)`$ and $`(6,5)`$ are 1 and 34 for A, 1 and 32 for B, 2 and 13 for C, 8 and 5 for D, 25 and 0 for E, 34 and 1 for F, 41 and 2 for G. Nobody changes group, so the prototypes and $`J=12.00`$ stay the same, and the algorithm stops.

![K-means by hand, animated](guide/figures/anim_kmeans_toy.gif)

*Figure 9. The same three iterations as an animation: assign, then move the prototypes to the means.*

![K-means by hand](guide/figures/fig09_kmeans_toy_iterations.png)

*Figure 10. The three iterations side by side. The hollow X marks are the prototypes used in the assignment, the filled X marks are the updated ones, and the gray line is the boundary between the two prototypes.*

> [!TIP]
> **Try it** in [tool 2, K-means step by step](https://bapimentel.github.io/Clustering-py/#kmeans). Choose the two starting customers, step through assignment and update with the button and follow the table of distances. Drag a customer and watch the whole partition rebuild itself.

### 3.6 A larger example and three practical precautions

Figure 11 repeats the procedure on 90 points, as in the lecture slides. The start is bad again, with two prototypes in the same cloud. After a few rounds, each prototype settles in its own cloud: $`J`$ goes through 471.1, 423.0, 416.6, 369.1, 120.6 and 109.3, and the seventh iteration changes nothing.

![K-means step by step](guide/figures/fig10_kmeans_blobs_steps.png)

*Figure 11. Assign, update, repeat. Each panel shows the assignment made with the hollow prototypes and the updated, filled prototypes.*

The starting point matters. K-means only goes downhill, so it can stop in a local minimum. In Figure 12, another start ends with $`J=420.4`$ instead of 109.3: one prototype covers two clouds while another one watches over a single distant point. The usual remedy is to run many random starts and keep the one with the lowest $`J`$, which is what the Clustering-py experiments do.

![Local minima](guide/figures/fig11_kmeans_local_minima.png)

*Figure 12. Same data, two starts, two different results.*

The number of groups has to be chosen. $`J`$ always decreases as $`k`$ grows (with one group per object it is zero), so the smallest $`J`$ does not indicate $`k`$. Instead, we look for the "elbow", where one more group stops paying off. In Figure 13 the best $`J`$ is 903.8, 429.4, 109.3, 92.8 and 79.5 for $`k`$ from 1 to 5, and the bend at $`k=3`$ matches the three clouds.

![Elbow](guide/figures/fig12_kmeans_elbow.png)

*Figure 13. The elbow at three groups.*

Finally, normalize the variables first, as section 2.2 showed.

### 3.7 Where hard clustering fails

Look again at the final groups of the seven customers (Figure 14). C and D are only $`\sqrt{2}=1.41`$ apart, but K-means puts C in group 1 and D in group 2, each with full certainty. The squared distances from D to the two prototypes are 8 and 5, not very different, yet K-means treats D exactly like E, a customer sitting on the prototype. The answer hides how typical a customer is and how close it is to the other group.

A small step of D across the boundary would switch its label from "group 2" to "group 1". Real data are full of these boundary cases: overlapping species, patients between two diagnoses, customers between two segments. We need a degree.

![The problem of the hard boundary](guide/figures/fig13_hard_boundary_problem.png)

*Figure 14. Left: the neighbors C and D end up in different groups. Right: when an object walks along the line between the prototypes, its hard membership jumps from 1 to 0, while a fuzzy membership (part 4) changes gradually.*

![A point walking between two groups](guide/figures/anim_moving_point.gif)

*Figure 15. A point travels from one prototype to the other. K-means switches group at the boundary; the fuzzy membership slides.*

---

## 4. The bridge from hard to fuzzy

We now turn K-means into fuzzy clustering in six small steps, one change at a time.

### 4.1 Writing K-means with a membership table

Record the final K-means groups of section 3.5 in a table: $`u_{ij}=1`$ if customer $`j`$ is in group $`i`$, and 0 otherwise.

| Customer | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $`u_{1j}`$ (group 1) | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| $`u_{2j}`$ (group 2) | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

Each entry is 0 or 1, and each column adds up to 1, since each customer is in exactly one group. With this table we write the criterion and the centroid of K-means without the sets $`C_i`$:

```math
J=\sum_{i=1}^{k}\sum_{j=1}^{n} u_{ij}\, d(\mathbf{x}_j,\mathbf{y}_i),\qquad
\mathbf{y}_i=\frac{\sum_{j=1}^{n} u_{ij}\,\mathbf{x}_j}{\sum_{j=1}^{n} u_{ij}}
```

The zeros switch off the customers of the other group. For group 1:

```math
\mathbf{y}_1=\frac{1\cdot\mathbf{x}_A+1\cdot\mathbf{x}_B+1\cdot\mathbf{x}_C+0\cdot\mathbf{x}_D+0\cdot\mathbf{x}_E+0\cdot\mathbf{x}_F+0\cdot\mathbf{x}_G}{1+1+1+0+0+0+0}=\frac{(1,2)+(2,1)+(3,3)}{3}=(2,\,2)
```

which is the centroid we already had.

### 4.2 Allowing degrees

Now let $`u_{ij}`$ take any value between 0 and 1, and keep the rule that the memberships of each customer add up to 1. The customer still has "100% membership", but it can split it, for example 0.4 in group 1 and 0.6 in group 2.

### 4.3 Why we need an exponent $`m`$

If we keep $`J`$ exactly as it is, the best memberships are still 0 or 1. Take one object and two prototypes, with squared distances $`d_1=1`$ and $`d_2=4`$, and call $`u_1`$ the membership in group 1, so that $`u_2=1-u_1`$.

| $`u_1`$ | 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| $`J=u_1\cdot 1+u_2\cdot 4`$ | 4.000 | 3.400 | 2.800 | 2.200 | 1.600 | 1.000 (smallest) |
| $`J=u_1^2\cdot 1+u_2^2\cdot 4`$ | 4.000 | 2.600 | 1.600 | 1.000 | 0.800 (smallest) | 1.000 |

In the first row, each piece of membership moved to the nearest prototype lowers $`J`$ by the same amount, so the cheapest option is to move all of it: $`u_1=1`$, a hard answer again. In the second row the memberships are squared. Large memberships become expensive and small ones become almost free (0.2 squared is only 0.04), so the cheapest option is to split: $`u_1=0.8`$ with $`J=0.8`$, which beats the 1.0 of the hard answer.

Fuzzy clustering therefore minimizes

```math
J_m=\sum_{i=1}^{k}\sum_{j=1}^{n} u_{ij}^{\,m}\, d(\mathbf{x}_j,\mathbf{y}_i)
\quad\text{with}\quad \sum_{i=1}^{k}u_{ij}=1,\;\; 0\le u_{ij}\le 1 \qquad \text{(F1)}
```

where $`m\gt 1`$ is called the fuzzifier.

![Why m](guide/figures/fig14_why_m.png)

*Figure 16. The cost of the object for each value of its membership in group 1. The dot on each curve marks the cheapest membership.*

### 4.4 The membership formula

Minimizing (F1) over the memberships, with the rule that they add up to 1, gives

```math
u_{ij}=\left[\sum_{l=1}^{k}\left(\frac{d(\mathbf{x}_j,\mathbf{y}_i)}{d(\mathbf{x}_j,\mathbf{y}_l)}\right)^{\frac{1}{m-1}}\right]^{-1} \qquad \text{(F2)}
```

In words: the closer object $`j`$ is to prototype $`i`$, compared with the other prototypes, the larger $`u_{ij}`$ is. Memberships are relative, because they compare distances with each other.

With $`m=2`$ the exponent is 1, and the formula becomes a split proportional to the inverse of the distances:

```math
u_{ij}=\frac{1/d(\mathbf{x}_j,\mathbf{y}_i)}{\sum_{l=1}^{k} 1/d(\mathbf{x}_j,\mathbf{y}_l)},
\qquad\text{and with two groups}\qquad
u_{1j}=\frac{d(\mathbf{x}_j,\mathbf{y}_2)}{d(\mathbf{x}_j,\mathbf{y}_1)+d(\mathbf{x}_j,\mathbf{y}_2)}
```

With two groups, the membership in group 1 is the distance to the other group divided by the sum of the two distances. Two checks: the object above gets $`u_1=4/(1+4)=0.8`$, the minimum of the table; customer D, with distances 8 and 5 to the final K-means prototypes, gets $`u_{1D}=5/13=0.385`$ and $`u_{2D}=8/13=0.615`$, that is, it is "about 60/40 in group 2" instead of "100% in group 2".

If an object sits exactly on a prototype ($`d=0`$), it belongs to that group with degree 1 and to the others with degree 0. The code avoids the division by zero by adding a tiny number to the distances (part 12).

<details>
<summary>Where (F2) and (F3) come from</summary>

For one object $`j`$, add the constraint with a Lagrange multiplier $`\lambda_j`$:

```math
L=\sum_{i} u_{ij}^{m} d_{ij}-\lambda_j\left(\sum_i u_{ij}-1\right),\qquad
\frac{\partial L}{\partial u_{ij}}=m\,u_{ij}^{m-1}d_{ij}-\lambda_j=0
\;\Rightarrow\; u_{ij}=\left(\frac{\lambda_j}{m\,d_{ij}}\right)^{\frac{1}{m-1}}
```

The rule $`\sum_l u_{lj}=1`$ gives $`(\lambda_j/m)^{1/(m-1)}=1/\sum_l d_{lj}^{-1/(m-1)}`$, and the division gives (F2). For the prototypes, setting $`\partial J_m/\partial \mathbf{y}_i=-2\sum_j u_{ij}^m(\mathbf{x}_j-\mathbf{y}_i)`$ to zero gives (F3).

</details>

### 4.5 The centroid becomes a weighted mean

Setting to zero the derivative of (F1) with respect to $`\mathbf{y}_i`$ gives

```math
\mathbf{y}_i=\frac{\sum_{j=1}^{n} u_{ij}^{\,m}\,\mathbf{x}_j}{\sum_{j=1}^{n} u_{ij}^{\,m}} \qquad \text{(F3)}
```

Every object pulls every prototype, with weight $`u_{ij}^m`$, and the K-means mean is the special case in which the weights are 0 or 1. With $`m=2`$, an object with membership 0.9 pulls with weight 0.81, while an ambiguous object with membership 0.5 pulls with weight 0.25. Ambiguous objects move the prototypes less.

### 4.6 What $`m`$ does

| $`m`$ | 1 | 1.5 | 2 | 3 | 5 | very large |
| --- | --- | --- | --- | --- | --- | --- |
| best $`u_1`$ of the object ($`d_1=1`$, $`d_2=4`$) | 1.00 | 0.94 | 0.80 | 0.67 | 0.59 | 0.50 |

When $`m`$ approaches 1, the memberships become 0 or 1, as in K-means. When $`m`$ grows, every object approaches $`1/k`$ in every group. $`m=2`$ is the usual default and the one used in this guide (`parM=2` in the code).

![Effect of m](guide/figures/fig15_m_effect.png)

*Figure 17. Membership in group 1 of an object that walks along a line through the two prototypes, for several values of $`m`$.*

![m changing](guide/figures/anim_m_effect.gif)

*Figure 18. The membership map of two groups while $`m`$ goes from 1.1 to 5 and back. Near $`m=1`$ the map has almost only two flat colors; with a large $`m`$ it fades to gray (0.5).*

> [!TIP]
> **Try it** in [tool 3, from hard to fuzzy](https://bapimentel.github.io/Clustering-py/#fuzzy). Drag the new customer (the diamond) and the prototypes, change $`m`$ and compare the K-means bar with the fuzzy one. The tool shows $`d_1`$, $`d_2`$ and the computation of $`u_1`$ with the current numbers.

### 4.7 K-means and FCM side by side

| | K-means | Fuzzy C-Means |
| --- | --- | --- |
| membership | 0 or 1 | between 0 and 1 |
| rule | one group per object | the memberships of each object add up to 1 |
| criterion | $`\sum_i\sum_j u_{ij}\,d_{ij}`$ (K4) | $`\sum_i\sum_j u_{ij}^m\,d_{ij}`$ (F1) |
| membership update | nearest prototype (K2) | relative distances (F2) |
| prototype update | mean of the members (K3) | weighted mean with weights $`u_{ij}^m`$ (F3) |
| stops when | no object changes group | $`\lvert J(t)-J(t-1)\rvert\lt \varepsilon`$ or $`t=T`$ |
| answer for D | group 2 | 0.53 in group 1, 0.47 in group 2 |

---

## 5. Fuzzy C-Means (FCM)

FCM (Dunn, 1973; Bezdek, 1981) is exactly what the bridge produced. The "C" plays the role of the "K" in K-means: the number of groups.

### 5.1 The algorithm

1. Choose $`k`$, $`m\gt 1`$, the tolerance $`\varepsilon`$ and the limit $`T`$. Draw $`k`$ objects at random as the first prototypes.
2. Repeat, for $`t=1,2,\dots`$:
    1. compute the squared distances $`d_{ij}`$ (K1);
    2. update the memberships $`u_{ij}`$ (F2);
    3. update the prototypes $`\mathbf{y}_i`$ (F3);
    4. compute $`J(t)`$ (F1);
3. until

```math
\lvert J(t)-J(t-1)\rvert<\varepsilon\quad\text{or}\quad t=T \qquad \text{(F4)}
```

`methods/FCM.py` uses $`\varepsilon=0.0001`$ and $`T=100`$, and receives $`m`$ in the argument `parM`. Another common stopping rule watches the memberships and stops when none changes by more than $`\varepsilon`$.

### 5.2 Iteration 1 by hand

We use the same customers, the same start as K-means ($`\mathbf{y}_1=A=(1,2)`$ and $`\mathbf{y}_2=C=(3,3)`$) and $`m=2`$.

The distances are those of K-means iteration 1. For the memberships we use the two-group shortcut, $`u_{1j}=d_{2j}/(d_{1j}+d_{2j})`$. For B this gives $`u_{1B}=5/(2+5)=0.714`$ and $`u_{2B}=0.286`$. A sits on $`\mathbf{y}_1`$ and C on $`\mathbf{y}_2`$, so their memberships are 1 and 0.

| Customer | $`d_{1j}`$ | $`d_{2j}`$ | $`u_{1j}`$ | $`u_{2j}`$ | weight $`u_{1j}^2`$ | weight $`u_{2j}^2`$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 5 | 1 (at $`\mathbf{y}_1`$) | 0 | 1.0000 | 0.0000 |
| B | 2 | 5 | 5/7 = 0.714 | 0.286 | 0.5102 | 0.0816 |
| C | 5 | 0 | 0 (at $`\mathbf{y}_2`$) | 1 | 0.0000 | 1.0000 |
| D | 13 | 2 | 2/15 = 0.133 | 0.867 | 0.0178 | 0.7511 |
| E | 34 | 13 | 13/47 = 0.277 | 0.723 | 0.0765 | 0.5233 |
| F | 45 | 20 | 20/65 = 0.308 | 0.692 | 0.0947 | 0.4793 |
| G | 52 | 25 | 25/77 = 0.325 | 0.675 | 0.1054 | 0.4561 |

E, F and G get about 0.3 in group 1 even though they are far from both prototypes. This is the relative nature of the memberships: for E, prototype 2 is closer (13 against 34), but not much closer.

The prototypes are weighted means with weights $`u_{ij}^2`$. For group 1:

```math
y_{11}=\frac{1\cdot 1+0.5102\cdot 2+0\cdot 3+0.0178\cdot 4+0.0765\cdot 6+0.0947\cdot 7+0.1054\cdot 7}{1+0.5102+0+0.0178+0.0765+0.0947+0.1054}=\frac{3.9512}{1.8046}=2.190
```

```math
y_{12}=\frac{1\cdot 2+0.5102\cdot 1+0\cdot 3+0.0178\cdot 4+0.0765\cdot 5+0.0947\cdot 5+0.1054\cdot 6}{1.8046}=\frac{4.0697}{1.8046}=2.255
```

For group 2 the weights are in the last column (they add up to 3.2914), which gives $`\mathbf{y}_2=(15.8551/3.2914,\;13.8355/3.2914)=(4.817,\,4.204)`$.

The criterion is $`J(1)=\sum_j\left(u_{1j}^2\,d_{1j}+u_{2j}^2\,d_{2j}\right)=43.30`$. With two groups and $`m=2`$, the share of each customer simplifies to $`d_{1j}d_{2j}/(d_{1j}+d_{2j})`$, which is faster by hand: B gives $`2\cdot5/7=1.43`$, D gives $`26/15=1.73`$, E $`442/47=9.40`$, F $`900/65=13.85`$, G $`1300/77=16.88`$, and A and C give 0.

![FCM, iteration 1](guide/figures/fig16_fcm_toy_iteration1.png)

*Figure 19. Each customer appears as a pie of its two memberships. Every customer pulls both prototypes, in proportion to its squared membership.*

### 5.3 Iterating until the stopping rule

| $`t`$ | $`\mathbf{y}_1`$ | $`\mathbf{y}_2`$ | $`J(t)`$ | $`\lvert J(t)-J(t-1)\rvert`$ |
| --- | --- | --- | --- | --- |
| 1 | (2.190, 2.255) | (4.817, 4.204) | 43.2954 | - |
| 2 | (2.037, 2.010) | (5.874, 4.918) | 17.4897 | 25.80578 |
| 3 | (2.031, 2.029) | (6.285, 5.133) | 10.0223 | 7.46731 |
| 4 | (2.093, 2.094) | (6.397, 5.192) | 9.1225 | 0.89983 |
| 5 | (2.129, 2.130) | (6.437, 5.212) | 9.0167 | 0.10586 |
| 6 | (2.146, 2.147) | (6.453, 5.221) | 8.9964 | 0.02022 |
| 7 | (2.154, 2.155) | (6.460, 5.224) | 8.9924 | 0.00400 |
| 8 | (2.157, 2.158) | (6.463, 5.226) | 8.9917 | 0.00078 |
| 9 | (2.159, 2.160) | (6.464, 5.226) | 8.9915 | 0.00015 |
| 10 | (2.159, 2.160) | (6.465, 5.227) | 8.9915 | 0.00003 |

At $`t=10`$ the change in $`J`$ falls below $`\varepsilon=0.0001`$, and FCM stops.

![FCM animated](guide/figures/anim_fcm_toy.gif)

*Figure 20. FCM on the seven customers, iteration by iteration. Watch the pie of D: it ends almost half blue and half orange.*

![FCM convergence](guide/figures/fig17_fcm_toy_convergence.png)

*Figure 21. Left: the prototypes travel from A and C to their final positions. Middle: $`J`$ never increases. Right: the stopping rule (F4), on a logarithmic scale.*

The final memberships are:

| Customer | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $`u_{1j}`$ | 0.967 | 0.965 | 0.923 | 0.528 | 0.012 | 0.011 | 0.023 |
| $`u_{2j}`$ | 0.033 | 0.035 | 0.077 | 0.472 | 0.988 | 0.989 | 0.977 |

![K-means and FCM](guide/figures/fig18_kmeans_vs_fcm_memberships.png)

*Figure 22. The same customers, two answers. For FCM, A, B, E and F are clear cases, C is fairly clear and D is undecided.*

The FCM prototypes, $`(2.159, 2.160)`$ and $`(6.465, 5.227)`$, are not those of K-means, $`(2,2)`$ and $`(6,5)`$. The reason is D: it now pulls both prototypes, with weights $`0.528^2=0.28`$ and $`0.472^2=0.22`$, instead of pulling only the second one with weight 1.

> [!TIP]
> **Try it** in [tool 4, FCM iteration by iteration](https://bapimentel.github.io/Clustering-py/#fcm). Step through $`t`$ and check the table of iteration 1 against the one in the text. Then increase $`m`$ and watch the pies become more divided, or drag a customer and follow the new path of the prototypes.

### 5.4 Reading a fuzzy result

When a hard answer is needed, each object goes to the group of its largest membership (D goes to group 1 by a small margin). A largest membership close to $`1/k`$ signals an ambiguous object; a simple rule is to call an object uncertain when its largest membership is below 0.6.

Figure 23 applies FCM to the Iris petals with $`k=3`$. The groups agree with the species almost as well as those of K-means (ARI 0.85 for FCM and 0.89 for K-means). In addition, FCM flags 7 flowers with largest membership below 0.6. Six of them lie on the border between versicolor and virginica, and one versicolor (petals of 3.0 cm by 1.1 cm) lies between setosa and versicolor, with memberships 0.33, 0.55 and 0.12. This list of doubtful flowers is what FCM adds here.

![FCM on Iris](guide/figures/fig19_fcm_iris.png)

*Figure 23. Left: FCM groups. Right: certainty, the largest membership of each flower; the circled flowers are uncertain. To scale.*

### 5.5 Where FCM struggles

The squared Euclidean distance treats every direction the same way, so FCM prefers round groups of similar size. On two long parallel groups (Figure 26, left) it cuts into left and right, like the "same variability" criterion of Figure 7. GK was created for this case.

---

## 6. Gustafson-Kessel (GK)

### 6.1 Each group learns its own shape

GK (Gustafson and Kessel, 1979) gives each group a covariance matrix, which describes the shape and the orientation of the group, and from it a distance of its own. Along the long axis of a group, distances count less; across the group, they count more. To keep a group from cheating by shrinking all its distances, the "volume" of the distance of each group is fixed.

### 6.2 Formulas

GK keeps the criterion (F1), the memberships (F2) and the prototypes (F3) of FCM, and replaces the distance with an adaptive one, computed in three steps:

```math
\mathbf{F}_i=\frac{\sum_{j=1}^{n}u_{ij}^{\,m}\,(\mathbf{x}_j-\mathbf{y}_i)(\mathbf{x}_j-\mathbf{y}_i)^{\top}}{\sum_{j=1}^{n}u_{ij}^{\,m}} \qquad \text{(G1, fuzzy covariance)}
```

```math
\mathbf{N}_i=\left[\rho_i\det(\mathbf{F}_i)\right]^{1/p}\,\mathbf{F}_i^{-1} \qquad \text{(G2, norm matrix, with } \det\mathbf{N}_i=\rho_i=1\text{)}
```

```math
d_{\mathbf{N}_i}(\mathbf{x}_j,\mathbf{y}_i)=(\mathbf{x}_j-\mathbf{y}_i)^{\top}\mathbf{N}_i\,(\mathbf{x}_j-\mathbf{y}_i) \qquad \text{(G3, adaptive distance)}
```

Papers on GK write the norm matrix as $`\mathbf{A}_i`$; here we call it $`\mathbf{N}_i`$ because $`A`$ will name another matrix in part 7. When $`\mathbf{N}_i`$ is the identity, (G3) is the squared Euclidean distance and GK is FCM. The algorithm is that of FCM with one extra step: after the prototypes are updated, $`\mathbf{F}_i`$ and $`\mathbf{N}_i`$ are recomputed for the next iteration.

### 6.3 GK by hand

Suppose GK has already found two groups of four points. To shorten the arithmetic, the members have membership 1. In the real algorithm these weights are $`u_{ij}^m`$, as in FCM.

Group 1 is wide: $`(0,2)`$, $`(4,2)`$, $`(2,3)`$ and $`(2,1)`$. Group 2 is round: $`(7,2)`$, $`(9,2)`$, $`(8,3)`$ and $`(8,1)`$.

The prototypes (F3) are the means, $`\mathbf{y}_1=(2,2)`$ and $`\mathbf{y}_2=(8,2)`$.

For the covariances (G1), take the deviations of group 1 from $`(2,2)`$, which are $`(-2,0)`$, $`(2,0)`$, $`(0,1)`$ and $`(0,-1)`$, and average the squares and the cross products:

```math
\mathbf{F}_1=\frac{1}{4}\begin{bmatrix}4+4+0+0 & 0\\ 0 & 0+0+1+1\end{bmatrix}=\begin{bmatrix}2 & 0\\ 0 & 0.5\end{bmatrix},\qquad
\mathbf{F}_2=\frac{1}{4}\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}0.5 & 0\\ 0 & 0.5\end{bmatrix}
```

The norm matrices (G2), with $`p=2`$:

```math
\det\mathbf{F}_1=2\cdot0.5=1\;\Rightarrow\;\mathbf{N}_1=1^{1/2}\begin{bmatrix}1/2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}0.5 & 0\\ 0 & 2\end{bmatrix},\qquad
\det\mathbf{F}_2=0.25\;\Rightarrow\;\mathbf{N}_2=0.25^{1/2}\begin{bmatrix}2 & 0\\ 0 & 2\end{bmatrix}=\begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix}
```

Both have determinant 1. The wide group got a matrix that halves the horizontal differences and doubles the vertical ones. The round group keeps the ordinary distance.

Now the distances (G3) of two new points, $`Q=(5,2)`$ and $`R=(2,4)`$:

| Point | Euclidean $`d_1`$ | Euclidean $`d_2`$ | GK $`d_{\mathbf{N}_1}`$ | GK $`d_{\mathbf{N}_2}`$ |
| --- | --- | --- | --- | --- |
| $`Q=(5,2)`$ | $`3^2+0^2=9`$ | $`3^2+0^2=9`$ | $`0.5\cdot 3^2+2\cdot 0^2=4.5`$ | 9 |
| $`R=(2,4)`$ | $`0^2+2^2=4`$ | $`6^2+2^2=40`$ | $`0.5\cdot 0^2+2\cdot 2^2=8`$ | 40 |

and their memberships (F2) with $`m=2`$:

| Point | FCM $`u_1`$ | GK $`u_1`$ |
| --- | --- | --- |
| $`Q`$ | $`9/(9+9)=0.50`$ | $`9/(4.5+9)=0.67`$ |
| $`R`$ | $`40/(4+40)=0.91`$ | $`40/(8+40)=0.83`$ |

Their shares of the criterion (F1 with G3) are $`4.5\cdot9/13.5=3.00`$ for $`Q`$ and $`8\cdot40/48=6.67`$ for $`R`$.

GK learned that group 1 is wide and thin. Being 3 units along the group (Q) costs less than being 2 units across the group (R), the opposite of what the Euclidean distance says. The four members of group 1 all have GK distance 2, while their Euclidean distances are 4, 4, 1 and 1: for GK they are equally typical.

![GK by hand](guide/figures/fig20_gk_by_hand.png)

*Figure 24. Curves of equal distance, to scale. Left: Euclidean circles, with the boundary $`u_1=0.5`$ halfway between the groups. Right: the GK ellipses for the wide group; the boundary moves toward the round group.*

<details>
<summary>Exercise: a tilted group, with answer</summary>

A group has the points $`(-2,-2)`$, $`(2,2)`$, $`(-1,1)`$ and $`(1,-1)`$, membership 1 and prototype $`(0,0)`$. Compute $`\mathbf{F}`$, $`\mathbf{N}`$ and the GK distances of $`(2,2)`$ and $`(-1,1)`$.

Answer:

```math
\mathbf{F}=\frac{1}{4}\begin{bmatrix}10 & 6\\ 6 & 10\end{bmatrix}=\begin{bmatrix}2.5 & 1.5\\ 1.5 & 2.5\end{bmatrix},\qquad
\det\mathbf{F}=6.25-2.25=4,\qquad
\mathbf{N}=4^{1/2}\,\mathbf{F}^{-1}=\begin{bmatrix}1.25 & -0.75\\ -0.75 & 1.25\end{bmatrix}
```

Both points have GK distance 4, even though their squared Euclidean distances are 8 and 2, because the group is stretched along the diagonal.

</details>

> [!TIP]
> **Try it** in [tool 5, GK: the distance that adapts](https://bapimentel.github.io/Clustering-py/#gk). With stretch 4 and rotation 0 you see the numbers of this section. Stretch, rotate, switch to the Euclidean distance and drag the diamond: the table shows $`u_1`$ of FCM and of GK side by side, and the matrix $`\mathbf{N}_1`$ is recomputed right away.

### 6.4 GK in action

On two long parallel groups, FCM cuts into left and right (ARI 0.00), while GK finds the two rows (ARI 1.00). The covariances it learns are long horizontal ellipses:

```math
\mathbf{F}_1\approx\begin{bmatrix}4.51 & 0\\ 0 & 0.12\end{bmatrix},\qquad
\mathbf{F}_2\approx\begin{bmatrix}4.81 & 0.18\\ 0.18 & 0.15\end{bmatrix}
```

![GK animated](guide/figures/anim_gk_rows.gif)

*Figure 25. GK starting from a bad guess. The ellipses start round and tilted and, in a few iterations, stretch along the two rows.*

![GK and FCM](guide/figures/fig21_gk_vs_fcm_rows.png)

*Figure 26. Two long parallel groups, to scale. Left: FCM. Right: GK, with the ellipses of its covariance matrices.*

### 6.5 Precautions with GK

GK needs enough objects in each group to estimate a shape: well over $`p+1`$. On the seven customers it collapses. Group 1 keeps only A and B, and C and D go to group 2. The covariance of group 1 has determinant 0, because two points always lie on a line:

```math
\mathbf{F}_1=\begin{bmatrix}0.25 & -0.25\\ -0.25 & 0.25\end{bmatrix},\qquad \det\mathbf{F}_1=0.25\cdot0.25-(-0.25)^2=0
```

Improved versions add a small multiple of the identity to $`\mathbf{F}_i`$ or limit the ratio between its largest and smallest eigenvalues (Babuška et al., 2002).

The fixed volume ($`\rho_i=1`$) makes it hard to fit groups of very different sizes. Each iteration inverts one $`p\times p`$ matrix per group, and with many variables (30 in the breast cancer data of part 11) the estimates become unstable. Finally, `methods/GK.py` builds the first covariances from a random membership table; fix the numpy seed if you want to repeat a run exactly.

---

## 7. Multivariate Fuzzy C-Means (MFCM)

### 7.1 One membership per group and per variable

FCM gives one membership for each object and group. But the variables of an object can tell different stories: a customer may look like group 1 by visits and like group 2 by spending. MFCM (Pimentel and de Souza, 2013) computes one membership for each object, group and variable, $`u_{ijv}`$, which reads "how much object $`j`$ belongs to group $`i`$ according to variable $`v`$".

Three rules follow. For each object, all its $`k\cdot p`$ memberships share a total of 1. Adding them over the variables gives the usual membership in each group, $`u_{ij}=\sum_v u_{ijv}`$. And each coordinate of a prototype is computed with its own weights, the memberships of that variable. The result answers two questions at once: which group, and because of which variable.

### 7.2 Formulas

The per-variable distance and the criterion:

```math
d_{ijv}=\left(x_{jv}-y_{iv}\right)^2 \qquad \text{(M1)}
```

```math
J=\sum_{i=1}^{k}\sum_{j=1}^{n}\sum_{v=1}^{p}u_{ijv}^{\,m}\,d_{ijv}
\quad\text{with}\quad\sum_{i=1}^{k}\sum_{v=1}^{p}u_{ijv}=1 \qquad \text{(M2)}
```

The membership has the form of (F2), but the competition is among all $`k\cdot p`$ pairs of group and variable:

```math
u_{ijv}=\left[\sum_{h=1}^{k}\sum_{w=1}^{p}\left(\frac{d_{ijv}}{d_{hjw}}\right)^{\frac{1}{m-1}}\right]^{-1} \qquad \text{(M3)}
```

Each coordinate of a prototype is a weighted mean of that variable alone:

```math
y_{iv}=\frac{\sum_{j=1}^{n}u_{ijv}^{\,m}\,x_{jv}}{\sum_{j=1}^{n}u_{ijv}^{\,m}} \qquad \text{(M4)}
```

and the membership in each group is the sum over the variables:

```math
u_{ij}=\sum_{v=1}^{p}u_{ijv} \qquad \text{(M5)}
```

With $`m=2`$, (M3) is again a split proportional to the inverse of the distances: $`u_{ijv}=(1/d_{ijv})/\sum_{h}\sum_{w}(1/d_{hjw})`$. The algorithm and the stopping rule are those of FCM: distances (M1), memberships (M3), prototypes (M4) and criterion (M2), until $`\lvert J(t)-J(t-1)\rvert\lt \varepsilon`$.

### 7.3 Iteration 1 by hand

Same customers, same start ($`\mathbf{y}_1=A=(1,2)`$, $`\mathbf{y}_2=C=(3,3)`$), $`m=2`$. Now each customer has four distances, one for each pair of group and variable. For D $`=(4,4)`$:

```math
d_{1D1}=(4-1)^2=9,\quad d_{1D2}=(4-2)^2=4,\quad d_{2D1}=(4-3)^2=1,\quad d_{2D2}=(4-3)^2=1
```

The inverses of the distances are $`1/9=0.111`$, $`1/4=0.25`$, 1 and 1, which add up to 2.361. Dividing each one by the total,

```math
u_{1D1}=\frac{0.111}{2.361}=0.047,\quad u_{1D2}=\frac{0.25}{2.361}=0.106,\quad u_{2D1}=\frac{1}{2.361}=0.424,\quad u_{2D2}=0.424
```

so $`u_{1D}=0.047+0.106=0.153`$ and $`u_{2D}=0.424+0.424=0.847`$. For B $`=(2,1)`$ the four distances are 1, 1, 1 and 4, the inverses 1, 1, 1 and 0.25 (total 3.25), so three memberships of B are $`4/13=0.308`$ and one is $`1/13=0.077`$. A sits on $`\mathbf{y}_1`$ in both variables and splits its membership equally between them, 0.5 and 0.5; C does the same with $`\mathbf{y}_2`$.

| Customer | $`d_{1j1}`$ | $`d_{1j2}`$ | $`d_{2j1}`$ | $`d_{2j2}`$ | $`u_{1j1}`$ | $`u_{1j2}`$ | $`u_{2j1}`$ | $`u_{2j2}`$ | $`u_{1j}`$ | $`u_{2j}`$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 4 | 1 | 0.500 | 0.500 | 0 | 0 | 1.000 | 0.000 |
| B | 1 | 1 | 1 | 4 | 0.308 | 0.308 | 0.308 | 0.077 | 0.615 | 0.385 |
| C | 4 | 1 | 0 | 0 | 0 | 0 | 0.500 | 0.500 | 0.000 | 1.000 |
| D | 9 | 4 | 1 | 1 | 0.047 | 0.106 | 0.424 | 0.424 | 0.153 | 0.847 |
| E | 25 | 9 | 9 | 4 | 0.078 | 0.217 | 0.217 | 0.488 | 0.295 | 0.705 |
| F | 36 | 9 | 16 | 4 | 0.062 | 0.246 | 0.138 | 0.554 | 0.308 | 0.692 |
| G | 36 | 16 | 16 | 9 | 0.105 | 0.237 | 0.237 | 0.421 | 0.342 | 0.658 |

The order of the indices is group $`i`$, customer $`j`$, variable $`v`$, with variable 1 = visits and variable 2 = spending.

Each prototype coordinate (M4) uses its own column of weights. The visits coordinate of prototype 1 uses the squares of the column $`u_{1j1}`$: A 0.2500, B 0.0947, C 0, D 0.0022, E 0.0061, F 0.0038, G 0.0111.

```math
y_{11}=\frac{0.2500\cdot1+0.0947\cdot2+0\cdot3+0.0022\cdot4+0.0061\cdot6+0.0038\cdot7+0.0111\cdot7}{0.2500+0.0947+0+0.0022+0.0061+0.0038+0.0111}=\frac{0.5889}{0.3679}=1.601
```

In the same way, $`y_{12}=2.914`$, $`y_{21}=3.815`$ and $`y_{22}=4.546`$. Compare with the first FCM prototypes, $`(2.190, 2.255)`$ and $`(4.817, 4.204)`$: in MFCM, the two coordinates of a prototype are pulled by different customers. The criterion is $`J(1)=8.69`$.

### 7.4 After convergence

MFCM stops at $`t=16`$, when $`\lvert J(16)-J(15)\rvert=0.000099\lt 0.0001`$. Some of the iterations:

| $`t`$ | $`\mathbf{y}_1`$ | $`\mathbf{y}_2`$ | $`J(t)`$ | $`\lvert J(t)-J(t-1)\rvert`$ |
| --- | --- | --- | --- | --- |
| 1 | (1.601, 2.914) | (3.815, 4.546) | 8.6884 | - |
| 2 | (1.669, 2.992) | (4.071, 5.200) | 2.2028 | 6.48556 |
| 3 | (1.682, 2.930) | (4.009, 5.275) | 1.0246 | 1.17824 |
| 4 | (1.706, 2.907) | (4.005, 5.293) | 0.9955 | 0.02903 |
| 8 | (1.768, 2.858) | (4.004, 5.299) | 0.9889 | 0.00069 |
| 12 | (1.798, 2.827) | (4.004, 5.299) | 0.9876 | 0.00021 |
| 16 | (1.816, 2.805) | (4.004, 5.299) | 0.9870 | 0.000099 |

The final memberships:

| Customer | $`u_{1j1}`$ (g1, visits) | $`u_{1j2}`$ (g1, spending) | $`u_{2j1}`$ (g2, visits) | $`u_{2j2}`$ (g2, spending) | $`u_{1j}`$ | $`u_{2j}`$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.467 | 0.470 | 0.034 | 0.028 | 0.937 | 0.063 |
| B | 0.979 | 0.011 | 0.009 | 0.002 | 0.990 | 0.010 |
| C | 0.024 | 0.936 | 0.034 | 0.006 | 0.960 | 0.040 |
| D | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| E | 0.005 | 0.018 | 0.021 | 0.956 | 0.023 | 0.977 |
| F | 0.003 | 0.018 | 0.010 | 0.969 | 0.021 | 0.979 |
| G | 0.016 | 0.043 | 0.049 | 0.892 | 0.059 | 0.941 |

![MFCM memberships](guide/figures/fig22_mfcm_toy_memberships.png)

*Figure 27. The per-variable memberships of MFCM at iteration 1 and after convergence. The two columns on the right of each panel are the sums, the usual memberships $`u_{1j}`$ and $`u_{2j}`$.*

### 7.5 How to read a membership: weight times vote

Each per-variable membership can be split into two numbers that are easy to interpret:

```math
u_{ijv}=w_{jv}\cdot\pi_{ijv},\qquad
w_{jv}=\sum_{h=1}^{k}u_{hjv},\qquad
\pi_{ijv}=\frac{u_{ijv}}{w_{jv}} \qquad \text{(M6)}
```

The weight $`w_{jv}`$ is the part of the membership of object $`j`$ that flows through variable $`v`$: how loudly that variable speaks for this object. The weights of an object add up to 1. The vote $`\pi_{ijv}`$ says which group variable $`v`$, on its own, points to; the votes of a variable add up to 1 over the groups. A short computation with (M3) shows that the vote is simply the FCM membership computed with that variable alone:

```math
\pi_{ijv}=\frac{(1/d_{ijv})^{1/(m-1)}}{\sum_{h=1}^{k}(1/d_{hjv})^{1/(m-1)}}
```

Take customer D at iteration 1. Its visits are 9 from prototype 1 and 1 from prototype 2, so visits vote $`1/(1+9)=0.1`$ for group 1 and 0.9 for group 2. Its spending is 4 and 1 away, so spending votes $`1/(1+4)=0.2`$ and 0.8. The weights are $`w_{D1}=0.047+0.424=0.471`$ for visits and $`w_{D2}=0.106+0.424=0.529`$ for spending. Both variables vote mainly for group 2 and speak with similar weights, so D ends with $`u_{2D}=0.471\cdot0.9+0.529\cdot0.8=0.847`$.

A variable gets a large weight when the object is close to some prototype in that variable, whatever the group. It votes strongly for group $`i`$ when the object is much closer to prototype $`i`$ than to the others in that variable. After convergence, the weights explain each customer:

| Customer | Group | Weight of visits | Weight of spending | Reading |
| --- | --- | --- | --- | --- |
| A | 1 | 0.501 | 0.499 | both variables tie A to group 1 |
| B | 1 | 0.988 | 0.012 | B belongs to group 1 because of visits |
| C | 1 | 0.058 | 0.942 | C belongs to group 1 because of spending |
| D | 2 | 1.000 | 0.000 | D belongs to group 2 because of visits |
| E | 2 | 0.026 | 0.974 | E belongs to group 2 because of spending |
| F | 2 | 0.013 | 0.987 | same |
| G | 2 | 0.065 | 0.935 | same |

Why does visits take everything in the case of D? The visits coordinate of prototype 2 settled at 4.004, right on D's 4 visits. A distance of almost zero gives an almost infinite inverse, so in (M3) that single pair of group and variable takes almost all of D's membership. The spending coordinate of prototype 2 settled at 5.30, among the spending of E, F and G, and that is why spending carries their memberships.

> [!TIP]
> **Try it** in [tool 6, MFCM: weight and vote](https://bapimentel.github.io/Clustering-py/#mfcm). Move the new customer across the plane and follow the four bars $`u_{ijv}`$ and the weight-times-vote block. Put the diamond on one of the thin lines that mark the coordinates of the prototypes: that variable takes almost all of the membership. Switch the background to FCM and compare circles with crosses, or go back to $`t=1`$ and check customer D.

### 7.6 Two summaries for each group: the matrices A and V

With many objects we need a summary per group. Two are useful, and they answer different questions.

The participation matrix $`A=[a_{iv}]`$ says where the membership of group $`i`$ flows:

```math
a_{iv}=\frac{\sum_{j=1}^{n}u_{ijv}}{\sum_{j=1}^{n}\sum_{w=1}^{p}u_{ijw}} \qquad \text{(M7)}
```

Each row of $`A`$ adds up to 1. This is the matrix computed by `compute_aij` in `methods/MFCM.py`. For the seven customers, group 1 is held half by visits and half by spending ($`a_{11}=0.50`$, $`a_{12}=0.50`$`), and group 2 mainly by spending (`$`a_{21}=0.29`$, $`a_{22}=0.71`$).

The vote matrix $`V=[\bar{\pi}_{iv}]`$ says how much each variable points the members of group $`i`$ to their own group. It is the mean of the votes over the objects whose largest membership is group $`i`$:

```math
\bar{\pi}_{iv}=\frac{1}{\lvert G_i\rvert}\sum_{j\in G_i}\pi_{ijv} \qquad \text{(M8)}
```

where $`G_i`$ is the set of objects assigned to group $`i`$. A value close to 1 means "on its own, this variable already says these objects belong here". A value close to $`1/k`$ means "this variable does not tell the groups apart".

The two matrices can disagree, and the difference is informative. $`A`$ follows the variables in which the objects are close to a prototype coordinate, which may be variables that separate the groups or just variables in which many objects have the same value. $`V`$ follows the variables that separate the groups. Read $`A`$ to learn what holds a group together in the computation of MFCM itself, and $`V`$ to learn what sets it apart from the others. Section 11.1 shows both on real flowers.

### 7.7 Precautions

MFCM memberships follow single variables. An object that matches a prototype well in one variable belongs to that group with a high degree, no matter what its other variables say. This is the strength of MFCM when the groups are defined by one variable each (section 10.3), and it is also what draws the crosses in its membership maps (section 10.2).

A prototype coordinate is a weighted mean of the objects that this variable explains, not the plain mean of the group. With few objects it can land on a single object, as happened with D.

Variables with few distinct values, such as 0/1 attributes, do not suit the method. A prototype coordinate can land exactly on one of these values, many distances become zero at the same time, and the memberships of all those objects are split equally among the tied pairs, which carries no information.

---

## 8. Scoring a clustering: ARI, NMI and the fuzzy Rand index

When the true classes are known, as in synthetic data or in labeled data kept aside for testing, we can measure how close a clustering came to them. This part presents three such scores. The Adjusted Rand Index (ARI) and the normalized mutual information (NMI) look only at the hard partition, that is, at the group of largest membership of each object. The fuzzy Rand index (FR) looks at the membership degrees themselves.

None of the three depends on the names of the groups. If the method calls "group 2" what the data call "class 1", the scores do not change, because they only ask which objects end up together. And all three need the classes, so they serve to test methods on data whose answer is known. In real use there are no classes, and the method can only rely on its own criterion $`J`$ (part 9).

### 8.1 A small example

Six objects belong to two classes, P (objects 1, 2 and 3) and Q (objects 4, 5 and 6). A fuzzy method with $`k=2`$ gave them the memberships below. The hard partition takes, for each object, the group with the largest membership.

| Object $`j`$ | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| class | P | P | P | Q | Q | Q |
| $`u_{1j}`$ | 0.9 | 0.8 | 0.4 | 0.3 | 0.1 | 0.2 |
| $`u_{2j}`$ | 0.1 | 0.2 | 0.6 | 0.7 | 0.9 | 0.8 |
| group | G1 | G1 | G2 | G2 | G2 | G2 |

The method got everything right except object 3, which belongs to class P but leans toward group 2. Figure 28 shows the memberships and the two ways of looking at the pairs that we use below.

![The six objects of the example and their pairs](guide/figures/fig32_metrics_example.png)

*Figure 28. Left: the memberships of the six objects, with the class of each one in parentheses. Middle: for each pair, whether the classes and the groups put the two objects together (T) or apart (A); orange pairs are the ones on which they disagree. Right: the disagreement of each pair in the fuzzy Rand index.*

ARI and NMI start from the contingency table, which counts the objects of each class in each group. We write $`n_{cg}`$ for the number of objects of class $`c`$ in group $`g`$, $`a_c`$ for the size of class $`c`$ and $`b_g`$ for the size of group $`g`$.

| | G1 | G2 | class size $`a_c`$ |
| --- | --- | --- | --- |
| P | 2 | 1 | 3 |
| Q | 0 | 3 | 3 |
| group size $`b_g`$ | 2 | 4 | $`n=6`$ |

### 8.2 The Rand index and the ARI: counting pairs

Look at the pairs of objects. Six objects form $`\binom{6}{2}=15`$ pairs, since $`x`$ objects form $`\binom{x}{2}=x(x-1)/2`$ pairs. For each pair, the classes say "together" or "apart", and so does the clustering. The Rand index (Rand, 1971) is the share of pairs on which the two agree:

```math
\text{RI}=\frac{\text{pairs together in both}+\text{pairs apart in both}}{\binom{n}{2}} \qquad \text{(A1)}
```

You can count the pairs in the middle panel of Figure 28, or get them from the contingency table:

| Pairs | Formula | In the example |
| --- | --- | --- |
| together in both | $`\sum_{c,g}\binom{n_{cg}}{2}`$ | $`\binom{2}{2}+\binom{1}{2}+\binom{0}{2}+\binom{3}{2}=1+0+0+3=4`$ |
| together in the classes | $`\sum_c\binom{a_c}{2}`$ | $`\binom{3}{2}+\binom{3}{2}=3+3=6`$ |
| together in the groups | $`\sum_g\binom{b_g}{2}`$ | $`\binom{2}{2}+\binom{4}{2}=1+6=7`$ |
| apart in both | all $`-`$ classes $`-`$ groups $`+`$ both | $`15-6-7+4=6`$ |

So $`\text{RI}=(4+6)/15=0.667`$. Two thirds of the pairs agree, which sounds reasonable, but groups drawn at random also agree on many pairs. If we choose at random which 2 of the 6 objects form G1, the average RI over the 15 possible choices is 0.507.

The ARI of Hubert and Arabie (1985) removes this chance agreement. It takes the number of pairs together in both (the index), subtracts the value expected when groups of the same sizes are drawn at random, and divides by the largest value the index could reach:

```math
\text{ARI}=\frac{\text{index}-\text{expected}}{\text{maximum}-\text{expected}} \qquad \text{(A2)}
```

```math
\text{index}=\sum_{c,g}\binom{n_{cg}}{2},\qquad
\text{expected}=\frac{\sum_c\binom{a_c}{2}\,\sum_g\binom{b_g}{2}}{\binom{n}{2}},\qquad
\text{maximum}=\frac{1}{2}\Big[\sum_c\binom{a_c}{2}+\sum_g\binom{b_g}{2}\Big]
```

In the example the index is 4, the expected value is $`6\cdot7/15=2.8`$ and the maximum is $`(6+7)/2=6.5`$, so

```math
\text{ARI}=\frac{4-2.8}{6.5-2.8}=\frac{1.2}{3.7}=0.324
```

ARI is 1 when the partitions are identical and 0 on average for random groups (exactly 0 over the 15 random choices above). It can be negative when the agreement is worse than chance. One misplaced object out of six brings it down to 0.324, a much harsher verdict than the 0.667 of RI.

### 8.3 NMI: how much the groups tell about the classes

NMI comes from information theory (Strehl and Ghosh, 2002). Pick an object at random. The entropy measures how uncertain we are about its class, or about its group:

```math
H(\text{classes})=-\sum_c\frac{a_c}{n}\log\frac{a_c}{n},\qquad
H(\text{groups})=-\sum_g\frac{b_g}{n}\log\frac{b_g}{n} \qquad \text{(N1)}
```

The mutual information measures how much the uncertainty about the class drops once we know the group. Empty cells ($`n_{cg}=0`$) add nothing:

```math
I=\sum_{c,g}\frac{n_{cg}}{n}\log\frac{n\,n_{cg}}{a_c\,b_g} \qquad \text{(N2)}
```

NMI divides $`I`$ by the mean of the two entropies, so it goes from 0, when the groups say nothing about the classes, to 1, when the partitions are identical:

```math
\text{NMI}=\frac{I}{\big[H(\text{classes})+H(\text{groups})\big]/2} \qquad \text{(N3)}
```

The base of the logarithm cancels in (N3). With base 2 the entropies are in bits, which makes the example easy to follow. The classes split 3 and 3, so $`H(\text{classes})=1`$ bit. The groups split 2 and 4, so

```math
H(\text{groups})=\frac{2}{6}\log_2\frac{6}{2}+\frac{4}{6}\log_2\frac{6}{4}=0.528+0.390=0.918\ \text{bits}
```

The mutual information adds one term per cell of the contingency table:

| Cell | $`n_{cg}/n`$ | $`n\,n_{cg}/(a_c b_g)`$ | Term |
| --- | --- | --- | --- |
| P, G1 | 2/6 | $`6\cdot2/(3\cdot2)=2`$ | $`\frac{2}{6}\log_2 2=0.333`$ |
| P, G2 | 1/6 | $`6\cdot1/(3\cdot4)=0.5`$ | $`\frac{1}{6}\log_2 0.5=-0.167`$ |
| Q, G1 | 0 | | 0 |
| Q, G2 | 3/6 | $`6\cdot3/(3\cdot4)=1.5`$ | $`\frac{3}{6}\log_2 1.5=0.292`$ |

So $`I=0.459`$ bits and

```math
\text{NMI}=\frac{0.459}{(1+0.918)/2}=0.479
```

Unlike ARI, NMI does not subtract what chance gives: the 15 random choices of G1 have NMI 0.191 on average, not 0. This bias grows with the number of groups and shrinks with the number of objects (Vinh et al., 2010), so compare NMI values only between partitions with similar numbers of groups. The version above, with the arithmetic mean of the two entropies, is the one Clustering-py reports.

### 8.4 The fuzzy Rand index: comparing the memberships

ARI and NMI give the same score to a clustering that is sure of every object and to one that hesitates everywhere but has the same largest memberships. The fuzzy Rand index looks at the degrees. For two objects $`a`$ and $`b`$ with membership vectors $`\mathbf{u}_a=(u_{1a},\dots,u_{ka})`$ and $`\mathbf{u}_b`$, the degree to which the clustering puts them together is

```math
E_{ab}=1-\frac{\lVert\mathbf{u}_a-\mathbf{u}_b\rVert^2}{k} \qquad \text{(R1)}
```

The classes give $`E_{ab}=1`$ when the two objects are in the same class and $`1-2/k`$ when they are not, the value that two different hard memberships would give. FR averages the agreement over all pairs:

```math
FR=1-\frac{1}{n(n-1)/2}\sum_{a \lt b}\left\lvert E_{ab}^{\text{clustering}}-E_{ab}^{\text{classes}}\right\rvert \qquad \text{(R2)}
```

This follows the idea of Hüllermeier et al. (2012). With $`k=2`$ the computation is short. The two memberships of an object add up to 1, so $`u_{2a}-u_{2b}=-(u_{1a}-u_{1b})`$ and $`\lVert\mathbf{u}_a-\mathbf{u}_b\rVert^2=2\,(u_{1a}-u_{1b})^2`$. Then (R1) becomes

```math
E_{ab}^{\text{clustering}}=1-(u_{1a}-u_{1b})^2,
```

and the classes give $`E_{ab}=1`$ for a pair in the same class and $`1-2/2=0`$ for a pair in different classes. The table goes through the 15 pairs of the example.

| Pair | Same class? | $`u_{1a}-u_{1b}`$ | $`E^{\text{clustering}}`$ | $`E^{\text{classes}}`$ | Disagreement |
| --- | --- | --- | --- | --- | --- |
| 1, 2 | yes | 0.1 | 0.99 | 1 | 0.01 |
| 1, 3 | yes | 0.5 | 0.75 | 1 | 0.25 |
| 2, 3 | yes | 0.4 | 0.84 | 1 | 0.16 |
| 4, 5 | yes | 0.2 | 0.96 | 1 | 0.04 |
| 4, 6 | yes | 0.1 | 0.99 | 1 | 0.01 |
| 5, 6 | yes | $`-0.1`$ | 0.99 | 1 | 0.01 |
| 1, 4 | no | 0.6 | 0.64 | 0 | 0.64 |
| 1, 5 | no | 0.8 | 0.36 | 0 | 0.36 |
| 1, 6 | no | 0.7 | 0.51 | 0 | 0.51 |
| 2, 4 | no | 0.5 | 0.75 | 0 | 0.75 |
| 2, 5 | no | 0.7 | 0.51 | 0 | 0.51 |
| 2, 6 | no | 0.6 | 0.64 | 0 | 0.64 |
| 3, 4 | no | 0.1 | 0.99 | 0 | 0.99 |
| 3, 5 | no | 0.3 | 0.91 | 0 | 0.91 |
| 3, 6 | no | 0.2 | 0.96 | 0 | 0.96 |

The disagreements add up to $`0.48`$ for the six pairs of the same class and $`6.27`$ for the nine pairs of different classes, $`6.75`$ in all, so

```math
FR=1-\frac{6.75}{15}=0.55
```

Object 3 is responsible for the largest disagreements (0.99, 0.91 and 0.96): its memberships are close to those of objects 4, 5 and 6, which are in the other class. But the pairs of different classes that do not involve object 3 also cost a lot, between 0.36 and 0.75, because a pair of different classes needs $`u_{1a}-u_{1b}=\pm1`$ to reach $`E=0`$, that is, two crisp and opposite memberships. FR only reaches 1 when the memberships are both crisp and correct, so memberships that are correct but hesitant score less.

FR is a Rand index for degrees. With hard memberships, a pair in the same group has $`E=1`$ and a pair in different groups has $`E=1-2/k`$, so each pair on which the clustering and the classes disagree costs $`2/k`$ and

```math
FR=1-\frac{2}{k}\,(1-\text{RI})
```

With $`k=2`$ this is RI itself: the hard memberships of G1 and G2, $`(1,0)`$ or $`(0,1)`$, would give $`FR=0.667`$. The fuzzy memberships of the example give less, 0.55, because of their hesitation. Like RI, FR is not corrected for chance. The answer that commits to nothing, $`(0.5,0.5)`$ for everyone, has $`E=1`$ for every pair, so it disagrees fully on the nine pairs of different classes and gets $`FR=1-9/15=0.4`$. Compare every FR with this uniform baseline: a method that does not beat it learned nothing about the classes.

> [!TIP]
> **Try it** in [tool 7, fuzzy Rand index](https://bapimentel.github.io/Clustering-py/#fr). Change the memberships of three objects and follow the table of pairs. The "correct but hesitant" example shows a case with ARI 1 and FR 0.573.

### 8.5 Which score to read

| | ARI | NMI | FR |
| --- | --- | --- | --- |
| compares | the hard partition, pair by pair | the hard partition, through information | the memberships, pair by pair |
| identical partitions | 1 | 1 | 1, if the memberships are crisp |
| random groups | about 0 | above 0 | well above 0; compare with the uniform answer |
| in the example | 0.324 | 0.479 | 0.55 (uniform answer: 0.4) |

ARI answers the first question, whether the partition is right, with chance already removed. NMI looks at the same partition from another angle and is useful to compare with published results, many of which report it. FR is the only one of the three that sees whether the degrees are confident where they should be and hesitant where the classes really overlap.

---

## 9. Testing a method: repetitions and Monte Carlo

Part 8 scores one result. To say how well a method does on a kind of data, one result is not enough, because chance enters a clustering in two places. This part shows how to deal with each of them, with one loop per source of chance.

### 9.1 Two sources of chance

The first source is the start. Every method of this guide begins with $`k`$ objects drawn at random as prototypes, and different starts can stop at different local minima of $`J`$ (section 3.6). A single run can be unlucky.

The second source is the sample. A synthetic dataset comes from a generator, a recipe such as "50 points around this center with this spread". Each draw from the generator gives other points, and the scores of a method change a little from one draw to the next. A single sample can favor one method by luck.

The inner loop, the **repetitions**, deals with the start: the algorithm runs $`\text{rep}`$ times on the same data, from $`\text{rep}`$ different starts. The outer loop, the **Monte Carlo replications**, deals with the sample: everything is done again on $`\text{mc}`$ new samples of the same generator.

### 9.2 Repetitions: the criterion chooses the run

In replication $`r`$ the algorithm runs $`\text{rep}`$ times on the same data $`X^{(r)}`$, each time from a new random start. Run $`s`$ ends with a membership matrix $`U_s^{(r)}`$ and a criterion $`J_s^{(r)}`$. The run kept is the one with the smallest criterion,

```math
s^{*}=\underset{s=1,\dots,\text{rep}}{\arg\min}\; J_s^{(r)} \qquad \text{(E1)}
```

and the scores of replication $`r`$ are the scores of part 8 computed for that run:

```math
\text{ARI}_r=\text{ARI}\big(U_{s^*}^{(r)},\text{classes}\big),\qquad
\text{NMI}_r=\text{NMI}\big(U_{s^*}^{(r)},\text{classes}\big),\qquad
\text{FR}_r=\text{FR}\big(U_{s^*}^{(r)},\text{classes}\big) \qquad \text{(E2)}
```

The run is chosen by $`J`$, not by a score, for two reasons. $`J`$ is what the algorithm minimizes, so a smaller $`J`$ means a better answer by the method's own standard. And $`J`$ is available in real use, when nobody knows the classes. Choosing the run with the highest ARI would use the answer to pick the answer, and the scores would look better than what the method can deliver on its own. The classes enter only at the end, to score the run that $`J`$ chose.

(E1) compares values of $`J`$ from the same method on the same data. Values of $`J`$ from different methods cannot be compared, because each method minimizes a different function.

### 9.3 Monte Carlo: many samples of the same problem

The outer loop repeats the whole procedure for $`r=1,\dots,\text{mc}`$. Each replication draws a new sample $`X^{(r)}`$, runs the repetitions and gives one row of a results table, with $`\text{ARI}_r`$, $`\text{NMI}_r`$ and $`\text{FR}_r`$. At the end each score has $`\text{mc}`$ values, summarized by their mean and standard deviation:

```math
\overline{\text{ARI}}=\frac{1}{\text{mc}}\sum_{r=1}^{\text{mc}}\text{ARI}_r,\qquad
s_{\text{ARI}}=\sqrt{\frac{1}{\text{mc}}\sum_{r=1}^{\text{mc}}\big(\text{ARI}_r-\overline{\text{ARI}}\big)^2} \qquad \text{(E3)}
```

and the same for NMI and FR. The mean says how well the method does on this kind of data. The standard deviation says how much the result changes from one sample to another.

When the data are fixed, as in a real dataset, every replication uses the same objects and only the random starts change. The standard deviation then measures how much the result still depends on the starts after the best of $`\text{rep}`$ runs is kept.

### 9.4 The complete procedure

Written as an algorithm, in the style of section 3.4:

1. Choose the number of replications $`\text{mc}`$ and the number of starts $`\text{rep}`$.
2. For $`r=1,\dots,\text{mc}`$:
    1. draw a new sample $`X^{(r)}`$ from the generator;
    2. for $`s=1,\dots,\text{rep}`$: draw $`k`$ objects of $`X^{(r)}`$ at random as the first prototypes, run the algorithm until its stopping rule and keep $`J_s^{(r)}`$ and $`U_s^{(r)}`$;
    3. keep the run $`s^*`$ with the smallest criterion (E1);
    4. compare $`U_{s^*}^{(r)}`$ with the classes and write $`\text{ARI}_r`$, $`\text{NMI}_r`$ and $`\text{FR}_r`$ in row $`r`$ of the results table (E2).
3. Summarize each column of the table by its mean and standard deviation (E3).

Figure 29 shows the same procedure as a diagram. The blue boxes are the steps where the criterion or the classes come in.

![Flow of an experiment with repetitions and Monte Carlo replications](guide/figures/fig33_mc_flow.png)

*Figure 29. The complete flow of an experiment. The inner frame runs the algorithm rep times on the same sample, from different random starts; the outer frame draws mc samples. The results table holds the values of the example of section 9.5.*

### 9.5 An example

We ran FCM ($`m=2`$, $`k=5`$) on a generator of five round groups with 50, 50, 20, 30 and 10 objects, with $`\text{mc}=50`$ replications and $`\text{rep}=10`$ starts in each one. Figure 30 follows the first three replications.

![Three Monte Carlo replications with ten starts each](guide/figures/fig34_mc_example.png)

*Figure 30. The first three of the 50 replications, to scale. First column: the new sample, colored by class. Second: the criterion J of the 10 starts; the circled start is the one kept. Third: the run with the largest J. Fourth: the run kept. Black crosses are the prototypes, and circled objects ended in a group that does not match their class. Right: the scores of all 50 replications, taking only the first start (gray) or the best of 10 starts (blue), with the mean and the standard deviation.*

The criterion of the 10 starts of each replication:

| Start $`s`$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $`J_s^{(1)}`$ | **98.5** | 98.5 | 98.5 | 127.8 | 127.8 | 127.8 | 127.8 | 127.8 | 127.8 | 98.5 |
| $`J_s^{(2)}`$ | 121.8 | 106.8 | 121.8 | 106.8 | 106.8 | 121.8 | 106.8 | 106.8 | **106.8** | 121.8 |
| $`J_s^{(3)}`$ | 110.6 | 110.6 | 135.4 | 135.4 | 110.6 | 135.4 | 110.6 | **110.6** | 110.6 | 135.4 |

In replication 1, four starts reach $`J=98.5`$ and the other six stop at $`J=127.8`$. The larger value is a local minimum: no prototype goes to the small group at the top right, which joins the group at the bottom right, and three prototypes share the two large groups at the bottom left (Figure 30, third column). That run has ARI 0.70, against 0.90 for the run kept. Starts that tie at the smallest $`J`$ end with the same partition, so it makes no difference which of them is kept; the bold value marks the one in Figure 30.

(E2) gives one row of the results table per replication:

| Replication $`r`$ | $`\text{ARI}_r`$ | $`\text{NMI}_r`$ | $`\text{FR}_r`$ |
| --- | --- | --- | --- |
| 1 | 0.899 | 0.916 | 0.899 |
| 2 | 0.918 | 0.929 | 0.887 |
| 3 | 0.918 | 0.931 | 0.888 |

If we stopped here, with $`\text{mc}=3`$, (E3) would give for ARI

```math
\overline{\text{ARI}}=\frac{0.899+0.918+0.918}{3}=0.912,\qquad
s_{\text{ARI}}=\sqrt{\frac{(-0.013)^2+0.006^2+0.006^2}{3}}=\sqrt{\frac{0.000241}{3}}=0.009
```

In the same way, NMI has mean 0.925 and standard deviation 0.007, and FR has mean 0.891 and standard deviation 0.005.

With all 50 replications, the table below gives the mean and, in parentheses, the standard deviation. The first row uses only the first start of each replication, as if $`\text{rep}=1`$.

| Run used in each replication | ARI | NMI | FR |
| --- | --- | --- | --- |
| first start only ($`\text{rep}=1`$) | 0.854 (0.101) | 0.885 (0.073) | 0.880 (0.019) |
| smallest $`J`$ of 10 starts ($`\text{rep}=10`$) | 0.940 (0.034) | 0.947 (0.027) | 0.895 (0.007) |

Keeping the best of 10 starts raises the mean ARI from 0.85 to 0.94 and cuts its standard deviation to a third: across the 500 runs, 43% stopped above the smallest $`J`$ of their replication. The spread that remains comes from the samples themselves, mostly from the objects near the border between the two large groups at the bottom left, the only two groups that overlap. In this experiment the run with the smallest $`J`$ was also the run with the highest ARI in all 50 replications, so choosing by $`J`$ lost nothing compared with peeking at the classes. That happens when the criterion of the method suits the shape of the groups, as here, and it is not guaranteed in general (section 10.2). FR changes little, from 0.880 to 0.895, and stays well above the 0.698 of the uniform answer with $`k=5`$.

How large should $`\text{rep}`$ and $`\text{mc}`$ be? $`\text{rep}`$ is large enough when the smallest $`J`$ is reached by several starts. Here, on average 5.7 of the 10 starts reached it, and never fewer than 2. $`\text{mc}`$ controls how precise the mean is. Its standard error is $`s/\sqrt{\text{mc}}`$, so with $`s_{\text{ARI}}=0.034`$ and $`\text{mc}=50`$ the mean ARI is known to within about $`0.034/\sqrt{50}=0.005`$.

---

## 10. Comparing the memberships of FCM, GK and MFCM

### 10.1 The seven customers

There are no true classes here, so we only compare the memberships in group 1, the group of A, B and C.

| Customer | K-means | FCM | GK | MFCM |
| --- | --- | --- | --- | --- |
| A | 1 | 0.967 | 1.000 | 0.937 |
| B | 1 | 0.965 | 1.000 | 0.990 |
| C | 1 | 0.923 | 0.000 | 0.960 |
| D | 0 | 0.528 | 0.000 | 0.000 |
| E | 0 | 0.012 | 0.000 | 0.023 |
| F | 0 | 0.011 | 0.000 | 0.021 |
| G | 0 | 0.023 | 0.000 | 0.059 |

![Comparison on the customers](guide/figures/fig23_comparison_toy.png)

*Figure 31. Membership in group 1 of each customer for the four methods.*

FCM is the only method that considers D undecided. GK collapses for the reason of section 6.5: seven points are too few to estimate two shapes. MFCM is certain about everybody, including D, which it puts in group 2 with certainty because D matches prototype 2 exactly in visits.

### 10.2 Where FCM and GK do better: groups defined by shape

Figure 32 compares the three methods on two synthetic problems with two groups each. The background color is the membership in group 1 that a new object would get at that position (blue 1, gray 0.5, orange 0), and the black line is the boundary $`u_1=0.5`$.

| Data | FCM ARI / FR | GK ARI / FR | MFCM ARI / FR | FR of the uniform answer |
| --- | --- | --- | --- | --- |
| two long parallel groups | 0.00 / 0.50 | 1.00 / 0.90 | 0.67 / 0.78 | 0.50 |
| two round groups with different spreads | 0.98 / 0.88 | 0.98 / 0.86 | 0.46 / 0.70 | 0.50 |

![Membership maps](guide/figures/fig24_comparison_maps_synthetic.png)

*Figure 32. Membership maps, to scale. FCM memberships fall off in circles around each prototype, GK memberships in ellipses fitted to each group, and MFCM memberships along single variables, which draws crosses.*

On the parallel groups, the FCM circles cut the wrong way, the GK ellipses follow the rows, and MFCM gets most of each row right, except near the vertical lines through its prototypes, where the first variable matches and takes over. On the round groups, which differ in both variables together, FCM and GK agree and the crosses of MFCM hurt it.

Walking along a line through the data makes the differences concrete (Figure 33). Across the parallel groups, GK and MFCM move from the lower group to the upper one, while FCM stays above 0.75 the whole way: it does not tell the rows apart. On the line that joins the two round groups, the three curves look alike.

![Membership profiles](guide/figures/fig25_comparison_profiles.png)

*Figure 33. Membership in group 1 along a line. Left: the vertical line $`x=-3`$ crossing the parallel groups. Right: the line joining the centers of the round groups.*

### 10.3 Where MFCM does better: groups defined by one variable

MFCM performs best when the groups differ in a single variable and the other variables spread out without saying anything about the groups.

**Two thin parallel strips.** 200 objects lie near height 0 and 100 objects near height $`-0.17`$ in variable 2, and both groups spread uniformly from $`-6`$ to 6 in variable 1. Variable 1 carries no information about the groups; variable 2 carries all of it. To scale (top strip of Figure 34), the distance between the groups is tiny compared with the spread of variable 1.

| Method | ARI | FR | |
| --- | --- | --- | --- |
| FCM | -0.00 | 0.51 | below the uniform baseline, 0.55 |
| GK | -0.00 | 0.51 | below the uniform baseline |
| MFCM | 0.82 | 0.82 | finds the two groups |

![MFCM wins](guide/figures/fig26_mfcm_wins_two_rows.png)

*Figure 34. Top: the data to scale. Bottom: membership maps with the vertical axis stretched so that the strips show. FCM and GK cut into left and right; MFCM separates the strips.*

FCM fails because variable 1 dominates the Euclidean distance. GK fails for a subtler reason. With two thin strips so close together, the left and right halves of the data are ellipses with almost the same volume as the strips, and the halves give a slightly smaller criterion (with hard memberships, 93.8 for the halves against 98.1 for the strips), so GK slides toward the halves even when it starts from the true strips. MFCM gets it right because each object is very close to the prototype of its strip in variable 2, and in (M3) variable 2 takes most of the membership of each object.

![MFCM animated](guide/figures/anim_mfcm_rows.gif)

*Figure 35. MFCM on the two thin strips. Left: each object colored by its membership in group 1. Right: the participation matrix A, in which variable 2 (dark) carries 95% to 98% of both groups from the start.*

The membership of four objects at the ends of the two strips shows the difference (P1 and P2 are from the upper strip, P3 and P4 from the lower strip):

| Object | True group | FCM $`u_1`$ | GK $`u_1`$ | MFCM $`u_1`$ | $`u_{1j1}`$ | $`u_{1j2}`$ | $`u_{2j1}`$ | $`u_{2j2}`$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 $`(-5.02, -0.003)`$ | 1 | 0.937 | 0.926 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P2 $`(5.29, -0.003)`$ | 1 | 0.056 | 0.077 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| P3 $`(-4.90, -0.141)`$ | 2 | 0.942 | 0.900 | 0.067 | 0.000 | 0.067 | 0.000 | 0.933 |
| P4 $`(5.16, -0.165)`$ | 2 | 0.051 | 0.119 | 0.006 | 0.000 | 0.006 | 0.007 | 0.987 |

FCM and GK put P1 with P3 (left) and P2 with P4 (right). MFCM puts P1 with P2 and P3 with P4, and its per-variable memberships give the reason: almost all of the membership of each object comes through variable 2. The participation matrix agrees, with $`a_{12}=0.98`$ and $`a_{22}=0.95`$, and so do the votes. Without any label, MFCM reports that the two groups are defined by variable 2, which is how the data were built. Since variable 1 carries almost none of the membership, the coordinates of the prototypes in variable 1 matter little: they settle near 4.4 and 5.0 and capture a few objects there, which are the thin vertical stripes in the maps.

![Per-variable memberships of MFCM](guide/figures/fig27_mfcm_per_variable_two_rows.png)

*Figure 36. Left: maps of the four per-variable memberships $`u_{ijv}`$ (vertical axis stretched). Group 1 is recognized by variable 2 along its strip, group 2 by variable 2 along its own, and variable 1 only matters on two thin vertical lines. Right: where the membership of P1 to P4 comes from, and the participation matrix A.*

> [!TIP]
> **Try it** in [tool 8, where MFCM wins](https://bapimentel.github.io/Clustering-py/#mfcm-vence). The three methods run in your browser with the same starts. Reduce the spread of variable 1 until FCM also gets it right, or thicken the strips until nobody can separate them, and follow the ARI, the FR and the matrix A of MFCM.

**Three thin parallel strips.** The same idea with three groups of 200, 100 and 50 objects, widely spread in $`x`$ (standard deviations 2.8, 2.5 and 2.2), narrow in $`y`$ (0.05, 0.04 and 0.04) and separated only in $`y`$ (means 0, $`-0.13`$ and 0.11). On one sample, with 40 random starts:

| Method | ARI | FR |
| --- | --- | --- |
| FCM | -0.00 | 0.66 |
| GK | 0.40 | 0.72 |
| MFCM | 0.56 | 0.80 |

The uniform baseline is FR = 0.62. The participation matrix of MFCM gives variable $`y`$ between 0.93 and 0.96 of the membership of each group.

![MFCM on three strips](guide/figures/fig28_mfcm_wins_d3.png)

*Figure 37. Three thin strips (vertical axis stretched). FCM cuts along $`x`$; GK and MFCM follow $`y`$, MFCM more faithfully.*

One sample may be luck, so we repeated both experiments on 20 new samples of each kind, with 15 random starts per run, keeping the run with the smallest $`J`$. This is the Monte Carlo design of part 9, with $`\text{mc}=20`$ and $`\text{rep}=15`$. The table gives the mean and, in parentheses, the standard deviation.

| Data | FCM ARI / FR | GK ARI / FR | MFCM ARI / FR |
| --- | --- | --- | --- |
| two thin strips | 0.00 (0.00) / 0.52 (0.00) | 0.09 (0.25) / 0.54 (0.08) | 0.76 (0.05) / 0.81 (0.02) |
| three thin strips | -0.01 (0.01) / 0.66 (0.00) | 0.39 (0.09) / 0.72 (0.02) | 0.50 (0.03) / 0.79 (0.01) |

MFCM wins on both measures in both scenarios, and its results vary little from sample to sample. GK sometimes finds the two strips (hence its large standard deviation there), but usually does not.

### 10.4 What shapes the memberships of each method

| | FCM | GK | MFCM |
| --- | --- | --- | --- |
| distance | squared Euclidean (K1) | one adaptive distance per group (G3) | one squared difference per variable (M1) |
| shape of the membership maps | circles | ellipses of any orientation | crosses along single variables |
| what it learns | prototypes | prototypes and covariances | prototypes, coordinate by coordinate |
| works best when | the groups are round and of similar size | the groups are elongated or tilted, with enough data | each group is defined by one variable and the others spread out |
| what it tells the analyst | how ambiguous each object is | also the shape of each group | also which variable ties each object to its group |
| struggles with | elongated groups, unnormalized variables | small groups, many variables | groups defined by several variables together, variables with few distinct values |

---

## 11. Real data

### 11.1 Reading MFCM on the Iris flowers

Iris has four measurements of 150 flowers: sepal length and width, petal length and width, all in centimeters. Botanists know (and Figure 5 showed) that the petals separate the species well and the sepals do not. Can the memberships of MFCM say the same thing without seeing the species? We ran MFCM with $`k=3`$ on the z-scores of the four measurements, keeping the best of 50 random starts.

| Method | ARI | FR |
| --- | --- | --- |
| FCM | 0.63 | 0.76 |
| MFCM | 0.46 | 0.81 |

The uniform baseline is FR = 0.55. The two measures disagree here. The hard groups of FCM match the species better, while the more decided memberships of MFCM score higher on FR. Figure 38 shows the two summary matrices of MFCM and how the species are distributed in its groups.

![MFCM on Iris, matrices](guide/figures/fig_iris_mfcm_matrices.png)

*Figure 38. Left: the participation matrix A. Middle: the vote matrix V. Right: how many flowers of each species fall in each MFCM group.*

Group 1 gathers 44 of the 50 setosas. Its participation matrix puts most of the membership on petal width (0.48) and petal length (0.29), and its votes are highest for petal length (0.90), petal width (0.86) and sepal length (0.83), with sepal width far behind (0.23). This agrees with what is known about the plant: setosa has small petals, about 1.5 cm long against 4 to 6 cm in the other two species, and a sepal width that overlaps theirs. Group 2, with 35 versicolor and 12 virginica, is also explained by the petals, with votes of 0.85 for petal length and 0.73 for petal width.

Group 3 tells another story. Its membership flows mainly through sepal width ($`a_{32}=0.51`$), which is also its strongest vote (0.84). This group gathers flowers with similar sepal width: 37 virginica, 9 versicolor and 6 setosa. Knowing that sepal width does not separate the species, an analyst who reads A would not trust this group as a species, and would be right to doubt it. In this sense the matrix is useful even when the clustering is imperfect: it shows what the clustering is based on.

The split into weight and vote of section 7.5 explains individual flowers (Figure 39). Each bar has one block per variable. The width of the block is the weight $`w_{jv}`$, and its colors are the votes of the variable for the three groups.

![MFCM on Iris, flowers](guide/figures/fig_iris_mfcm_flowers.png)

*Figure 39. Where the membership of four flowers comes from.*

Flower 1, a setosa with a petal width of 0.2 cm, has all of its membership on petal width, because the petal width coordinate of prototype 1 sits at 0.2 cm, the most common value among setosas. Flower 51, a versicolor, belongs to group 2 through petal length and petal width, both voting for group 2 with 0.97 or more. Flower 78, also a versicolor, is the interesting case: its petals vote for group 2 (0.98 for petal length), but its sepal width of 3.0 cm almost exactly matches the sepal width coordinate of prototype 3, so that single variable takes 100% of the membership and the flower goes to group 3. Flower 101, a virginica, belongs to group 3 through petal length and sepal length.

> [!TIP]
> **Try it** in [tool 9, MFCM on the Iris flowers](https://bapimentel.github.io/Clustering-py/#iris). Click any flower to see its weight-and-vote block, or click a cell of the matrix A to highlight the flowers whose membership flows through it. The cell of group 3 with sepal width shows where the mixed group comes from.

### 11.2 Iris: two overlapping species

The 100 flowers of versicolor and virginica overlap in petal length and width. We ran the three methods with $`k=2`$, $`m=2`$ and 30 random starts. The species are used only for scoring, after matching each group with the species it agrees with most.

| Method | ARI | FR | Accuracy | Flowers with $`0.4 \lt u_1 \lt 0.6`$ |
| --- | --- | --- | --- | --- |
| FCM | 0.70 | 0.76 | 92% | 7 |
| GK | 0.40 | 0.67 | 82% | 6 |
| MFCM | 0.57 | 0.73 | 88% | 3 |

The uniform baseline is FR = 0.50. FCM fits best, because the two species form two roughly round clouds. GK stretches one group along the diagonal tail of the data, a shape that does not match the species. The participation matrix of MFCM gives petal width 0.63 to 0.65 of the membership of both groups, against 0.35 to 0.37 for petal length.

![Iris, two groups](guide/figures/fig29_iris_two_groups.png)

*Figure 40. Versicolor (circles) and virginica (triangles), to scale. The colors are the groups found by each method.*

### 11.3 Breast cancer (WDBC), 30 variables

The Wisconsin Diagnostic Breast Cancer data describe 569 patients by 30 measurements of cell nuclei (radius, texture, perimeter and others). The diagnosis, 357 benign and 212 malignant, is not given to the algorithms. The variables have very different scales, so each one is converted to a z-score. We use $`k=2`$, $`m=2`$ and 20 random starts.

| Method | ARI | FR | Accuracy | Patients with $`0.4 \lt u \lt 0.6`$ |
| --- | --- | --- | --- | --- |
| FCM | 0.68 | 0.63 | 91.4% | 59 |
| GK | 0.41 | 0.55 | 82.1% | 309 |
| MFCM | 0.04 | 0.54 | 60.5% | 40 |

The uniform baseline is FR = 0.53. FCM separates the two diagnoses well, and its 59 uncertain patients lie on the border between them (Figure 42), which are the cases an expert would want to review. GK has to estimate two $`30\times30`$ covariance matrices, with 465 numbers each, from 569 patients, and its memberships pile up around 0.5. The memberships of MFCM pile up at 0 and 1, but both piles mix the two diagnoses. Here the diagnosis depends on many variables together, the situation pointed out as a weak spot of MFCM in section 10.4.

![Memberships on WDBC](guide/figures/fig30_wdbc_memberships.png)

*Figure 41. Distribution of the membership in the "malignant type" group, colored by the real diagnosis.*

![WDBC on principal components](guide/figures/fig31_wdbc_pca_fcm.png)

*Figure 42. The 30 variables projected on two principal components, to scale. Left: real diagnosis. Right: FCM memberships, with the uncertain patients circled.*

Clustering is not diagnosis. The memberships describe how much the patients resemble each other in the measured variables. They can point to the cases that deserve a closer look, but the conclusions need the expert and other evidence (step 6).

---

## 12. From formulas to code

### 12.1 The same symbols in the text and in the code

| Text | Meaning | `methods/FCM.py`, `GK.py`, `MFCM.py` | `guide/code/clustering_basics.py` |
| --- | --- | --- | --- |
| $`\mathbf{x}_j`$ | object $`j`$ (row $`j`$ of the data) | `data[j]` | `X[j]` |
| $`n`$, $`p`$ | numbers of objects and of variables | `data.shape` (`nObj`, `nVar`) | `X.shape` |
| $`k`$ | number of groups | `len(centers)` (`nProt`, `c`) | `len(Y0)` |
| first prototypes | $`k`$ objects drawn at random | `centers`, the row indices | `Y0`, the coordinates |
| $`\mathbf{y}_i`$ | prototype of group $`i`$ | `P[i]` | `Y[i]` |
| $`m`$ | fuzzifier | `parM` | `m` |
| $`d_{ij}`$ (K1) or $`d_{\mathbf{N}_i}`$ (G3) | squared distance | `D[j, i]` | `D[j, i]` |
| $`u_{ij}`$ | membership | `U[j, i]` (MFCM: `memb[j, i]`) | `U[j, i]` |
| $`J`$ | criterion (F1, M2) | `J` | `J` |
| $`\varepsilon`$ | stopping tolerance (F4) | `0.0001` in FCM and MFCM, `tol=1e-6` in GK | `eps=1e-4` |
| $`T`$ | maximum number of iterations | `maxIteration = 100`, `max_iter=100`, `max_iteration = 100` | `max_iter=100` |
| $`t`$ | iteration counter | `count` | `t`, `iterations` |
| $`\mathbf{F}_i`$ (G1) | fuzzy covariance of group $`i`$ | `M[i]` in `GK.py` | `F[i]` |
| $`\mathbf{N}_i`$ (G2) | GK norm matrix of group $`i`$ | built inside `update_distances_mahalanobis` | `A[i]` |
| $`d_{ijv}`$ (M1) | per-variable distance | `D[v][j, i]` in `MFCM.py` | `Dv[j, i, v]` |
| $`u_{ijv}`$ (M3) | per-variable membership | `Ubefore[v][j, i]` in `MFCM.py` | `Uv[j, i, v]` |
| $`u_{ij}=\sum_v u_{ijv}`$ (M5) | MFCM membership | `memb[j, i]` (`aggregate_matrix`) | `U[j, i]` |
| $`w_{jv}`$, $`\pi_{ijv}`$ (M6) | weight and vote | | `votes(Uv)` |
| $`A=[a_{iv}]`$ (M7) | participation matrix | `compute_aij(memberships)` in `MFCM.py` | `share_matrix(Uv)` |
| $`V`$ (M8) | vote matrix | | `vote_matrix(Uv)` |
| hard labels | largest membership | `L` (starting at 1 in FCM, at 0 in GK and MFCM) | `labels` |
| FR (R2) | fuzzy Rand index | `FR_Index(U, ref)` in `metrics.py` | `fuzzy_rand(U, ref)` in `make_figures.py` |

The order of the indices is reversed between the text and the code. The text writes $`u_{ij}`$ with the group first. The code stores `U[j, i]`, with one row per object, like `data`, and one column per group. The same holds for `D`. In `MFCM.py`, the per-variable quantities are lists with one $`n\times k`$ matrix per variable, so `D[v][j, i]` is $`d_{ijv}`$. `compute_aij` returns a $`k\times p`$ array whose row $`i`$ is row $`i`$ of $`A`$.

In the code of the guide, the GK norm matrix is called `A[i]`, as in the papers; in the text it is $`\mathbf{N}_i`$, and $`A`$ is reserved for the participation matrix of MFCM.

### 12.2 The loops of the repository, with the equations

The loops below were copied from the repository. Only the comments, which name the equations of this guide, were added.

FCM, in `methods/FCM.py`:

```python
P = initializePrototypes(data, centers)        # y_i: the objects listed in `centers`
while abs(Jbefore - J) > 0.0001 and count < maxIteration:   # (F4)
    count += 1                                 # t <- t + 1
    D = updateDistances(data, P)               # (K1)  D[j, i] = d_ij
    U = updateMembership(D, parM)              # (F2)  U[j, i] = u_ij
    P = updatePrototypes(data, U, parM)        # (F3)  P[i] = y_i
    Jbefore = J
    J = updateCriterion(U, D, parM)            # (F1)  J
    Ubefore = U                                # memberships returned at the end
```

The loop runs while $`\lvert J(t)-J(t-1)\rvert\gt \varepsilon`$, with $`\varepsilon=0.0001`$, and $`t \lt T`$, where $`T=100`$ is `maxIteration`. It is the stopping rule (F4) read backwards. `updateMembership` adds $`10^{-7}`$ to each distance before dividing, which handles the objects that sit exactly on a prototype.

GK, in `methods/GK.py`, has the steps of FCM plus the covariance step:

```python
while count < max_iter:                              # T = max_iter = 100
    count += 1
    M = update_matrix_covariance(data, P, U, parM)   # (G1)  M[i] = F_i
    D = update_distances_mahalanobis(data, P, M)     # (G2) + (G3)
    U_new = update_membership(D, parM)               # (F2) with GK distances
    P = update_prototypes(data, U_new, parM)         # (F3)
    J_new = update_criterion(U_new, D, parM)         # (F1) with GK distances
    if abs(J_new - J) < tol:                         # (F4), eps = tol = 1e-6
        break
    U, J = U_new, J_new
```

Inside `update_distances_mahalanobis`, for each group `k`:

```python
matrix = (M[k] + M[k].T) / 2.0                        # F_i, exactly symmetric
epsilon = 1e-8
matrix = matrix + epsilon * np.eye(matrix.shape[0])   # small boost: F_i invertible
cov_inv = np.linalg.pinv(matrix)                      # F_i^(-1)
cov_det = np.linalg.det(matrix)                       # det(F_i)
dif = data - P[k]                                     # x_j - y_i, all objects
# (G2) + (G3) with rho_i = 1:  (x_j - y_i)^T [det(F_i)^(1/p) F_i^(-1)] (x_j - y_i)
D[:, k] = np.einsum('ij,jk,ik->i', dif, cov_inv, dif) * (cov_det ** (1 / nVar))
```

MFCM, in `methods/MFCM.py`:

```python
while Jbefore - J > 0.0001 and count < max_iteration:   # (F4)
    count += 1
    D = update_distances(data, P)              # (M1)  D[v][j, i] = d_ijv
    U = update_membership(D, parM)             # (M3)  U[v][j, i] = u_ijv
    P = update_prototypes(data, U, parM)       # (M4)  P[i, v] = y_iv
    Jbefore = J
    J = update_criterion(U, D, parM)           # (M2)
    Ubefore = U

M = np.ones((len(centers), data.shape[1]))     # the same weight for every variable
memb = aggregate_matrix(Ubefore, M)            # (M5)  memb[j, i] = u_ij
```

`update_membership` returns one $`n\times k`$ matrix per variable, and for each object the $`k\cdot p`$ values add up to 1, as (M2) requires. Since $`J`$ never increases, the MFCM loop does not need the absolute value used in FCM. The same file has `compute_aij(Ubefore)`, the participation matrix $`A`$ of (M7). Passing it to `aggregate_matrix` instead of the matrix of ones gives a version of (M5) in which the memberships of each variable are weighted by their participation.

### 12.3 Running the examples

At the root of the repository, the seven customers reproduce the tables of sections 5.3 and 7.4:

```python
import numpy as np
from methods.FCM import FCM
from methods.MFCM import MFCM

X = np.array([[1, 2], [2, 1], [3, 3], [4, 4], [6, 5], [7, 5], [7, 6]], dtype=float)  # customers A..G
centers = [0, 2]            # first prototypes: customers A and C (row indices)

J, L, U, count, _ = FCM(X, centers, parM=2.0)
print(count, round(J, 4))   # 10 8.9915            -> section 5.3
print(U.round(3))           # rows A..G, columns: groups 1 and 2

J, L, memb, count, _ = MFCM(X, centers, parM=2.0)
print(count, round(J, 4))   # 16 0.987            -> section 7.4
print(memb.round(3))        # u_ij, the sum of u_ijv over the variables
```

`methods/MFCM.py` returns only the summed memberships. To see $`u_{ijv}`$, the weights and votes, the matrices $`A`$ and $`V`$ and the history of each iteration, use the implementations written for this guide:

```python
import sys; sys.path.insert(0, "guide/code")
from clustering_basics import mfcm, votes, share_matrix, vote_matrix
res = mfcm(X, X[[0, 2]], m=2.0)
print(res["Uv"].round(3))                 # Uv[j, i, v] = u_ijv, the table of section 7.4
print(share_matrix(res["Uv"]).round(2))   # A, section 7.6
w, pi = votes(res["Uv"])                  # weights and votes, section 7.5
```

To rebuild the figures, the animations and `guide/numbers.md` (the scripts need numpy, scipy, matplotlib and Pillow, all in `requirements.txt`, and read `datasets/iris.txt` and `datasets/wdbc.data`):

```
python guide/code/make_figures.py                      # add --skip-replication to skip the replication study, which is slow
python guide/code/make_animations.py
```

To build a PDF of the guide that looks like GitHub, install the `markdown` package (`pip install markdown`), have Edge or Chrome installed and run `python guide/code/build_pdf.py`; the file is written to `guide/clustering_guide.pdf`.

The interactive tools are in `docs/index.html`, a single page in HTML and JavaScript, with no external libraries. It reimplements K-means, FCM, GK and MFCM in a few lines each, with the same formulas as this guide, and embeds the MFCM result on Iris computed by `clustering_basics.py`. To use it offline, just open the file in your browser.

### 12.4 Exercises

<details>
<summary>1. K-means from another start</summary>

Run K-means on the seven customers starting from $`\mathbf{y}_1=B=(2,1)`$ and $`\mathbf{y}_2=E=(6,5)`$. How many iterations does it take, which groups does it find and what is $`J`$?

Answer: the first assignment already gives $`\lbrace A,B,C\rbrace`$ and $`\lbrace D,E,F,G\rbrace`$ (D: 13 against 5). The prototypes become $`(2,2)`$ and $`(6,5)`$ with $`J=12`$, and the second iteration changes nothing. It stops after 2 iterations with the result of section 3.5. Check it in tool 2 by choosing B and E as the start.

</details>

<details>
<summary>2. Memberships with m = 2 and m = 3</summary>

With the final K-means prototypes, $`(2,2)`$ and $`(6,5)`$, compute the memberships of C and D in group 1 for $`m=2`$ and $`m=3`$.

Answer: C has $`d_1=2`$, $`d_2=13`$ and D has $`d_1=8`$, $`d_2=5`$. With $`m=2`$, $`u_{1C}=13/15=0.867`$ and $`u_{1D}=5/13=0.385`$. With $`m=3`$ the exponent is $`1/2`$, so $`u_{1C}=1/(1+\sqrt{2/13})=0.718`$ and $`u_{1D}=1/(1+\sqrt{8/5})=0.442`$. A larger $`m`$ pulls everything toward 0.5. Check it in tool 3 by putting the diamond on C or on D.

</details>

<details>
<summary>3. One MFCM membership by hand</summary>

With the start of section 7.3, compute the four per-variable memberships of customer E $`=(6,5)`$, then its weights and votes.

Answer: the distances are 25, 9, 9 and 4, the inverses 0.04, 0.111, 0.111 and 0.25 (total 0.512), so the memberships are 0.078, 0.217, 0.217 and 0.488, with $`u_{1E}=0.295`$ and $`u_{2E}=0.705`$. The weights are $`0.078+0.217=0.295`$ for visits and $`0.217+0.488=0.705`$ for spending. Visits vote $`9/34=0.265`$ for group 1, and spending votes $`4/13=0.308`$ for group 1.

</details>

<details>
<summary>4. FR of a correct but hesitant clustering</summary>

Two objects of class 1 have memberships $`(0.8, 0.2)`$, and one object of class 2 has $`(0.2, 0.8)`$. Compute FR.

Answer: the first pair has distance 0 and disagreement 0. Each pair with the third object has $`\lVert\cdot\rVert^2=0.6^2+0.6^2=0.72`$, so $`E=1-0.36=0.64`$ and the disagreement is 0.64. $`FR=1-(0+0.64+0.64)/3=0.573`$. Every hard label is right, but the memberships are far from crisp. This is the "correct but hesitant" example of tool 7.

</details>

---

## Summary table

| | K-means | FCM | GK | MFCM |
| --- | --- | --- | --- | --- |
| membership | $`u_{ij}\in\lbrace 0,1\rbrace`$ | $`u_{ij}\in[0,1]`$ | $`u_{ij}\in[0,1]`$ | $`u_{ijv}\in[0,1]`$, $`u_{ij}=\sum_v u_{ijv}`$ |
| rule | one group per object | $`\sum_i u_{ij}=1`$ | $`\sum_i u_{ij}=1`$ | $`\sum_i\sum_v u_{ijv}=1`$ |
| distance | squared Euclidean (K1) | squared Euclidean (K1) | adaptive (G1 to G3) | per variable (M1) |
| membership update | nearest prototype (K2) | (F2) | (F2) with (G3) | (M3) |
| prototype update | mean (K3) | weighted mean (F3) | weighted mean (F3) | per variable (M4) |
| criterion | (K4) | (F1) | (F1) with (G3) | (M2) |
| stops when | no object changes group | $`\lvert J(t)-J(t-1)\rvert\lt \varepsilon`$ or $`t=T`$ | same | same |
| suits groups that are | round, of similar size | round, of similar size | elongated, of any orientation | defined by single variables |
| extra information | none | how ambiguous each object is | the shape of each group | weights, votes, matrices $`A`$ and $`V`$ |
| code | `methods/KMeans.py` | `methods/FCM.py` | `methods/GK.py` | `methods/MFCM.py` |
| interactive tool | [2](https://bapimentel.github.io/Clustering-py/#kmeans) | [3](https://bapimentel.github.io/Clustering-py/#fuzzy), [4](https://bapimentel.github.io/Clustering-py/#fcm) | [5](https://bapimentel.github.io/Clustering-py/#gk) | [6](https://bapimentel.github.io/Clustering-py/#mfcm), [8](https://bapimentel.github.io/Clustering-py/#mfcm-vence), [9](https://bapimentel.github.io/Clustering-py/#iris) |

---

## Guide references

- Pimentel, B. A. *Ciência de Dados: Aprendizado Não-supervisionado* (Data Science: Unsupervised Learning, lecture slides). Source of the six-step process, the normalization example, the illustration of groups with equal or different variability, and the notation and algorithm of K-means.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281-297.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129-137.
- Dunn, J. C. (1973). A fuzzy relative of the ISODATA process and its use in detecting compact well-separated clusters. *Journal of Cybernetics*, 3(3), 32-57.
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum Press.
- Bezdek, J. C., Ehrlich, R., and Full, W. (1984). FCM: The fuzzy c-means clustering algorithm. *Computers & Geosciences*, 10(2-3), 191-203.
- Gustafson, D. E., and Kessel, W. C. (1979). Fuzzy clustering with a fuzzy covariance matrix. *Proceedings of the IEEE Conference on Decision and Control*, 761-766.
- Babuška, R., van der Veen, P. J., and Kaymak, U. (2002). Improved covariance estimation for Gustafson-Kessel clustering. *Proceedings of the IEEE International Conference on Fuzzy Systems*, 1081-1085.
- Pimentel, B. A., and de Souza, R. M. C. R. (2013). A multivariate fuzzy c-means method. *Applied Soft Computing*, 13(4), 1592-1607.
- Rand, W. M. (1971). Objective criteria for the evaluation of clustering methods. *Journal of the American Statistical Association*, 66(336), 846-850.
- Hubert, L., and Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193-218.
- Strehl, A., and Ghosh, J. (2002). Cluster ensembles: a knowledge reuse framework for combining multiple partitions. *Journal of Machine Learning Research*, 3, 583-617.
- Vinh, N. X., Epps, J., and Bailey, J. (2010). Information theoretic measures for clusterings comparison: variants, properties, normalization and correction for chance. *Journal of Machine Learning Research*, 11, 2837-2854.
- Hüllermeier, E., Rifqi, M., Henzgen, S., and Senge, R. (2012). Comparing fuzzy partitions: a generalization of the Rand index and related measures. *IEEE Transactions on Fuzzy Systems*, 20(3), 546-556.
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179-188.
- Street, W. N., Wolberg, W. H., and Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging*, 1905, 861-870.
