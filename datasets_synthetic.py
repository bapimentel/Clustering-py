"""Datasets of the synthetic (Monte Carlo) experiments, loaded by id with selectDataset(id).

selectDataset(id, temPCA=False) returns the list [X, ref, nClusters, name], where
    X          data matrix (n_objects, n_variables)
    ref        reference class of each object
    nClusters  number of clusters to look for
    name       description of the dataset
Dataset 23 adds a fifth item with the generating parameters as text.

IDs
    1       Automobile (not available)
    4-22    small real datasets read from the files in datasets/, kept so that the results
            already stored in results/<id>/ can be reproduced; temPCA=True projects them onto
            two principal components. The real-data experiments use datasets_real.py instead.
    23-46   synthetic datasets. A new sample is drawn at every call, from NumPy's global
            random generator (seed it to repeat a sample):
            23-25  Gaussian classes in linear and exponential arrangements
            27-38  Beta, arcsine, Gumbel and Gaussian mixtures, in 2-D and 3-D
            39-42  three vertical groups with correlated variables (standardized)
            43-46  the same model without standardization
            47-50  scenarios S1-S4 of the RMFCM study (two diagonal Gaussian groups);
                   they add a fifth item with the population centers
    26      AT&T faces (returns only [data, name])
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from PIL import Image
from scipy.stats import arcsine
from scipy.stats import gumbel_r
from sklearn.decomposition import PCA


SCRIPT_DIR = Path(__file__).resolve().parent

scaler = StandardScaler()

# Datasets of the LFSC paper (2007)

def selectDataset(id, temPCA=False):
    if id == 1:
        # Automobile: there is no file for this dataset.
        raise ValueError('Dataset 1 (Automobile) is not available.')
    elif id == 4:
        # Heart Statlog
        path = SCRIPT_DIR / "datasets" / "heart-statlog.dat"
        dataset = pd.read_csv(path, sep=" ", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,-1].tolist()]

        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        # PCA to 2 dimensions
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        # t-SNE to 2 dimensions (needs: from sklearn.manifold import TSNE)
        # tsne = TSNE(n_components=2, random_state=42)
        # dataset_unlabeled = tsne.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Heart Statlog Dataset"]
    elif id == 6:
        # Ionosphere
        path = SCRIPT_DIR / "datasets" / "ionosphere.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'g' else 1 for x in dataset.iloc[:,-1].tolist()]

        columns = dataset.columns[[-1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)        # normalization breaks this dataset

        # print(dataset_unlabeled)

        # PCA to 2 dimensions
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        # t-SNE to 2 dimensions (needs: from sklearn.manifold import TSNE)
        # tsne = TSNE(n_components=2, random_state=42)
        # dataset_unlabeled = tsne.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Ionosphere Dataset"]
    elif id == 7:
        # Liver Disorders
        path = SCRIPT_DIR / "datasets" / "liver-disorders.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,-1].tolist()]    # Ref?

        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        # PCA to 2 dimensions
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Liver Disorders Dataset"]
    elif id == 9:
        # Lymphography
        path = SCRIPT_DIR / "datasets" / "lymphography.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,0].tolist()]

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 4

        # dataset_unlabeled = normalize(dataset_unlabeled)

        # PCA to 2 dimensions
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Lymphography Dataset"]
    elif id == 10:
        # Monk's Problem
        path = SCRIPT_DIR / "datasets" / "monks-1.data"
        dataset = pd.read_csv(path, sep=" ", header=None)
        dataset_ref = dataset.iloc[:,0].tolist()

        columns = dataset.columns[[0, -1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Monks Problem Dataset"]
    elif id == 11:
        # Sonar
        path = SCRIPT_DIR / "datasets" / "sonar.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'R' else 1 for x in dataset.iloc[:,-1].tolist()]

        columns = [dataset.columns[-1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Sonar Dataset"]
    elif id == 13:
        # WDBC
        path = SCRIPT_DIR / "datasets" / "wdbc.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'M' else 1 for x in dataset.iloc[:,1].tolist()]

        columns = dataset.columns[[0, 1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Breast Cancer Wisconsin (Diagnostic) Dataset"]
    elif id == 14:
        # Wine

        path = SCRIPT_DIR / "datasets" / "wine.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:,0].tolist()

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Wine Dataset"]
    elif id == 15:
        # Zoo
        path = SCRIPT_DIR / "datasets" / "zoo.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,-1].tolist()]

        columns = dataset.columns[[0, -1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 7

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            print(len(dataset_unlabeled[0]))
            pca = PCA(n_components=len(dataset_unlabeled[0]))
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Zoo Dataset"]
    elif id == 16:
        # Iris

        path = SCRIPT_DIR / "datasets" / "iris.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Iris Dataset"]

    elif id == 17:
        # Glass

        path = SCRIPT_DIR / "datasets" / "glass.txt"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = dataset.iloc[:,-1].tolist()

        columns = [dataset.columns[0], dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 6

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Glass Dataset"]
    elif id == 18:
        # KC2

        dataset = pd.read_csv(SCRIPT_DIR / "datasets" / "kc2.txt", sep=",", header=None)
        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "KC2 Dataset"]
    elif id == 19:
        # Balance

        dataset = pd.read_csv(SCRIPT_DIR / "datasets" / "balance.txt", sep=",", header=None)
        dataset_ref = dataset.iloc[:,0].tolist()

        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 3

        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Balance Dataset"]
    elif id == 20:
        # Scene | OPENML: ID 312 | 300 features
        path = SCRIPT_DIR / "datasets" / "scene.arff"
        data = arff.loadarff(path)

        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:,-1].astype(int)
        dataset = dataset.drop(dataset.columns[294:299], axis=1)

        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Scene Dataset"]
    elif id == 21:
        # Madelon | OPENML: ID 1485 | 500 features
        path = SCRIPT_DIR / "datasets" / "madelon.arff"
        data = arff.loadarff(path)
        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:,-1].astype(int)

        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Madelon Dataset"]
    elif id == 22:
        # Hiva Agnostic | OPENML: ID 1039 | 1000 features
        path = SCRIPT_DIR / "datasets" / "hiva_agnostic.arff"
        data = arff.loadarff(path)
        dataset = pd.DataFrame(data[0])
        dataset[dataset.columns[-1]] = dataset.iloc[:,-1].astype(int)

        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        # dataset_unlabeled = normalize(dataset_unlabeled)

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Hiva Agnostic Dataset"]
    elif id == 22:
        # Musk (Version 1) | UCI Machine Learning Repository | 165 features
        # Never reached: id 22 is Hiva Agnostic (branch above). Give it a free id to use it.
        path = SCRIPT_DIR / "datasets" / "musk1.data"
        dataset = pd.read_csv(path, header=None)
        dataset = dataset.drop(dataset.columns[[0, 1, -1]], axis=1)

        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        # dataset_unlabeled = normalize(dataset_unlabeled)

        # print("Selected dataset: Musk (Version 1)\n")

        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Musk (Version 1) Dataset"]
    elif id == 23:
        n = 210
        nClusters = 3

        mu = np.array([
        [0, 0],
        [20, 5],
        [40, 10]])

        sigma = np.array([
        [70, 1],
        [70, 1],
        [70, 1]])

        sigma = [np.diag(sigma[i]) for i in range(3)]

        X_class1 = np.random.multivariate_normal(mu[0], sigma[0], size=int(n/nClusters))
        X_class2 = np.random.multivariate_normal(mu[1], sigma[1], size=int(n/nClusters))
        X_class3 = np.random.multivariate_normal(mu[2], sigma[2], size=int(n/nClusters))

        X = np.vstack((X_class1, X_class2, X_class3))

        y_class1 = np.ones(int(n/3)) * 0
        y_class2 = np.ones(int(n/3)) * 1
        y_class3 = np.ones(int(n/3)) * 2
        y = np.hstack((y_class1, y_class2, y_class3))

        synthetic = X
        data_ref = y

#         synthetic = scaler.fit_transform(synthetic)

        mu_str = repr(mu).replace('array', 'np.array')
        sigma_str = repr(sigma).replace('array', 'np.array')

        parameters_str = f"mu = {mu_str}\n\nsigma = {sigma_str}"

        return [synthetic, data_ref, nClusters, "Spherical Gaussian Distribution - 3 Classes", parameters_str]
    elif id == 24:
        n = 210                # synthetic dataset: linear relation
        nClusters = 3

        mu = np.array([
            [0, 0, 0],
            [0, 20, 0],
            [0, 40, 0]
        ])
        sigma = np.array([
            [5, 5, 5],
            [5, 5, 5],
            [5, 5, 5]
        ])
        sigma = [np.diag(sigma[i]) for i in range(3)]

        X_linear = np.random.multivariate_normal(mu[0], sigma[0], size=int(n/nClusters))
        y_linear = np.repeat(0, int(n/nClusters))
        for i in range(1, nClusters):
            X_linear = np.vstack((X_linear, np.random.multivariate_normal(mu[i], sigma[i], size=int(n/nClusters))))
            y_linear = np.hstack((y_linear, np.repeat(i, int(n/nClusters))))

        synthetic = X_linear
        data_ref_ = y_linear

        synthetic = scaler.fit_transform(synthetic)

        mu_str = repr(mu).replace('array', 'np.array')
        sigma_str = repr(sigma).replace('array', 'np.array')

        parameters_str = f"mu = {mu_str}\n\nsigma = {sigma_str}"

        return [synthetic, data_ref_, nClusters, "Linear relation", parameters_str]
    elif id == 25:
        n = 200
        n_classes = 3

        mu1 = np.array([0, 0])
        mu2 = np.array([30, 0])
        mu3 = np.array([10, 25])

        coef = 0.5
        base = 2

        X_class1 = mu1 + coef * np.random.rand(n // n_classes, 2)
        X_class2 = mu2 + coef * (base**np.random.rand(n // n_classes, 1)) * np.random.rand(n // n_classes, 2)
        X_class3 = mu3 + coef * (base**np.random.rand(n // n_classes, 1)) * np.random.rand(n // n_classes, 2)

        synthetic = np.vstack((X_class1, X_class2, X_class3))
        synthetic = scaler.fit_transform(synthetic)

        print(synthetic)

        data_ref = np.concatenate((np.repeat(1, n // n_classes), np.repeat(2, n // n_classes), np.repeat(3, n // n_classes)))

        return [synthetic, data_ref, n_classes, "Exponential relation"]
    elif id == 26:
        # AT&T - image dataset (returns only the data and the name)
        image_folder = SCRIPT_DIR / "datasets" / "att-faces"
        images_per_subject = 10
        num_subjects = 40

        def load_images(image_folder):
            data = []
            for subject in range(1, num_subjects + 1):
                subject_folder = os.path.join(image_folder, f"s{subject}")
                for img_num in range(1, images_per_subject + 1):
                    img_path = os.path.join(subject_folder, f"{img_num}.pgm")
                    img = Image.open(img_path).convert("L")
                    img_array = np.array(img).flatten()  # flatten into a one-dimensional vector
                    data.append(img_array)
            return np.array(data)

        dataset = load_images(image_folder)

        return [dataset, "AT&T Faces Dataset"]
    elif id == 27:  # Beta + Normal
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        x1 = np.random.beta(0.2, 0.2, n1)
        y1 = np.random.normal(0, 0.03, n1)

        x2 = 0.15 + np.random.beta(0.2, 0.2, n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)

        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.5 + np.random.beta(2, 7, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Beta + Normal"]

    elif id == 28:  # Normal only
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        # Class 1: x ~ N(0.5, 0.25), y ~ N(0, 0.03)
        x1 = np.random.normal(0.5, 0.25, n1)
        y1 = np.random.normal(0, 0.03, n1)

        # Class 2: x ~ N(0.65, 0.25), y ~ N(-0.15, 0.03)
        x2 = np.random.normal(0.65, 0.25, n2)
        y2 = np.random.normal(-0.15, 0.03, n2)

        # Class 3: x ~ N(0.85, 0.05), y ~ N(-0.2, 0.13)
        x3 = np.random.normal(0.85, 0.05, n3)
        y3 = np.random.normal(-0.2, 0.13, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "3 normal ellipses"]
    elif id == 29: # Arcsine + Normal
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class, with the arcsine distribution
        x1 = arcsine.rvs(size=n1)  # Arcsine(0,1)
        y1 = np.random.normal(0, 0.03, n1)

        x2 = 0.15 + arcsine.rvs(size=n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)

        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.7 + arcsine.rvs(size=n3)  # arcsine in place of the Beta(2,7) of dataset 27

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Arcsine + Normal"]
    elif id == 30:  # Gaussian mixture
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        # Class 1: x is a mixture of N(0.2, 0.08) and N(0.8, 0.1); y ~ N(0, 0.03)
        x1 = list(np.random.normal(0.2, 0.08, n1//2)) + list(np.random.normal(0.8, 0.1, n1//2))
        y1 = np.random.normal(0, 0.03, n1)

        # Class 2: x is a mixture of N(0.35, 0.08) and N(0.95, 0.1); y ~ N(-0.15, 0.03)
        x2 = list(np.random.normal(0.35, 0.08, n2//2)) + list(np.random.normal(0.95, 0.1, n2//2))
        y2 = np.random.normal(-0.15, 0.03, n2)

        # Class 3: x ~ N(0.85, 0.05); y is a mixture of N(-0.6, 0.1) and N(-0.1, 0.1)
        x3 = np.random.normal(0.85, 0.05, n3)
        y3 = list(np.random.normal(-0.6, 0.1, n3//2)) + list(np.random.normal(-0.1, 0.1, n3//2))

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Gaussian mixture"]

    elif id == 31:  # Gaussian mixture (3D)
        # Number of points per class
        n1, n2, n3, n4 = 100, 100, 100, 100
        n = n1 + n2 + n3 + n4
        nClusters = 4

        # Data of each class
        x1 = np.random.normal(0.2, 0.02, n1)
        y1 = list(np.random.normal(-0.5, 0.12, n1//2)) + list(np.random.normal(0.1, 0.12, n1//2))
        z1 = list(np.random.normal(-0.5, 0.12, n1//2)) + list(np.random.normal(0.1, 0.12, n1//2))

        x2 = np.random.normal(0.35, 0.02, n2)
        y2 = list(np.random.normal(-0.5, 0.12, n2//2)) + list(np.random.normal(0.1, 0.12, n2//2))
        z2 = list(np.random.normal(-0.5, 0.12, n2//2)) + list(np.random.normal(0.1, 0.12, n2//2))

        x3 = list(np.random.normal(-0.3, 0.08, n3//2)) + list(np.random.normal(0.3, 0.1, n3//2))
        y3 = np.random.normal(0, 0.03, n3)
        z3 = np.random.normal(0, 0.03, n3)

        x4 = list(np.random.normal(-0.15, 0.08, n4//2)) + list(np.random.normal(0.45, 0.12, n4//2))
        y4 = np.random.normal(-0.1, 0.03, n4)
        z4 = np.random.normal(-0.1, 0.03, n4)


        # Stack the classes
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))
        class4 = np.column_stack((x4, y4, z4))

        synthetic = np.vstack((class1, class2, class3, class4))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2),  # class 2
            np.full(n4, 3)   # class 3
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Gaussian mixture (3D)"]
    elif id == 32:  # Normal only
        # Number of points per class
        n1, n2, n3 = 150, 100, 50
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        # Class 1: x ~ N(0, 0.22), y ~ N(0, 0.22)
        x1 = np.random.normal(0, 0.22, n1)
        y1 = np.random.normal(0, 0.22, n1)

        # Class 2: x ~ N(0.5, 0.16), y ~ N(0.5, 0.16)
        x2 = np.random.normal(0.5, 0.16, n2)
        y2 = np.random.normal(0.5, 0.16, n2)

        # Class 3: x ~ N(-0.25, 0.09), y ~ N(0.4, 0.09)
        x3 = np.random.normal(-0.25, 0.09, n3)
        y3 = np.random.normal(0.4, 0.09, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "3 normal spheres"]


    elif id == 33:
        # Draw x from a mixture of two Gumbel distributions
        def generate_mixed_gumbel(n, loc1, scale1, loc2, scale2, mix_ratio=0.5):
            """
            Draw x from a mixture of two Gumbel distributions.

            Parameters:
                n: number of values to draw.
                loc1, scale1: parameters of the first Gumbel distribution.
                loc2, scale2: parameters of the second Gumbel distribution.
                mix_ratio: share of the first distribution (0.5 means 50% of each).

            Returns:
                The values drawn from the mixture of the two distributions.
            """
            # Values from the first Gumbel distribution
            n1 = int(n * mix_ratio)
            x1 = gumbel_r.rvs(loc=loc1, scale=scale1, size=n1)

            # Values from the second Gumbel distribution
            n2 = n - n1
            x2 = gumbel_r.rvs(loc=loc2, scale=scale2, size=n2)

            # Combine the values
            x = np.concatenate([x1, x2])
            np.random.shuffle(x)  # shuffle to mix the two distributions
            return x

        # Parameters of the Gumbel distributions of each class
        # Class 1: two Gumbel distributions
        loc1_1, scale1_1 = 10.0, 1.8  # first Gumbel distribution
        loc1_2, scale1_2 = 25.0, 2.2  # second Gumbel distribution

        # Class 2: two Gumbel distributions
        loc2_1, scale2_1 = 12.0, 1.0  # first Gumbel distribution
        loc2_2, scale2_2 = 18.0, 1.5  # second Gumbel distribution

        # Class 3: two Gumbel distributions
        loc3_1, scale3_1 = 8.0, 1.7   # first Gumbel distribution
        loc3_2, scale3_2 = 20.0, 2.5  # second Gumbel distribution

        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        nClusters = 3

        # x1, x2, x3 from mixtures of two Gumbel distributions
        x1 = generate_mixed_gumbel(n1, loc1_1, scale1_1, loc1_2, scale1_2, mix_ratio=0.4)
        x2 = generate_mixed_gumbel(n2, loc2_1, scale2_1, loc2_2, scale2_2, mix_ratio=0.6)
        x3 = generate_mixed_gumbel(n3, loc3_1, scale3_1, loc3_2, scale3_2, mix_ratio=0.5)

        # y1, y2, y3 normal, as in the original example
        y1 = np.random.normal(0.2, 1, n1)
        y2 = np.random.normal(0.2, 0.2, n2)
        y3 = np.random.normal(1, 0.1, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Each class with two Gumbel distributions for X and a normal for Y"]

    elif id == 34:
        # Draw x from a mixture of two Gumbel distributions
        def generate_mixed_gumbel(n, loc1, scale1, loc2, scale2, mix_ratio=0.5):
            """
            Draw x from a mixture of two Gumbel distributions.

            Parameters:
                n: number of values to draw.
                loc1, scale1: parameters of the first Gumbel distribution.
                loc2, scale2: parameters of the second Gumbel distribution.
                mix_ratio: share of the first distribution (0.5 means 50% of each).

            Returns:
                The values drawn from the mixture of the two distributions.
            """
            # Values from the first Gumbel distribution
            n1 = int(n * mix_ratio)
            x1 = gumbel_r.rvs(loc=loc1, scale=scale1, size=n1)

            # Values from the second Gumbel distribution
            n2 = n - n1
            x2 = gumbel_r.rvs(loc=loc2, scale=scale2, size=n2)

            # Combine the values
            x = np.concatenate([x1, x2])
            np.random.shuffle(x)  # shuffle to mix the two distributions
            return x

        # Parameters of the Gumbel distributions of each class
        # Class 1: two Gumbel distributions
        loc1_1, scale1_1 = 10.0, 1.8  # first Gumbel distribution
        loc1_2, scale1_2 = 25.0, 2.2  # second Gumbel distribution

        # Class 2: two Gumbel distributions
        loc2_1, scale2_1 = 12.0, 2.0  # first Gumbel distribution
        loc2_2, scale2_2 = 28.0, 1.5  # second Gumbel distribution

        # Class 3: two Gumbel distributions
        loc3_1, scale3_1 = -8.0, 2.7   # first Gumbel distribution
        loc3_2, scale3_2 = 10.0, 2.5  # second Gumbel distribution

        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        nClusters = 3

        # x1, x2 from mixtures of two Gumbel distributions; x3 normal
        x1 = generate_mixed_gumbel(n1, loc1_1, scale1_1, loc1_2, scale1_2, mix_ratio=0.5)
        x2 = generate_mixed_gumbel(n2, loc2_1, scale2_1, loc2_2, scale2_2, mix_ratio=0.6)
        x3 = np.random.normal(25, 1, n1)

        # y1, y2 normal; y3 from a mixture of two Gumbel distributions
        y1 = np.random.normal(8, 1, n1)
        y2 = np.random.normal(0, 1, n2)
        y3 = generate_mixed_gumbel(n3, loc3_1, scale3_1, loc3_2, scale3_2, mix_ratio=0.4)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Each class with two Gumbel distributions for X and a normal for Y"]

    elif id == 35:  # Beta + Normal (3D)
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        x1 = np.random.beta(0.2, 0.2, n1)
        y1 = np.random.normal(0, 0.03, n1)
        z1 = np.random.beta(0.2, 0.2, n1)

        x2 = 0.15 + np.random.beta(0.2, 0.2, n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)
        z2 = 0.0 + np.random.beta(0.2, 0.2, n2)

        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.6 + np.random.beta(2, 7, n3)
        z3 = 0.5 + np.random.normal(0, 0.35, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "Beta + Normal (3D)"]

    elif id == 36:  # 3 normal ellipses (3D)
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        # Class 1: x ~ N(0, 1.5), y ~ N(0, 0.04), z ~ N(0, 1.5)
        x1 = np.random.normal(0, 1.5, n1)
        y1 = np.random.normal(0, 0.04, n1)
        z1 = np.random.normal(0, 1.5, n1)

        # Class 2: x ~ N(0.2, 1.5), y ~ N(-0.1, 0.04), z ~ N(0.2, 1.5)
        x2 = np.random.normal(0.2, 1.5, n2)
        y2 = np.random.normal(-0.1, 0.04, n2)
        z2 = np.random.normal(0.2, 1.5, n2)

        # Class 3: x ~ N(-0.2, 1.5), y ~ N(0.1, 0.04), z ~ N(-0.2, 1.5)
        x3 = np.random.normal(-0.2, 1.5, n3)
        y3 = np.random.normal(0.1, 0.04, n3)
        z3 = np.random.normal(-0.2, 1.5, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "3 normal ellipses (3D)"]
    elif id == 37:  # 3 normal spheres (3D)
        # Number of points per class
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class (standard deviation 0.18 in every variable)
        # Class 1: mean (0, 0, 0)
        x1 = np.random.normal(0, 0.18, n1)
        y1 = np.random.normal(0, 0.18, n1)
        z1 = np.random.normal(0, 0.18, n1)

        # Class 2: mean (0.2, -0.2, -0.2)
        x2 = np.random.normal(0.2, 0.18, n2)
        y2 = np.random.normal(-0.2, 0.18, n2)
        z2 = np.random.normal(-0.2, 0.18, n2)

        # Class 3: mean (-0.2, 0.2, 0.2)
        x3 = np.random.normal(-0.2, 0.18, n3)
        y3 = np.random.normal(0.2, 0.18, n3)
        z3 = np.random.normal(0.2, 0.18, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "3 normal spheres (3D)"]

    elif id == 38:  # 3 normal ellipses
        # Number of points per class
        n1, n2, n3 = 200, 100, 50
        n = n1 + n2 + n3
        nClusters = 3

        # Data of each class
        # Class 1: x ~ N(0, 2.8), y ~ N(0, 0.05)
        x1 = np.random.normal(0, 2.8, n1)
        y1 = np.random.normal(0, 0.05, n1)

        # Class 2: x ~ N(0.3, 2.5), y ~ N(-0.13, 0.04)
        x2 = np.random.normal(0.3, 2.5, n2)
        y2 = np.random.normal(-0.13, 0.04, n2)

        # Class 3: x ~ N(-0.3, 2.2), y ~ N(0.11, 0.04)
        x3 = np.random.normal(-0.3, 2.2, n3)
        y3 = np.random.normal(0.11, 0.04, n3)

        # Stack the classes
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))

        synthetic = np.vstack((class1, class2, class3))

        # Reference classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # class 0
            np.full(n2, 1),  # class 1
            np.full(n3, 2)   # class 2
        ])

        # Return the main values
        return [synthetic, data_ref, nClusters, "3 normal ellipses (2D)"]

    elif id == 39:  # Correlation: ellipses with different volumes and correlations
        nClusters = 3
        n1 = 100
        n2 = 100
        n3 = 100
        n = n1+n2+n3

        # Parameters of the scenario
        delta = 4
        rho = 0.95
        scales = (0.5, 5.0, 50.0)
        #seed = 7
        #np.random.seed(seed)

        # Vertical means
        means = [0, 1*delta, 2*delta]

        # Base correlation matrix
        base = np.array([[1.0, rho],
                         [rho, 1.0]])

        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])

        # Scaled covariances
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base_neg

        # Draw the clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)

        synthetic = np.vstack((X1, X2, X3))

        # Reference labels
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Standardization
        synthetic = StandardScaler().fit_transform(synthetic)

        return [synthetic, data_ref, nClusters, "3 unbalanced vertical groups (GK loses)"]

    elif id == 40:  # Correlation: ellipses with different volumes and the same correlation
        nClusters = 3
        n1 = 100
        n2 = 100
        n3 = 150
        n = n1+n2+n3

        # Parameters of the scenario
        delta = 4
        rho = 0.50
        scales = (0.5, 5.0, 50.0)
        #seed = 7
        #np.random.seed(seed)

        # Vertical means
        means = [0, delta, 2*delta]

        # Base correlation matrix
        base = np.array([[1.0, rho],
                         [rho, 1.0]])

        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])

        # Scaled covariances
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base_neg

        # Draw the clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)

        synthetic = np.vstack((X1, X2, X3))

        # Reference labels
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Standardization
        synthetic = StandardScaler().fit_transform(synthetic)

        return [synthetic, data_ref, nClusters, "3 unbalanced vertical groups (GK loses)"]

    elif id == 41:  # Asymmetric
        nClusters = 3
        n = 300  # total number of points
        n1 = n // 3
        n2 = n // 3
        n3 = n - n1 - n2

        # Parameters of the scenario
        delta = 1
        rho = 0.95
        scales = (1, 1, 1)
        #seed = 7
        #np.random.seed(seed)

        # Vertical means
        means = [0, delta, 2*delta]

        # Base correlation matrix
        base = np.array([[1.0, rho],
                         [rho, 1.0]])

        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])

        # Scaled covariances
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base

        # Draw the clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)

        synthetic = np.vstack((X1, X2, X3))

        # Reference labels
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Standardization
        synthetic = StandardScaler().fit_transform(synthetic)

        return [synthetic, data_ref, nClusters, "3 equal vertical groups"]

    elif id == 42:  # Asymmetric
        nClusters = 3
        n = 300  # total number of points
        n1 = n // 3
        n2 = n // 3
        n3 = n - n1 - n2

        # Parameters of the scenario
        delta = 2
        rho = 0.50
        scales = (1, 1, 1)
        #seed = 7
        #np.random.seed(seed)

        # Vertical means
        means = [0, delta, 2*delta]

        # Base correlation matrix
        base = np.array([[1.0, rho],
                         [rho, 1.0]])

        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])

        # Scaled covariances
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base

        # Draw the clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)

        synthetic = np.vstack((X1, X2, X3))

        # Reference labels
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])

        # Standardization
        synthetic = StandardScaler().fit_transform(synthetic)

        return [synthetic, data_ref, nClusters, "3 equal vertical groups"]

    # ------------------------------------------------------------------
    # 43-46: RAW versions (not standardized) of scenarios 39-42.
    # Same model: 3 vertical groups, n = 100 per group, a single
    # correlation rho per dataset.
    #   43 -> 44: only rho changes (0.95 -> 0.70), distinct groups
    #   45 -> 46: only rho changes (0.95 -> 0.50), identical groups
    #   43/44 -> 45/46: the variance changes (distinct -> identical groups)
    # ------------------------------------------------------------------
    elif id == 43:  # Based on 39: distinct groups, strong correlation
        return _raw_vertical_groups(delta=20, rho=0.95, scales=(3.75, 18.75, 15000.0), neg3=True,
                                    name="3 distinct vertical groups, rho=0.95 (not standardized)")

    elif id == 44:  # Based on 40: distinct groups, weak correlation
        return _raw_vertical_groups(delta=20, rho=0.70, scales=(3.75, 18.75, 15000.0), neg3=True,
                                    name="3 distinct vertical groups, rho=0.70 (not standardized)")

    elif id == 45:  # Based on 41: identical groups, strong correlation
        return _raw_vertical_groups(delta=2, rho=0.95, scales=(1.0, 1.0, 1.0), neg3=False,
                                    name="3 equal vertical groups, rho=0.95 (not standardized)")

    elif id == 46:  # Based on 42: identical groups, weak correlation
        return _raw_vertical_groups(delta=2, rho=0.50, scales=(1.0, 1.0, 1.0), neg3=False,
                                    name="3 equal vertical groups, rho=0.50 (not standardized)")

    # ------------------------------------------------------------------
    # 47-50: scenarios S1-S4 of the RMFCM / Auto-RMFCM study. Two diagonal
    # bivariate Gaussian groups, first center (0, 0), no standardization.
    # A fifth item returns the population centers (for the prototype error E_V).
    # ------------------------------------------------------------------
    elif id in RMFCM_SCENARIOS:
        return rmfcm_scenario(id)


# id -> (name, (n1, n2), mu2, diag(Sigma1), diag(Sigma2))
RMFCM_SCENARIOS = {
    47: ('S1', (182, 18), (8.5, 1.2), (20.0, 0.05), (7.0, 0.2)),
    48: ('S2', (180, 20), (10.0, 2.0), (40.0, 0.1), (8.0, 0.4)),
    49: ('S3', (100, 100), (0.0, 3.0), (20.0, 0.5), (20.0, 0.5)),
    50: ('S4', (180, 20), (12.0, 3.5), (20.0, 0.5), (30.0, 1.0)),
}


def rmfcm_scenario(id):
    """Scenario S1-S4 of the RMFCM study: [X, ref, 2, name, centers]."""
    name, (n1, n2), mu2, var1, var2 = RMFCM_SCENARIOS[id]
    X1 = np.random.normal(0.0, 1.0, (n1, 2)) * np.sqrt(var1)
    X2 = np.random.normal(0.0, 1.0, (n2, 2)) * np.sqrt(var2) + np.asarray(mu2)
    X = np.vstack((X1, X2))
    ref = np.concatenate([np.zeros(n1, int), np.ones(n2, int)])
    centers = np.array([[0.0, 0.0], list(mu2)])
    return [X, ref, 2, name, centers]


def _raw_vertical_groups(delta, rho, scales, neg3, name, n=(100, 100, 100)):
    """Generator of scenarios 39-42 without StandardScaler.
    Group k ~ N((0, k*delta), scales[k] * [[1, rho], [rho, 1]]);
    with neg3=True group 3 uses correlation -rho."""
    nClusters = 3
    n1, n2, n3 = n

    # Base correlation matrix
    base = np.array([[1.0, rho],
                     [rho, 1.0]])

    base_neg = np.array([[1.0, -rho],
                         [-rho, 1.0]])

    # Scaled covariances
    cov1 = scales[0] * base
    cov2 = scales[1] * base
    cov3 = scales[2] * (base_neg if neg3 else base)

    # Draw the clusters
    X1 = np.random.multivariate_normal([0, 0], cov1, n1)
    X2 = np.random.multivariate_normal([0, delta], cov2, n2)
    X3 = np.random.multivariate_normal([0, 2 * delta], cov3, n3)

    synthetic = np.vstack((X1, X2, X3))

    # Reference labels
    data_ref = np.concatenate([
        np.full(n1, 0),
        np.full(n2, 1),
        np.full(n3, 2)
    ])

    # No standardization: raw data
    return [synthetic, data_ref, nClusters, name]


def normalize(dataset):
    """z-score of each column: (x - mean) / standard deviation."""
    dataset = np.asarray(dataset, dtype='float64')
    return (dataset - np.mean(dataset, axis=0)) / np.std(dataset, axis=0)


def normalize2(dataset):
    """Min-max scaling of each column: (x - min) / (max - min)."""
    dataset = np.asarray(dataset, dtype='float64')
    low = np.min(dataset, axis=0)
    high = np.max(dataset, axis=0)
    return (dataset - low) / (high - low)
