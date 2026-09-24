import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from PIL import Image
from scipy.stats import arcsine
from scipy.optimize import root
from scipy.stats import gumbel_r
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


PASTA_SCRIPT = Path(__file__).resolve().parent

scaler = StandardScaler()

# Buscar dataset Artigo LFSC - 2007

def selectDataset(id, temPCA=False):
    if id == 1:
        # Automobile
        pass
    elif id == 4:
        # Heart Statlog
        path = PASTA_SCRIPT / "datasets" / "heart-statlog.dat"
        dataset = pd.read_csv(path, sep=" ", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,-1].tolist()]
        
        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        
        # dataset_unlabeled = normalize(dataset_unlabeled)
        
        # PCA para 2 dimensões
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)
        
        # t-SNE para 2 dimensões
        # tsne = TSNE(n_components=2, random_state=42)
        # dataset_unlabeled = tsne.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Heart Statlog Dataset"]
    elif id == 6:
        # Ionosphere
        path = PASTA_SCRIPT / "datasets" / "ionosphere.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [0 if x == 'g' else 1 for x in dataset.iloc[:,-1].tolist()]
        
        columns = dataset.columns[[-1]]
        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        
        # dataset_unlabeled = normalize(dataset_unlabeled)        # Normalização está quebrando o dataset

        # print(dataset_unlabeled)
        
        # PCA para 2 dimensões
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)
        
        # t-SNE para 2 dimensões
        # tsne = TSNE(n_components=2, random_state=42)
        # dataset_unlabeled = tsne.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Ionosphere Dataset"]
    elif id == 7:
        # Liver Disorders
        path = PASTA_SCRIPT / "datasets" / "liver-disorders.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,-1].tolist()]    # Ref?
        
        columns = [dataset.columns[-1]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 2
        
        # dataset_unlabeled = normalize(dataset_unlabeled)
        
        # PCA para 2 dimensões
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Liver Disorders Dataset"]
    elif id == 9:
        # Lymphography
        path = PASTA_SCRIPT / "datasets" / "lymphography.data"
        dataset = pd.read_csv(path, sep=",", header=None)
        dataset_ref = [x - 1 for x in dataset.iloc[:,0].tolist()]
        
        columns = [dataset.columns[0]]

        dataset_unlabeled = dataset.drop(columns, axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()

        nClusters = 4
        
        # dataset_unlabeled = normalize(dataset_unlabeled)
        
        # PCA para 2 dimensões
        if(temPCA):
            pca = PCA(n_components=2)
            dataset_unlabeled = pca.fit_transform(dataset_unlabeled)

        return [dataset_unlabeled, dataset_ref, nClusters, "Lymphography Dataset"]
    elif id == 10:
        # Monk's Problem
        path = PASTA_SCRIPT / "datasets" / "monks-1.data"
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
        path = PASTA_SCRIPT / "datasets" / "sonar.data"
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
        path = PASTA_SCRIPT / "datasets" / "wdbc.data"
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

        path = PASTA_SCRIPT / "datasets" / "wine.txt"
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
        path = PASTA_SCRIPT / "datasets" / "zoo.data"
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
        
        path = PASTA_SCRIPT / "datasets" / "iris.txt"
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

        path = PASTA_SCRIPT / "AlgoritmosClusters" / "datasets" / "glass.txt"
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
        
        dataset = pd.read_csv(PASTA_SCRIPT / "datasets" / "kc2.txt", sep=",", header=None)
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

        dataset = pd.read_csv(PASTA_SCRIPT / "datasets" / "balance.txt", sep=",", header=None)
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
        path = PASTA_SCRIPT / "datasets" / "scene.arff"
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
        path = PASTA_SCRIPT / "datasets" / "madelon.arff"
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
        path = PASTA_SCRIPT / "datasets" / "hiva_agnostic.arff"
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
        path = PASTA_SCRIPT / "datasets" / "musk1.data"
        dataset = pd.read_csv(path, header=None)
        dataset = dataset.drop(dataset.columns[[0, 1, -1]], axis=1)

        dataset_ref = dataset.iloc[:,-1].tolist()

        dataset_unlabeled = dataset.drop(dataset.columns[-1], axis=1)
        dataset_unlabeled = dataset_unlabeled.to_numpy()
            
        nClusters = 2
        # dataset_unlabeled = normalize(dataset_unlabeled)
        
        # print("Dataset selecionado: Musk (Version 1)\n")
        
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
        n = 210                # Dataset Sintético Relação linear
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

        return [synthetic, data_ref_, nClusters, "Relacao linear", parameters_str]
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

        return [synthetic, data_ref, n_classes, "Relacao Exponencial"]
    elif id == 26:
        # AT&T - Image dataset
        image_folder = PASTA_SCRIPT / "datasets" / "att-faces"
        images_per_subject = 10
        num_subjects = 40

        def load_images(image_folder):
            data = []
            for subject in range(1, num_subjects + 1):
                subject_folder = os.path.join(image_folder, f"s{subject}")
                for img_num in range(1, images_per_subject + 1):
                    img_path = os.path.join(subject_folder, f"{img_num}.pgm")
                    img = Image.open(img_path).convert("L")
                    img_array = np.array(img).flatten()  # Flatten para criar um vetor unidimensional
                    data.append(img_array)
            return np.array(data)

        dataset = load_images(image_folder)

        return [dataset, "AT&T Faces Dataset"]
    elif id == 27:  # Beta + Normal
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        x1 = np.random.beta(0.2, 0.2, n1)
        y1 = np.random.normal(0, 0.03, n1)
        
        x2 = 0.15 + np.random.beta(0.2, 0.2, n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)
        
        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.5 + np.random.beta(2, 7, n3)
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Beta + Normal"]
    
    elif id == 28:  # Apenas Normal
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = np.random.normal(0.5, 0.25, n1)  # Média 0.5, Desvio padrão 0.1
        y1 = np.random.normal(0, 0.03, n1)   # Média 0, Desvio padrão 0.03
        
        # Classe 2: Normal para x2 e y2
        x2 = np.random.normal(0.65, 0.25, n2)  # Média 0.65, Desvio padrão 0.1
        y2 = np.random.normal(-0.15, 0.03, n2)  # Média -0.15, Desvio padrão 0.03
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(0.85, 0.05, n3)  # Média 0.85, Desvio padrão 0.05
        y3 = np.random.normal(-0.2, 0.13, n3)   # Média -0.5, Desvio padrão 0.1
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "3 elipses normais"]
    elif id == 29: # Arcsine + Normal
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
    
        # Gerando os dados para cada classe usando a distribuição Arcsine
        x1 = arcsine.rvs(size=n1)  # Arcsine(0,1)
        y1 = np.random.normal(0, 0.03, n1)
    
        x2 = 0.15 + arcsine.rvs(size=n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)
    
        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.7 + arcsine.rvs(size=n3)  # Substituindo Beta(2,7) por Arcsine
    
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
    
        synthetic = np.vstack((class1, class2, class3))
    
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
    
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Arcsine + Normal"]
    elif id == 30:  # Mistura de gaussianas
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = list(np.random.normal(0.2, 0.08, n1//2)) + list(np.random.normal(0.8, 0.1, n1//2))  
        y1 = np.random.normal(0, 0.03, n1)   
        
        # Classe 2: Normal para x2 e y2
        x2 = list(np.random.normal(0.35, 0.08, n2//2)) + list(np.random.normal(0.95, 0.1, n2//2))
        y2 = np.random.normal(-0.15, 0.03, n2) 
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(0.85, 0.05, n3) 
        y3 = list(np.random.normal(-0.6, 0.1, n3//2)) + list(np.random.normal(-0.1, 0.1, n3//2))  
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Mistura de gaussinas"]
    
    elif id == 31:  # Mistura de gaussianas(3D)
        # Definição do número de pontos por classe
        n1, n2, n3, n4 = 100, 100, 100, 100
        n = n1 + n2 + n3 + n4
        nClusters = 4
        
        # Gerando os dados para cada classe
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
         
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))
        class4 = np.column_stack((x4, y4, z4))
        
        synthetic = np.vstack((class1, class2, class3, class4))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2),  # Classe 2
            np.full(n4, 3)   # Classe 3
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Mistura de gaussinas (3D)"]
    elif id == 32:  # Apenas Normal
        # Definição do número de pontos por classe
        n1, n2, n3 = 150, 100, 50
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = np.random.normal(0, 0.22, n1)  # Média 0.5, Desvio padrão 0.1
        y1 = np.random.normal(0, 0.22, n1)   # Média 0, Desvio padrão 0.03
        
        # Classe 2: Normal para x2 e y2
        x2 = np.random.normal(0.5, 0.16, n2)  # Média 0.65, Desvio padrão 0.1
        y2 = np.random.normal(0.5, 0.16, n2)  # Média -0.15, Desvio padrão 0.03
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(-0.25, 0.09, n3)  # Média 0.85, Desvio padrão 0.05
        y3 = np.random.normal(0.4, 0.09, n3)   # Média -0.5, Desvio padrão 0.1
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "3 esferas normais"]
    
   
    elif id == 33:
        # Função para gerar valores de x a partir de uma mistura de duas distribuições de Gumbel
        def generate_mixed_gumbel(n, loc1, scale1, loc2, scale2, mix_ratio=0.5):
            """
            Gera valores de x a partir de uma mistura de duas distribuições de Gumbel.
            
            Parâmetros:
                n: Número de valores a gerar.
                loc1, scale1: Parâmetros da primeira distribuição de Gumbel.
                loc2, scale2: Parâmetros da segunda distribuição de Gumbel.
                mix_ratio: Proporção da mistura (0.5 significa 50% de cada distribuição).
            
            Retorna:
                Valores gerados a partir da mistura das duas distribuições.
            """
            # Gerar valores da primeira distribuição de Gumbel
            n1 = int(n * mix_ratio)
            x1 = gumbel_r.rvs(loc=loc1, scale=scale1, size=n1)
            
            # Gerar valores da segunda distribuição de Gumbel
            n2 = n - n1
            x2 = gumbel_r.rvs(loc=loc2, scale=scale2, size=n2)
            
            # Combinar os valores
            x = np.concatenate([x1, x2])
            np.random.shuffle(x)  # Embaralhar para misturar as distribuições
            return x
    
        # Parâmetros das distribuições de Gumbel para cada classe
        # Classe 1: Duas distribuições de Gumbel
        loc1_1, scale1_1 = 10.0, 1.8  # Primeira distribuição de Gumbel
        loc1_2, scale1_2 = 25.0, 2.2  # Segunda distribuição de Gumbel
        
        # Classe 2: Duas distribuições de Gumbel
        loc2_1, scale2_1 = 12.0, 1.0  # Primeira distribuição de Gumbel
        loc2_2, scale2_2 = 18.0, 1.5  # Segunda distribuição de Gumbel
        
        # Classe 3: Duas distribuições de Gumbel
        loc3_1, scale3_1 = 8.0, 1.7   # Primeira distribuição de Gumbel
        loc3_2, scale3_2 = 20.0, 2.5  # Segunda distribuição de Gumbel
        
        # Número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        nClusters = 3
        
        # Gerar x1, x2, x3 com mistura de duas distribuições de Gumbel
        x1 = generate_mixed_gumbel(n1, loc1_1, scale1_1, loc1_2, scale1_2, mix_ratio=0.4)
        x2 = generate_mixed_gumbel(n2, loc2_1, scale2_1, loc2_2, scale2_2, mix_ratio=0.6)
        x3 = generate_mixed_gumbel(n3, loc3_1, scale3_1, loc3_2, scale3_2, mix_ratio=0.5)
        
        # Gerar y1, y2, y3 como no exemplo original
        y1 = np.random.normal(0.2, 1, n1)
        y2 = np.random.normal(0.2, 0.2, n2)
        y3 = np.random.normal(1, 0.1, n3)
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Cada classe com duas distribuições de Gumbel para X e Normal para Y"]
    
    elif id == 34:
        # Função para gerar valores de x a partir de uma mistura de duas distribuições de Gumbel
        def generate_mixed_gumbel(n, loc1, scale1, loc2, scale2, mix_ratio=0.5):
            """
            Gera valores de x a partir de uma mistura de duas distribuições de Gumbel.
            
            Parâmetros:
                n: Número de valores a gerar.
                loc1, scale1: Parâmetros da primeira distribuição de Gumbel.
                loc2, scale2: Parâmetros da segunda distribuição de Gumbel.
                mix_ratio: Proporção da mistura (0.5 significa 50% de cada distribuição).
            
            Retorna:
                Valores gerados a partir da mistura das duas distribuições.
            """
            # Gerar valores da primeira distribuição de Gumbel
            n1 = int(n * mix_ratio)
            x1 = gumbel_r.rvs(loc=loc1, scale=scale1, size=n1)
            
            # Gerar valores da segunda distribuição de Gumbel
            n2 = n - n1
            x2 = gumbel_r.rvs(loc=loc2, scale=scale2, size=n2)
            
            # Combinar os valores
            x = np.concatenate([x1, x2])
            np.random.shuffle(x)  # Embaralhar para misturar as distribuições
            return x
    
        # Parâmetros das distribuições de Gumbel para cada classe
        # Classe 1: Duas distribuições de Gumbel
        loc1_1, scale1_1 = 10.0, 1.8  # Primeira distribuição de Gumbel
        loc1_2, scale1_2 = 25.0, 2.2  # Segunda distribuição de Gumbel
        
        # Classe 2: Duas distribuições de Gumbel
        loc2_1, scale2_1 = 12.0, 2.0  # Primeira distribuição de Gumbel
        loc2_2, scale2_2 = 28.0, 1.5  # Segunda distribuição de Gumbel
        
        # Classe 3: Duas distribuições de Gumbel
        loc3_1, scale3_1 = -8.0, 2.7   # Primeira distribuição de Gumbel
        loc3_2, scale3_2 = 10.0, 2.5  # Segunda distribuição de Gumbel
        
        # Número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        nClusters = 3
        
        # Gerar x1, x2, x3 com mistura de duas distribuições de Gumbel
        x1 = generate_mixed_gumbel(n1, loc1_1, scale1_1, loc1_2, scale1_2, mix_ratio=0.5)  
        x2 = generate_mixed_gumbel(n2, loc2_1, scale2_1, loc2_2, scale2_2, mix_ratio=0.6)
        x3 = np.random.normal(25, 1, n1)        
        
        # Gerar y1, y2, y3 como no exemplo original
        y1 = np.random.normal(8, 1, n1)
        y2 = np.random.normal(0, 1, n2)
        y3 = generate_mixed_gumbel(n3, loc3_1, scale3_1, loc3_2, scale3_2, mix_ratio=0.4)             
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Cada classe com duas distribuições de Gumbel para X e Normal para Y"]
    
    elif id == 35:  # Beta + Normal (3D)
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        x1 = np.random.beta(0.2, 0.2, n1)
        y1 = np.random.normal(0, 0.03, n1)
        z1 = np.random.beta(0.2, 0.2, n1)
        
        x2 = 0.15 + np.random.beta(0.2, 0.2, n2)
        y2 = -0.15 + np.random.normal(0, 0.03, n2)
        z2 = 0.0 + np.random.beta(0.2, 0.2, n2)
        
        x3 = 0.85 + np.random.normal(0, 0.05, n3)
        y3 = -0.6 + np.random.beta(2, 7, n3)
        z3 = 0.5 + np.random.normal(0, 0.35, n3)
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "Beta + Normal (3D)"]
    
    elif id == 36:  # 3 elipses normais (3D)
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = np.random.normal(0, 1.5, n1)  # Média 0.5, Desvio padrão 0.1
        y1 = np.random.normal(0, 0.04, n1)   # Média 0, Desvio padrão 0.03
        z1 = np.random.normal(0, 1.5, n1)   # Média 0, Desvio padrão 0.03
        
        # Classe 2: Normal para x2 e y2
        x2 = np.random.normal(0.2, 1.5, n2)  # Média 0.65, Desvio padrão 0.1
        y2 = np.random.normal(-0.1, 0.04, n2)  # Média -0.15, Desvio padrão 0.03
        z2 = np.random.normal(0.2, 1.5, n2)
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(-0.2, 1.5, n3)  # Média 0.85, Desvio padrão 0.05
        y3 = np.random.normal(0.1, 0.04, n3)   # Média -0.5, Desvio padrão 0.1
        z3 = np.random.normal(-0.2, 1.5, n3)
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "3 elipses normais (3D)"]
    elif id == 37:  # 3 esferas normais (3D)
        # Definição do número de pontos por classe
        n1, n2, n3 = 100, 100, 100
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = np.random.normal(0, 0.18, n1)  # Média 0.5, Desvio padrão 0.1
        y1 = np.random.normal(0, 0.18, n1)   # Média 0, Desvio padrão 0.03
        z1 = np.random.normal(0, 0.18, n1)   # Média 0, Desvio padrão 0.03
        
        # Classe 2: Normal para x2 e y2
        x2 = np.random.normal(0.2, 0.18, n2)  # Média 0.65, Desvio padrão 0.1
        y2 = np.random.normal(-0.2, 0.18, n2)  # Média -0.15, Desvio padrão 0.03
        z2 = np.random.normal(-0.2, 0.18, n2)
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(-0.2, 0.18, n3)  # Média 0.85, Desvio padrão 0.05
        y3 = np.random.normal(0.2, 0.18, n3)   # Média -0.5, Desvio padrão 0.1
        z3 = np.random.normal(0.2, 0.18, n3)
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1, z1))
        class2 = np.column_stack((x2, y2, z2))
        class3 = np.column_stack((x3, y3, z3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "3 esferas normais (3D)"]
    
    elif id == 38:  # 3 elipses normais
        # Definição do número de pontos por classe
        n1, n2, n3 = 200, 100, 50
        n = n1 + n2 + n3
        nClusters = 3
        
        # Gerando os dados para cada classe
        # Classe 1: Normal para x1 e y1
        x1 = np.random.normal(0, 2.8, n1)  # Média 0.5, Desvio padrão 0.1
        y1 = np.random.normal(0, 0.05, n1)   # Média 0, Desvio padrão 0.03
        
        # Classe 2: Normal para x2 e y2
        x2 = np.random.normal(0.3, 2.5, n2)  # Média 0.65, Desvio padrão 0.1
        y2 = np.random.normal(-0.13, 0.04, n2)  # Média -0.15, Desvio padrão 0.03
        
        # Classe 3: Normal para x3 e y3
        x3 = np.random.normal(-0.3, 2.2, n3)  # Média 0.85, Desvio padrão 0.05
        y3 = np.random.normal(0.11, 0.04, n3)   # Média -0.5, Desvio padrão 0.1
        
        # Concatenando os dados
        class1 = np.column_stack((x1, y1))
        class2 = np.column_stack((x2, y2))
        class3 = np.column_stack((x3, y3))
        
        synthetic = np.vstack((class1, class2, class3))
        
        # Criando referência de classes
        data_ref = np.concatenate([
            np.full(n1, 0),  # Classe 0
            np.full(n2, 1),  # Classe 1
            np.full(n3, 2)   # Classe 2
        ])
        
        # Retornando valores principais
        return [synthetic, data_ref, nClusters, "3 elipses normais (2D)"]
    
    elif id == 39:  # Correlacao: elipses de diferentes columes e correlacao
        nClusters = 3
        n1 = 100
        n2 = 100
        n3 = 100
        n = n1+n2+n3
    
        # Parâmetros do cenário
        delta = 4
        rho = 0.95
        scales = (0.5, 5.0, 50.0)
        #seed = 7
        #np.random.seed(seed)
    
        # Médias verticais
        means = [0, 1*delta, 2*delta]
    
        # Matriz base com correlação
        base = np.array([[1.0, rho],
                         [rho, 1.0]])
        
        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])
    
        # Covariâncias escaladas
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base_neg
    
        # Gerar clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)
    
        synthetic = np.vstack((X1, X2, X3))
    
        # Labels de referência
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
    
        # Padronização
        synthetic = StandardScaler().fit_transform(synthetic)
    
        return [synthetic, data_ref, nClusters, "3 grupos verticais desbalanceados (GK perde)"]
    
    elif id == 40:  # Correlacao: elipses de diferentes columes e mesma correlacao
        nClusters = 3
        n1 = 100
        n2 = 100
        n3 = 150
        n = n1+n2+n3
    
        # Parâmetros do cenário
        delta = 4
        rho = 0.50
        scales = (0.5, 5.0, 50.0)
        #seed = 7
        #np.random.seed(seed)
    
        # Médias verticais
        means = [0, delta, 2*delta]
    
        # Matriz base com correlação
        base = np.array([[1.0, rho],
                         [rho, 1.0]])
        
        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])
    
        # Covariâncias escaladas
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base_neg
    
        # Gerar clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)
    
        synthetic = np.vstack((X1, X2, X3))
    
        # Labels de referência
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
    
        # Padronização
        synthetic = StandardScaler().fit_transform(synthetic)
    
        return [synthetic, data_ref, nClusters, "3 grupos verticais desbalanceados (GK perde)"]
    
    elif id == 41:  # Assimétrico
        nClusters = 3
        n = 300  # total de pontos
        n1 = n // 3
        n2 = n // 3
        n3 = n - n1 - n2
    
        # Parâmetros do cenário
        delta = 1
        rho = 0.95
        scales = (1, 1, 1)
        #seed = 7
        #np.random.seed(seed)
    
        # Médias verticais
        means = [0, delta, 2*delta]
    
        # Matriz base com correlação
        base = np.array([[1.0, rho],
                         [rho, 1.0]])
        
        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])
    
        # Covariâncias escaladas
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base
    
        # Gerar clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)
    
        synthetic = np.vstack((X1, X2, X3))
    
        # Labels de referência
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
    
        # Padronização
        synthetic = StandardScaler().fit_transform(synthetic)
    
        return [synthetic, data_ref, nClusters, "3 grupos verticais iguais"]
    
    elif id == 42:  # Assimétrico
        nClusters = 3
        n = 300  # total de pontos
        n1 = n // 3
        n2 = n // 3
        n3 = n - n1 - n2
    
        # Parâmetros do cenário
        delta = 2
        rho = 0.50
        scales = (1, 1, 1)
        #seed = 7
        #np.random.seed(seed)
    
        # Médias verticais
        means = [0, delta, 2*delta]
    
        # Matriz base com correlação
        base = np.array([[1.0, rho],
                         [rho, 1.0]])
        
        base_neg = np.array([[1.0, -rho],
                     [-rho, 1.0]])
    
        # Covariâncias escaladas
        cov1 = scales[0] * base
        cov2 = scales[1] * base
        cov3 = scales[2] * base
    
        # Gerar clusters
        X1 = np.random.multivariate_normal([0, means[0]], cov1, n1)
        X2 = np.random.multivariate_normal([0, means[1]], cov2, n2)
        X3 = np.random.multivariate_normal([0, means[2]], cov3, n3)
    
        synthetic = np.vstack((X1, X2, X3))
    
        # Labels de referência
        data_ref = np.concatenate([
            np.full(n1, 0),
            np.full(n2, 1),
            np.full(n3, 2)
        ])
    
        # Padronização
        synthetic = StandardScaler().fit_transform(synthetic)

        return [synthetic, data_ref, nClusters, "3 grupos verticais iguais"]

    # ------------------------------------------------------------------
    # 43-46: versões BRUTAS (sem padronização) dos cenários 39-42.
    # Mesmo modelo: 3 grupos verticais, n = 100 por grupo, uma única
    # correlação rho por dataset.
    #   43 -> 44: muda apenas rho (0.95 -> 0.70), grupos distintos
    #   45 -> 46: muda apenas rho (0.95 -> 0.50), grupos idênticos
    #   43/44 -> 45/46: muda a variância (grupos distintos -> idênticos)
    # ------------------------------------------------------------------
    elif id == 43:  # Baseado no 39: grupos distintos, correlação forte
        return _grupos_verticais_brutos(delta=20, rho=0.95, scales=(3.75, 18.75, 15000.0), neg3=True,
                                        name="3 grupos verticais distintos, rho=0.95 (sem padronização)")

    elif id == 44:  # Baseado no 40: grupos distintos, correlação fraca
        return _grupos_verticais_brutos(delta=20, rho=0.70, scales=(3.75, 18.75, 15000.0), neg3=True,
                                        name="3 grupos verticais distintos, rho=0.70 (sem padronização)")

    elif id == 45:  # Baseado no 41: grupos idênticos, correlação forte
        return _grupos_verticais_brutos(delta=2, rho=0.95, scales=(1.0, 1.0, 1.0), neg3=False,
                                        name="3 grupos verticais iguais, rho=0.95 (sem padronização)")

    elif id == 46:  # Baseado no 42: grupos idênticos, correlação fraca
        return _grupos_verticais_brutos(delta=2, rho=0.50, scales=(1.0, 1.0, 1.0), neg3=False,
                                        name="3 grupos verticais iguais, rho=0.50 (sem padronização)")


def _grupos_verticais_brutos(delta, rho, scales, neg3, name, n=(100, 100, 100)):
    """Gerador dos cenários 39-42 sem StandardScaler.
    Grupo k ~ N((0, k*delta), scales[k] * [[1, rho], [rho, 1]]);
    com neg3=True o grupo 3 usa correlação -rho."""
    nClusters = 3
    n1, n2, n3 = n

    # Matriz base com correlação
    base = np.array([[1.0, rho],
                     [rho, 1.0]])

    base_neg = np.array([[1.0, -rho],
                         [-rho, 1.0]])

    # Covariâncias escaladas
    cov1 = scales[0] * base
    cov2 = scales[1] * base
    cov3 = scales[2] * (base_neg if neg3 else base)

    # Gerar clusters
    X1 = np.random.multivariate_normal([0, 0], cov1, n1)
    X2 = np.random.multivariate_normal([0, delta], cov2, n2)
    X3 = np.random.multivariate_normal([0, 2 * delta], cov3, n3)

    synthetic = np.vstack((X1, X2, X3))

    # Labels de referência
    data_ref = np.concatenate([
        np.full(n1, 0),
        np.full(n2, 1),
        np.full(n3, 2)
    ])

    # Sem padronização: dados brutos
    return [synthetic, data_ref, nClusters, name]


def normalize(dataset):
    nRows = dataset.shape[0]
    nCol = dataset.shape[1]

    normalizedArray = np.arange(nRows * nCol)
    normalizedArray = normalizedArray.reshape((nRows, nCol))
    normalizedArray = (np.zeros_like(normalizedArray)).astype('float64')

    media = np.mean(dataset, axis=0)
    dp = np.std(dataset, axis=0)

    novo = np.arange(nRows * nCol)
    novo = normalizedArray.reshape((nRows, nCol))
    novo = (np.zeros_like(novo)).astype('float64')

    for i in range (0, nRows):
        for j in range (0, nCol):
            novo[i, j] = (dataset[i, j] - media[j]) / dp[j]

    return novo

def normalize2(dataset):
    nRows = dataset.shape[0]
    nCol = dataset.shape[1]

    novo = np.arange(nRows * nCol)
    novo = novo.reshape((nRows, nCol))
    novo = (np.zeros_like(novo)).astype('float64')

    for i in range (0, nRows):
        for j in range (0, nCol):
            min = np.min(dataset[:,j])
            max = np.max(dataset[:,j])
            novo[i, j] = (dataset[i, j] - min) / (max - min)

    return novo