import numpy as np
from timeit import default_timer as timer


def euclidean_distance(x1, x2):
    return np.sqrt(np.sum(np.square(x1 - x2)))


class KMeans:

    def __init__(self, K=5, nRep=100):
        self.K = K
        self.nRep = nRep

        self.clusters = [[] for _ in range(self.K)]
        self.centroids = []

    def predict(self, data, seed, centers):
        start = timer()

        np.random.seed(seed)

        self.data = np.asarray(data, dtype=float)
        self.nObj, self.nVar = self.data.shape

        sample_indices = centers
        self.centroids = self.data[np.asarray(sample_indices), :].copy()

        J = 0.0
        labels = np.zeros(self.nObj, dtype=int)
        self.n_iter = 0  # iterations run (nRep is the maximum)

        for _ in range(self.nRep):
            self.n_iter += 1
            labels = self._assign_labels(self.centroids)

            c_old = self.centroids
            self.centroids = self._compute_centroids(labels, c_old)

            diffs = self.data - self.centroids[labels]
            J = np.sum(np.sqrt(np.einsum('ij,ij->i', diffs, diffs)))

            if np.sum(np.sqrt(np.sum((c_old - self.centroids) ** 2, axis=1))) == 0:
                break

        self.clusters = [np.where(labels == k)[0].tolist() for k in range(self.K)]

        end = timer()
        time = end - start

        return (labels.astype(float), time, J)

    def _assign_labels(self, centroids):
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2
        diffs = self.data[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist2 = np.einsum('ijk,ijk->ij', diffs, diffs)
        return np.argmin(dist2, axis=1)

    def _compute_centroids(self, labels, c_old):
        centroids = np.zeros((self.K, self.nVar))
        for k in range(self.K):
            mask = labels == k
            if np.any(mask):
                centroids[k] = self.data[mask].mean(axis=0)
            else:
                centroids[k] = c_old[k]
        return centroids

    def get_clusters_labels(self, clusters):
        labels = np.empty(self.nObj)
        for ind, cluster in enumerate(clusters):
            for obj_ind in cluster:
                labels[obj_ind] = ind
        return labels

    def update_clusters(self, centroids):
        labels = self._assign_labels(np.asarray(centroids))
        return [np.where(labels == k)[0].tolist() for k in range(self.K)]

    def find_centroid(self, obj, centroids):
        distances = np.sqrt(np.sum((np.asarray(centroids) - obj) ** 2, axis=1))
        return np.argmin(distances)

    def get_centroids(self, clusters):
        centroids = np.zeros((self.K, self.nVar))
        for ind, cluster in enumerate(clusters):
            cluster_mean = np.mean(self.data[cluster], axis=0)
            centroids[ind] = cluster_mean
        return centroids

    def criterion(self, clusters, centroids):
        J = 0.0
        for ind, cluster in enumerate(clusters):
            if len(cluster) == 0:
                continue
            pts = self.data[cluster]
            J += np.sum(np.sqrt(np.sum((pts - centroids[ind]) ** 2, axis=1)))
        return J

    def converged(self, c_old, c_new):
        distances = np.sqrt(np.sum((np.asarray(c_old) - np.asarray(c_new)) ** 2, axis=1))
        return np.sum(distances) == 0
