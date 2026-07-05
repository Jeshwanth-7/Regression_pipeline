import pandas as pd
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from rdkit.Chem import AllChem
from rdkit import Chem
import umap
from sklearn.cluster import KMeans
import numpy as np

from sklearn.model_selection import train_test_split
import joblib


class SplitManager:

    def __init__(self, test_size, random_state):

        self.test_size = test_size
        self.random_state = random_state

    def random_split(self, X, y):

        return train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

    def stratified_split(self, X, y):

        y_binned = pd.qcut(y, q=10, labels=False, duplicates="drop")
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_binned,
        )
        return X_train, X_test, y_train, y_test

    def butina_split(self, X, y, mols, cutoff=0.2):

        fps = [
            AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) for mol in mols
        ]

        dists = []
        nfps = len(fps)

        for i in range(1, nfps):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend([1 - x for x in sims])

        clusters = Butina.ClusterData(dists, nfps, cutoff, isDistData=True)

        train_indices = []
        test_indices = []

        for cluster in clusters:
            cluster_list = list(cluster)
            if len(cluster_list) == 1:
                train_indices.append(cluster_list[0])
            else:
                cluster_train_indices, cluster_test_indices = train_test_split(
                    cluster_list,
                    test_size=self.test_size,
                    random_state=self.random_state,
                )
                train_indices.extend(cluster_train_indices)
                test_indices.extend(cluster_test_indices)

        X_train = X.iloc[train_indices].reset_index(drop=True)
        X_test = X.iloc[test_indices].reset_index(drop=True)
        y_train = y.iloc[train_indices].reset_index(drop=True)
        y_test = y.iloc[test_indices].reset_index(drop=True)

        return X_train, X_test, y_train, y_test

    def umap_split(self, X, y, n_neighbors=15, min_dist=0.1, n_components=2):

        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            random_state=self.random_state,
        )

        embedding = reducer.fit_transform(X)

        kmeans = KMeans(
            n_clusters=int(1 / self.test_size), random_state=self.random_state
        )
        cluster_labels = kmeans.fit_predict(embedding)

        train_indices = []
        test_indices = []

        for cluster in np.unique(cluster_labels):
            cluster_indices = np.where(cluster_labels == cluster)[0]
            if len(cluster_indices) == 1:
                train_indices.append(cluster_indices[0])
            else:
                cluster_train_indices, cluster_test_indices = train_test_split(
                    cluster_indices,
                    test_size=self.test_size,
                    random_state=self.random_state,
                )
                train_indices.extend(cluster_train_indices)
                test_indices.extend(cluster_test_indices)

        X_train = X.iloc[train_indices].reset_index(drop=True)
        X_test = X.iloc[test_indices].reset_index(drop=True)
        y_train = y.iloc[train_indices].reset_index(drop=True)
        y_test = y.iloc[test_indices].reset_index(drop=True)

        return X_train, X_test, y_train, y_test

    def save_split(self, X_train, X_test, y_train, y_test, split_name):

        joblib.dump(X_train, f"artifacts/splits/X_train_{split_name}.pkl")

        joblib.dump(X_test, f"artifacts/splits/X_test_{split_name}.pkl")

        joblib.dump(y_train, f"artifacts/splits/y_train_{split_name}.pkl")

        joblib.dump(y_test, f"artifacts/splits/y_test_{split_name}.pkl")
