"""Cluster-to-topic mapping and metrics."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn import metrics


def cluster_mapping(y_true, clusters):
    """Best one-to-one mapping of clusters to topics (Hungarian method)."""
    table = pd.crosstab(clusters, y_true)
    rows, cols = linear_sum_assignment(-table.values)
    return {int(table.index[r]): table.columns[c] for r, c in zip(rows, cols)}


def apply_mapping(clusters, mapping):
    return np.array([mapping[int(c)] for c in clusters])


def scores(y_true, clusters, mapping, features):
    return {
        "Accuracy": metrics.accuracy_score(y_true, apply_mapping(clusters, mapping)),
        "ARI": metrics.adjusted_rand_score(y_true, clusters),
        "NMI": metrics.normalized_mutual_info_score(y_true, clusters),
        "Silhouette": metrics.silhouette_score(features, clusters),
        "DaviesBouldin": metrics.davies_bouldin_score(features, clusters),
    }
