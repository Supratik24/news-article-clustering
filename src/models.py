"""The five clustering configurations compared in the report."""
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import NearestCentroid

from .data import SEED

HIERARCHICAL = {
    "Hierarchical Ward": dict(linkage="ward"),
    "Hierarchical Average": dict(linkage="average", metric="cosine"),
    "Hierarchical Complete": dict(linkage="complete", metric="cosine"),
}


def kmeans(k=5, n_init=20, seed=SEED):
    return KMeans(k, n_init=n_init, random_state=seed)


def fit_all(X, Xt, Z, Zt):
    """Return ({name: (train clusters, test clusters)}, fitted K-Means on PCA)."""
    raw = kmeans().fit(X)
    pca_km = kmeans().fit(Z)
    results = {
        "K-Means (TF-IDF)": (raw.labels_, raw.predict(Xt)),
        "K-Means (PCA-100)": (pca_km.labels_, pca_km.predict(Zt)),
    }
    for name, params in HIERARCHICAL.items():
        train = AgglomerativeClustering(5, **params).fit_predict(Z)
        # No predict() for hierarchical clustering: use the nearest training centroid.
        results[name] = (train, NearestCentroid().fit(Z, train).predict(Zt))
    return results, pca_km
