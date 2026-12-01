"""All figures. Each function saves one PNG into outputs/figures."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import normalize

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")


def _save(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close("all")


def eda(df):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    df.label.value_counts().plot.bar(ax=ax[0], rot=30)
    ax[0].set(title="Articles per topic", xlabel="")
    df.boxplot("words", by="label", ax=ax[1], rot=30)
    ax[1].set(title="Article length (words)", xlabel="")
    fig.suptitle("")
    _save("01_eda.png")


def similarity(X, y):
    names = np.unique(y)
    centres = normalize(np.vstack([np.asarray(X[y == n].mean(axis=0)) for n in names]))
    sim = centres @ centres.T
    plt.figure(figsize=(5, 4))
    plt.imshow(sim, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(names)), names, rotation=30)
    plt.yticks(range(len(names)), names)
    for (i, j), value in np.ndenumerate(sim):
        plt.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value > .7 else "black")
    plt.title("Similarity between topics")
    _save("02_topic_similarity.png")


def choose_k(table):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, col, title in zip(ax, ["inertia", "silhouette"], ["Elbow", "Silhouette"]):
        a.plot(table.k, table[col], "o-")
        a.set(title=title, xlabel="k")
    _save("03_choosing_k.png")


def model_comparison(test_table):
    test_table[["Accuracy", "ARI", "NMI"]].plot.barh(figsize=(8, 4.5))
    plt.gca().invert_yaxis()
    plt.xlim(0, 1.25)
    plt.title("Test set comparison")
    plt.legend(loc="center right")
    _save("04_model_comparison.png")


def confusion(y_true, y_pred):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues", xticks_rotation=30)
    plt.title("K-Means (PCA-100), test set")
    _save("05_confusion_matrix.png")


def pca_scatter(points, true, assigned):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, labels, title in zip(ax, [true, assigned], ["True topics", "K-Means clusters"]):
        for name in np.unique(true):
            a.scatter(*points[labels == name].T, s=5, alpha=.6, label=name)
        a.set(title=title, xlabel="PC1", ylabel="PC2")
        a.legend(fontsize=7)
    _save("06_pca_scatter.png")


def dendro(Z, seed=42):
    idx = np.random.RandomState(seed).choice(len(Z), 300, replace=False)
    plt.figure(figsize=(11, 4))
    dendrogram(linkage(Z[idx], method="ward"), truncate_mode="lastp", p=30)
    plt.title("Ward dendrogram (random sample of 300 articles)")
    plt.ylabel("distance")
    _save("07_dendrogram.png")


def sensitivity(series):
    plt.figure(figsize=(6, 3.5))
    plt.plot(series.index.astype(str), series.values, "o-")
    plt.title("Training ARI vs number of PCA components")
    plt.xlabel("components")
    _save("08_pca_sensitivity.png")
