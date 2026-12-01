"""Extra experiments on top of the report: python improve_pipeline.py"""
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src import plots
from src.data import SEED, load_data, split_data
from src.evaluation import apply_mapping, cluster_mapping
from src.models import kmeans
from src.preprocessing import fit_features, preprocess, transform

TABLES = "outputs/tables"


def row(name, y, p, yt, pt):
    mapping = cluster_mapping(y, p)
    return {"method": name,
            "test_accuracy": (apply_mapping(pt, mapping) == yt).mean(),
            "test_ARI": adjusted_rand_score(yt, pt)}


def main():
    os.makedirs(TABLES, exist_ok=True)
    df, _ = load_data()
    df["clean"] = df.text.apply(preprocess)
    train, test = split_data(df)
    y, yt = train.label.values, test.label.values
    vec, pca, X, Z = fit_features(train.clean)
    Xt, Zt = transform(test.clean, vec, pca)

    # 1. Stability over 30 random starts
    stability = {}
    for name, data in [("TF-IDF", X), ("PCA-100", Z)]:
        a = [adjusted_rand_score(y, kmeans(n_init=1, seed=s).fit_predict(data)) for s in range(30)]
        stability[name] = {"mean": np.mean(a), "std": np.std(a), "min": np.min(a), "max": np.max(a)}
    pd.DataFrame(stability).T.to_csv(f"{TABLES}/stability.csv")

    # 2. Number of PCA components
    sens = {}
    for n in [2, 5, 10, 50, 100, 200, 300]:
        Zn = fit_features(train.clean, n_components=n)[3]
        sens[n] = adjusted_rand_score(y, kmeans().fit_predict(Zn))
    sens = pd.Series(sens, name="train_ARI")
    sens.to_csv(f"{TABLES}/pca_sensitivity.csv", index_label="components")
    plots.sensitivity(sens)

    # 3. Preprocessing ablation
    ablation = []
    for name, stop, stem in [("Tokenise only", False, False), ("+ stop words", True, False),
                             ("+ stemming", True, True)]:
        tr = train.text.apply(preprocess, remove_stop=stop, do_stem=stem)
        te = test.text.apply(preprocess, remove_stop=stop, do_stem=stem)
        v, p, _, z = fit_features(tr)
        m = kmeans().fit(z)
        r = row(name, y, m.labels_, yt, m.predict(transform(te, v, p)[1]))
        ablation.append({**r, "vocabulary": len(v.vocabulary_)})
    pd.DataFrame(ablation).to_csv(f"{TABLES}/preprocessing_ablation.csv", index=False)

    # 4. Other methods
    methods = []
    km = kmeans().fit(Z)
    methods.append(row("K-Means PCA-100 (baseline)", y, km.labels_, yt, km.predict(Zt)))

    v2, p2, _, Z2 = fit_features(train.clean, ngram_range=(1, 2))
    m = kmeans().fit(Z2)
    methods.append(row("K-Means with bigrams", y, m.labels_, yt, m.predict(transform(test.clean, v2, p2)[1])))

    gm = GaussianMixture(5, covariance_type="diag", n_init=10, random_state=SEED).fit(Z)
    methods.append(row("Gaussian mixture PCA-100", y, gm.predict(Z), yt, gm.predict(Zt)))

    nmf = NMF(5, init="nndsvda", max_iter=500, random_state=SEED)
    W = nmf.fit_transform(X)
    methods.append(row("NMF topic model", y, W.argmax(1), yt, nmf.transform(Xt).argmax(1)))

    cv = CountVectorizer(min_df=3, max_df=0.7)
    C = cv.fit_transform(train.clean)
    lda = LatentDirichletAllocation(5, max_iter=30, random_state=SEED)
    T = lda.fit_transform(C)
    methods.append(row("LDA topic model", y, T.argmax(1), yt, lda.transform(cv.transform(test.clean)).argmax(1)))

    table = pd.DataFrame(methods)
    table.to_csv(f"{TABLES}/extra_methods.csv", index=False)
    print(table.round(3).to_string(index=False))
    for f in ["stability", "pca_sensitivity", "preprocessing_ablation"]:
        print(f"\n{f}\n", pd.read_csv(f"{TABLES}/{f}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
