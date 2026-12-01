"""Run the main experiment: python run_pipeline.py"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from src import plots
from src.data import load_data, split_data
from src.evaluation import apply_mapping, cluster_mapping, scores
from src.models import fit_all, kmeans
from src.preprocessing import fit_features, preprocess, transform

TABLES, MODELS = "outputs/tables", "outputs/models"


def top_words(train, clusters, mapping, n=8):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(min_df=3, max_df=0.7, sublinear_tf=True)
    R = vec.fit_transform(train.text.apply(preprocess, do_stem=False))
    words = vec.get_feature_names_out()
    rows = []
    for c, topic in mapping.items():
        mask = clusters == c
        weights = np.asarray(R[mask].mean(axis=0)).ravel()
        rows.append({"topic": topic, "size": int(mask.sum()),
                     "purity": (train.label[mask] == topic).mean(),
                     "top_words": ", ".join(words[weights.argsort()[::-1][:n]])})
    return pd.DataFrame(rows)


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)

    df, raw_rows = load_data()
    print(f"{raw_rows} rows, {len(df)} after removing duplicates")
    plots.eda(df)
    df.groupby("label").words.agg(["count", "mean", "median", "min", "max"]).to_csv(f"{TABLES}/dataset_summary.csv")

    df["clean"] = df.text.apply(preprocess)
    train, test = split_data(df)
    pd.DataFrame({"subset": ["train", "test"], "records": [len(train), len(test)]}).to_csv(
        f"{TABLES}/split_sizes.csv", index=False)

    vec, pca, X, Z = fit_features(train.clean)
    Xt, Zt = transform(test.clean, vec, pca)
    y, yt = train.label.values, test.label.values
    plots.similarity(X, y)

    rows = []
    for k in range(2, 11):
        model = kmeans(k).fit(Z)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(Z, model.labels_)})
    k_table = pd.DataFrame(rows)
    k_table.to_csv(f"{TABLES}/choosing_k.csv", index=False)
    plots.choose_k(k_table)

    results, km = fit_all(X, Xt, Z, Zt)
    dense, dense_test = X.toarray(), Xt.toarray()
    train_rows, test_rows = {}, {}
    for name, (p, pt) in results.items():
        mapping = cluster_mapping(y, p)  # decided on training data only
        f, ft = (dense, dense_test) if "TF-IDF" in name else (Z, Zt)
        train_rows[name] = scores(y, p, mapping, f)
        test_rows[name] = scores(yt, pt, mapping, ft)
    train_table, test_table = pd.DataFrame(train_rows).T, pd.DataFrame(test_rows).T
    train_table.to_csv(f"{TABLES}/results_train.csv")
    test_table.to_csv(f"{TABLES}/results_test.csv")
    plots.model_comparison(test_table)
    print("\nTest results\n", test_table.round(3).to_string())

    mapping = cluster_mapping(y, km.labels_)
    assigned = apply_mapping(km.predict(Zt), mapping)
    top_words(train, km.labels_, mapping).to_csv(f"{TABLES}/cluster_profiles.csv", index=False)
    wrong = assigned != yt
    pd.DataFrame({"true": yt[wrong], "assigned": assigned[wrong],
                  "headline": [t.strip().splitlines()[0] for t in test.text[wrong]]}).to_csv(
        f"{TABLES}/errors_test.csv", index=False)
    plots.confusion(yt, assigned)
    plots.pca_scatter(pca.transform(X)[:, :2], y, apply_mapping(km.labels_, mapping))
    plots.dendro(Z)

    joblib.dump({"vectorizer": vec, "pca": pca, "kmeans": km, "mapping": mapping},
                f"{MODELS}/news_clusterer.joblib", compress=3)
    print("\nSaved tables, figures and model in outputs/")


if __name__ == "__main__":
    main()
