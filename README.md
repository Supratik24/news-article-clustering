# News Article Clustering

News articles are grouped into five topics using only their text. K-Means on 100 principal components assigned **410 of 426 test articles (96.2%)** to the correct topic (`0.910` ARI, `0.889` NMI, `0.961` macro F1-score). Labels are used only to evaluate the clusters and never to train features or form clusters.

**Report:** [News_Article_Clustering_Case_Study.pdf](report/News_Article_Clustering_Case_Study.pdf)

## Contents
- [Quick start](#quick-start)
- [Dataset and exploratory analysis](#dataset-and-exploratory-analysis)
- [Method](#method)
- [Results](#results)
- [Extra experiments](#extra-experiments)
- [Demo](#demo)
- [Limitations](#limitations)
- [Repository guide](#repository-guide)

## Quick start
**Codespaces:** click **Code > Codespaces > Create codespace on main** and wait for the packages to install (configured via [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) with Python 3.13, `ms-python.python`, and `ms-toolsai.jupyter`).

**Local:**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Dependencies in [`requirements.txt`](requirements.txt): `numpy`, `pandas`, `scipy`, `scikit-learn>=1.4`, `nltk`, `matplotlib`, `notebook`, `ipykernel`, `streamlit`, and `joblib`.

Then run:
```bash
python run_pipeline.py           # main experiment: tables, figures, saved model
python improve_pipeline.py       # extra experiments: stability, ablations, alternative models
jupyter notebook notebooks/news_clustering.ipynb
```
You can also try the CLI predictor or Streamlit app described in [Demo](#demo):
```bash
python -m src.predict "The striker scored twice as the club won the league match."
streamlit run app.py
```
The first run downloads the dataset into `data/bbc.csv` (ignored by git via [`.gitignore`](.gitignore)), so it needs internet. Saved results were produced with Python 3.13 (`3.13.18`) and scikit-learn `1.9.1` (`pandas 3.0.5`, `NumPy 2.5.3`, `SciPy 1.18.1`, `NLTK 3.10.4`, `Matplotlib 3.11.2`).

## Dataset and exploratory analysis
2,225 BBC articles (2004-2005); 98 exact duplicates are removed, leaving 2,127. The code uses a [CSV copy on GitHub](https://github.com/suraj-deshmukh/BBC-Dataset-News-Classification). The assigned listing is on [Kaggle](https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification); the two were not compared file by file. Original source: D. Greene and P. Cunningham, ICML 2006. Article text is copyright of the BBC and is not redistributed here (see [`data/README.md`](data/README.md)).

- **Columns:** `news` (headline and body text, used as clustering input) and `type` (`business`, `entertainment`, `politics`, `sport`, or `tech`, used only for evaluation).
- **Missing values & length stats (2,127 deduplicated articles):** 0 missing values; mean length `384.1` words (std `241.4`), median `331`, min `89`, max `4,432`. There are `67` length outliers above `810` words (`1.5 × IQR` rule), retained as genuine long-form news articles.
- **Train/test split ([`split_sizes.csv`](outputs/tables/split_sizes.csv)):** 1,701 training articles (80%) and 426 test articles (20%), created using an unstratified random split (`random_state=42`) so topic labels are not leaked into splitting.

| label | count | share | mean | median | min | max |
|---|---|---|---|---|---|---|
| business | 503 | 23.6% | 329 | 297 | 140 | 891 |
| entertainment | 369 | 17.3% | 333 | 262 | 143 | 3482 |
| politics | 403 | 18.9% | 456 | 439 | 89 | 4432 |
| sport | 505 | 23.7% | 331 | 291 | 114 | 1662 |
| tech | 347 | 16.3% | 513 | 460 | 162 | 2969 |

*(Exact unrounded statistics are saved in [`dataset_summary.csv`](outputs/tables/dataset_summary.csv).)*

![Articles per topic and article length](outputs/figures/01_eda.png)

*Articles per topic and article length*

![Business is most similar to tech and politics](outputs/figures/02_topic_similarity.png)

*Business is most similar to tech and politics (cosine similarity between mean TF-IDF topic vectors on the training set: business–tech 0.54, business–politics 0.52, while sport is 0.38–0.44 with all other topics)*

## Method
```mermaid
flowchart LR
    A[BBC articles] --> B[Remove duplicates]
    B --> C[Tokenise, remove stop words, stem]
    C --> D[80/20 split]
    D --> E[TF-IDF and PCA-100<br/>fitted on train]
    E --> F[K-Means and<br/>hierarchical clustering]
    F --> G[Map clusters to topics<br/>on train]
    G --> H[Evaluate on test]
    H --> I[Predict new articles]
```

| Step | Setting |
|---|---|
| Tokens | lower case, alphabetic (`[a-z]+`), at least 3 letters |
| Stop words / stemming | scikit-learn English list (`ENGLISH_STOP_WORDS`) / Porter (`PorterStemmer`) |
| TF-IDF | sublinear tf, `min_df=3`, `max_df=0.7` (7,357 features; 98.37% sparse on train) |
| PCA | 100 components (`svd_solver="arpack"`, 26.2% variance retained), then L2 normalisation |
| K-Means | `k=5`, `n_init=20`, `random_state=42` |
| Hierarchical | Ward (Euclidean), average (cosine), complete (cosine); test assignment via `NearestCentroid` |
| Split | 1,701 train / 426 test, unstratified `random_state=42` |

Implementation details across `src/`:
- **No label/data leakage:** TF-IDF (`src/preprocessing.py`), PCA, all clustering models (`src/models.py`), and the 1-to-1 Hungarian cluster-to-topic mapping (`scipy.optimize.linear_sum_assignment` in `src/evaluation.py`) are fitted **exclusively on the training split** and then applied to the test split.
- **L2 normalisation after PCA:** L2-normalising the 100-component PCA vectors ensures Euclidean distance behaves like cosine distance for clustering and inference.
- **Hierarchical prediction on test data:** Since `AgglomerativeClustering` has no `.predict()` method, test articles are assigned to the nearest training-cluster centroid via `NearestCentroid`.
- **Choosing `k` ([`choosing_k.csv`](outputs/tables/choosing_k.csv)):** Across `k = 2..10` on training PCA-100 features, the silhouette score rises from `0.046` (`k=2`) to `0.076` at `k=5` and flattens afterward (peaking at `0.082` at `k=9`), forming a knee at `k=5`.

![Silhouette has a knee at k = 5, with no clear peak](outputs/figures/03_choosing_k.png)

*Silhouette has a knee at k = 5, with no clear peak*

## Results
### Test set
| model | Accuracy | ARI | NMI | Silhouette | DaviesBouldin |
|---|---|---|---|---|---|
| K-Means (TF-IDF) | 0.951 | 0.883 | 0.868 | 0.016 | 6.468 |
| K-Means (PCA-100) | 0.962 | 0.910 | 0.889 | 0.109 | 2.666 |
| Hierarchical Ward | 0.951 | 0.881 | 0.867 | 0.108 | 2.698 |
| Hierarchical Average | 0.958 | 0.899 | 0.881 | 0.109 | 2.676 |
| Hierarchical Complete | 0.643 | 0.422 | 0.531 | 0.053 | 3.702 |

### Training set
| model | Accuracy | ARI | NMI | Silhouette | DaviesBouldin |
|---|---|---|---|---|---|
| K-Means (TF-IDF) | 0.969 | 0.928 | 0.898 | 0.016 | 7.141 |
| K-Means (PCA-100) | 0.966 | 0.922 | 0.890 | 0.076 | 3.345 |
| Hierarchical Ward | 0.924 | 0.826 | 0.802 | 0.069 | 3.541 |
| Hierarchical Average | 0.939 | 0.859 | 0.827 | 0.071 | 3.471 |
| Hierarchical Complete | 0.531 | 0.332 | 0.415 | 0.027 | 5.460 |

Full-precision metrics are saved in [`results_test.csv`](outputs/tables/results_test.csv) and [`results_train.csv`](outputs/tables/results_train.csv). Silhouette and Davies-Bouldin for K-Means (TF-IDF) are measured in a different feature space, so they are not comparable with the other rows. Lower Davies-Bouldin is better.

On the test set (426 articles), **K-Means (PCA-100)** assigns **410 articles correctly (96.2%, macro F1-score 0.961)** and recovers **sport completely (98/98, 100% recall)**. While K-Means on raw TF-IDF scores slightly higher on training data, PCA-100 generalizes better on the held-out test set. Complete linkage performs poorly (`0.643` test accuracy).

![Test accuracy, ARI and NMI](outputs/figures/04_model_comparison.png)

*Test accuracy, ARI and NMI*

![Confusion matrix of the main model](outputs/figures/05_confusion_matrix.png)

*Confusion matrix of the main model*

![True topics and K-Means clusters in two principal components](outputs/figures/06_pca_scatter.png)

*True topics and K-Means clusters in two principal components (business and tech overlap in 2D, though they separate cleanly across 100 components)*

![Ward dendrogram](outputs/figures/07_dendrogram.png)

*Ward dendrogram (random sample of 300 training articles, truncated to the last 30 merges)*

### Cluster profiles (training set)
Top words are computed with an unstemmed TF-IDF vectorizer (`do_stem=False`) on each training cluster for readability (saved in [`cluster_profiles.csv`](outputs/tables/cluster_profiles.csv)):

| topic | size | purity | top_words |
|---|---|---|---|
| business | 398 | 0.962 | company, market, firm, growth, year, shares, economy, bank |
| politics | 337 | 0.953 | labour, government, election, party, blair, minister, people, secretary |
| sport | 409 | 0.990 | game, win, cup, match, team, players, england, injury |
| tech | 263 | 0.962 | people, technology, users, use, software, mobile, digital, online |
| entertainment | 294 | 0.959 | film, best, awards, music, star, award, year, actor |

All 16 wrongly assigned test articles are listed in [`errors_test.csv`](outputs/tables/errors_test.csv); most involve overlapping topics such as business/politics (e.g., *"Call to overhaul UK state pension"*, *"Ban on forced retirement under 65"*) and business/tech (e.g., *"News Corp eyes video games market"*, *"BT offers equal access to rivals"*).

## Extra experiments
These go beyond the report (implemented in [`improve_pipeline.py`](improve_pipeline.py)). All use the same single split, so small differences should not decide which model is best.

### Other methods
Comparison against bigrams (`ngram_range=(1, 2)`), diagonal Gaussian Mixture Model (`n_init=10`), NMF (`init="nndsvda"`, `max_iter=500`) on TF-IDF, and LDA (`max_iter=30`) on `CountVectorizer` counts ([`extra_methods.csv`](outputs/tables/extra_methods.csv)):

| method | test_accuracy | test_ARI |
|---|---|---|
| K-Means PCA-100 (baseline) | 0.962 | 0.910 |
| K-Means with bigrams | 0.967 | 0.920 |
| Gaussian mixture PCA-100 | 0.932 | 0.843 |
| NMF topic model | 0.934 | 0.847 |
| LDA topic model | 0.775 | 0.612 |

Bigrams scored slightly above the baseline on this split. LDA was clearly weakest.

### Stability over 30 random starts (training ARI)
Single-initialisation runs (`n_init=1`, seeds `0..29`, saved in [`stability.csv`](outputs/tables/stability.csv)):

| model | mean | std | min | max |
|---|---|---|---|---|
| TF-IDF | 0.776 | 0.128 | 0.564 | 0.924 |
| PCA-100 | 0.849 | 0.117 | 0.615 | 0.926 |

### PCA components
Sensitivity of training ARI to the number of PCA components ([`pca_sensitivity.csv`](outputs/tables/pca_sensitivity.csv)):

| components | train_ARI |
|---|---|
| 2 | 0.594 |
| 5 | 0.906 |
| 10 | 0.920 |
| 50 | 0.914 |
| 100 | 0.922 |
| 200 | 0.928 |
| 300 | 0.923 |

![Results change little from 5 components upward](outputs/figures/08_pca_sensitivity.png)

*Results change little from 5 components upward*

### Preprocessing steps
Ablation across preprocessing stages on K-Means PCA-100 ([`preprocessing_ablation.csv`](outputs/tables/preprocessing_ablation.csv)):

| method | test_accuracy | test_ARI | vocabulary |
|---|---|---|---|
| Tokenise only | 0.955 | 0.892 | 10906 |
| + stop words | 0.967 | 0.920 | 10665 |
| + stemming | 0.962 | 0.910 | 7357 |

Stemming shrinks the vocabulary but did not raise accuracy on this split.

## Demo
Run the CLI predictor or the interactive Streamlit web app:
```bash
python -m src.predict "The striker scored twice as the club won the league match."
streamlit run app.py
```
Example CLI output:
```text
Topic: sport
  sport          distance 0.858
  entertainment  distance 1.078
  business       distance 1.109
  politics       distance 1.149
  tech           distance 1.157
```
- **`src/predict.py`:** Preprocesses the input text, projects it through the saved TF-IDF vectorizer and L2-normalised PCA-100 space, and prints the closest topic plus Euclidean distances to all five cluster centres (smaller is closer). Exits with a prompt if no known vocabulary tokens are found.
- **`app.py`:** Provides a Streamlit UI where you can paste an article, click **Find topic**, and view the assigned topic alongside sorted distances to each cluster centre. Every valid text is forced into one of the five BBC topics.

Both use the saved model bundle (`vectorizer`, `pca`, `kmeans`, `mapping`) in `outputs/models/news_clusterer.joblib`. If it fails to load because of a different library version, run `python run_pipeline.py` again.

## Limitations
- `k=5` relies partly on knowing the number of topics.
- BBC categories are well separated and the articles are old (2004–2005).
- TF-IDF ignores word order and synonyms.
- Each article gets only one topic, even if it fits two or none.
- Near-duplicates may remain, and test results come from one split.

### Possible improvements
- Use dense sentence/document embeddings to capture semantic similarity and synonyms.
- Apply topic models or soft clustering so mixed-topic articles can receive multiple topic weights.
- Repeat evaluation over multiple random splits or cross-validation, and validate on recent news corpora.

## Repository guide
| Location | Contents |
|---|---|
| [`run_pipeline.py`](run_pipeline.py) | Main experiment script generating tables, figures, and the saved model |
| [`improve_pipeline.py`](improve_pipeline.py) | Extra experiments (alternative models, 30-seed stability, PCA sensitivity, preprocessing ablation) |
| [`app.py`](app.py) | Streamlit web demo |
| [`src/`](src/) | Modular package: [`data.py`](src/data.py), [`preprocessing.py`](src/preprocessing.py), [`models.py`](src/models.py), [`evaluation.py`](src/evaluation.py), [`plots.py`](src/plots.py), [`predict.py`](src/predict.py) |
| [`notebooks/`](notebooks/) | Self-contained Jupyter notebook ([`news_clustering.ipynb`](notebooks/news_clustering.ipynb)) with outputs |
| [`data/`](data/) | Dataset download notes ([`data/README.md`](data/README.md)); `bbc.csv` is auto-downloaded here on first run (gitignored) |
| [`outputs/`](outputs/) | Generated [`figures/`](outputs/figures/) (8 PNGs), [`tables/`](outputs/tables/) (11 CSVs), and saved model (`models/news_clusterer.joblib`) |
| [`report/`](report/) | Case study report ([`News_Article_Clustering_Case_Study.pdf`](report/News_Article_Clustering_Case_Study.pdf)) |
| [`.devcontainer/`](.devcontainer/) | GitHub Codespaces / VS Code dev container setup ([`devcontainer.json`](.devcontainer/devcontainer.json)) |
| [`requirements.txt`](requirements.txt) | Python package dependencies |
| [`.gitignore`](.gitignore) | Excludes virtual environments, caches, downloaded CSVs, and scratch notebook exports |
