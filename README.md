# News Article Clustering

Machine Learning case study (BAI503), Department of AI & ML, BMS Institute of Technology and Management, 2026-27.

**Team:** Prajwal (1BY24AI106), Supratik Sangram (1TD24AI173)
**Guide:** Dr. Deepak D J, Associate Professor

News articles are grouped into five topics using only their text. K-Means on 100 principal components assigned **410 of 426 test articles (96.2%)** to the correct topic. Labels are used only to evaluate the clusters.

## Contents
- [Quick start](#quick-start)
- [Dataset](#dataset-and-exploratory-analysis)
- [Method](#method)
- [Results](#results)
- [Extra experiments](#extra-experiments)
- [Demo](#demo)
- [Limitations](#limitations)
- [Repository guide](#repository-guide)

## Quick start
**Codespaces:** click **Code > Codespaces > Create codespace on main** and wait for the packages to install.

**Local:**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Then run:
```bash
python run_pipeline.py           # main experiment: tables, figures, model
python improve_pipeline.py       # extra experiments
jupyter notebook notebooks/news_clustering.ipynb
```
The first run downloads the dataset, so it needs internet. Saved results were produced with Python 3.13 and scikit-learn 1.9.1.

## Dataset and exploratory analysis
2,225 BBC articles (2004-2005); 98 exact duplicates are removed, leaving 2,127. The code uses a [CSV copy on GitHub](https://github.com/suraj-deshmukh/BBC-Dataset-News-Classification). The assigned listing is on [Kaggle](https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification); the two were not compared file by file. Original source: D. Greene and P. Cunningham, ICML 2006. Article text is copyright of the BBC and is not redistributed here.

| label | count | mean | median | min | max |
|---|---|---|---|---|---|
| business | 503 | 329 | 297 | 140 | 891 |
| entertainment | 369 | 333 | 262 | 143 | 3482 |
| politics | 403 | 456 | 439 | 89 | 4432 |
| sport | 505 | 331 | 291 | 114 | 1662 |
| tech | 347 | 513 | 460 | 162 | 2969 |

![Articles per topic and article length](outputs/figures/01_eda.png)

*Articles per topic and article length*

![Business is most similar to tech and politics](outputs/figures/02_topic_similarity.png)

*Business is most similar to tech and politics*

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
| Tokens | lower case, alphabetic, at least 3 letters |
| Stop words / stemming | scikit-learn English list / Porter |
| TF-IDF | sublinear tf, min_df=3, max_df=0.7 (7,357 features) |
| PCA | 100 components, then L2 normalisation |
| K-Means | k=5, n_init=20, random_state=42 |
| Hierarchical | Ward, average (cosine), complete (cosine) |
| Split | 1,701 train / 426 test, random_state=42 |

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

Silhouette and Davies-Bouldin for K-Means (TF-IDF) are measured in a different feature space, so they are not comparable with the other rows. Lower Davies-Bouldin is better.

![Test accuracy, ARI and NMI](outputs/figures/04_model_comparison.png)

*Test accuracy, ARI and NMI*

![Confusion matrix of the main model](outputs/figures/05_confusion_matrix.png)

*Confusion matrix of the main model*

![True topics and K-Means clusters in two principal components](outputs/figures/06_pca_scatter.png)

*True topics and K-Means clusters in two principal components*

![Ward dendrogram](outputs/figures/07_dendrogram.png)

*Ward dendrogram*

### Cluster profiles (training set)
| topic | size | purity | top_words |
|---|---|---|---|
| business | 398 | 0.962 | company, market, firm, growth, year, shares, economy, bank |
| politics | 337 | 0.953 | labour, government, election, party, blair, minister, people, secretary |
| sport | 409 | 0.990 | game, win, cup, match, team, players, england, injury |
| tech | 263 | 0.962 | people, technology, users, use, software, mobile, digital, online |
| entertainment | 294 | 0.959 | film, best, awards, music, star, award, year, actor |

Wrongly assigned test articles are listed in [errors_test.csv](outputs/tables/errors_test.csv).

## Extra experiments
These go beyond the report. All use the same single split, so small differences should not decide which model is best.

### Other methods
| method | test_accuracy | test_ARI |
|---|---|---|
| K-Means PCA-100 (baseline) | 0.962 | 0.910 |
| K-Means with bigrams | 0.967 | 0.920 |
| Gaussian mixture PCA-100 | 0.932 | 0.843 |
| NMF topic model | 0.934 | 0.847 |
| LDA topic model | 0.775 | 0.612 |

Bigrams scored slightly above the baseline on this split. LDA was clearly weakest.

### Stability over 30 random starts (training ARI)
| model | mean | std | min | max |
|---|---|---|---|---|
| TF-IDF | 0.776 | 0.128 | 0.564 | 0.924 |
| PCA-100 | 0.849 | 0.117 | 0.615 | 0.926 |

### PCA components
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
| method | test_accuracy | test_ARI | vocabulary |
|---|---|---|---|
| Tokenise only | 0.955 | 0.892 | 10906 |
| + stop words | 0.967 | 0.920 | 10665 |
| + stemming | 0.962 | 0.910 | 7357 |

Stemming shrinks the vocabulary but did not raise accuracy on this split.

## Demo
```bash
python -m src.predict "The striker scored twice as the club won the league match."
streamlit run app.py
```
Both use the saved model in `outputs/models/`. If it fails to load because of a different library version, run `python run_pipeline.py` again.

## Limitations
- k=5 relies partly on knowing the number of topics.
- BBC categories are well separated and the articles are old.
- TF-IDF ignores word order and synonyms.
- Each article gets only one topic, even if it fits two or none.
- Near-duplicates may remain, and test results come from one split.

## Repository guide
| Location | Contents |
|---|---|
| `notebooks/` | Jupyter notebook with outputs |
| `src/` | data, preprocessing, models, evaluation, plots, prediction |
| `run_pipeline.py` | main experiment |
| `improve_pipeline.py` | extra experiments |
| `app.py` | Streamlit demo |
| `outputs/` | figures, tables and saved model |
| `report/` | case study report (PDF) |
| `.devcontainer/` | Codespaces setup |
