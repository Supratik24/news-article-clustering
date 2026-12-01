"""Tokenization, stop-word removal, stemming, TF-IDF and PCA."""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import SEED

_stemmer = PorterStemmer()
_stem = lru_cache(maxsize=None)(_stemmer.stem)


def preprocess(text, remove_stop=True, do_stem=True):
    tokens = [t for t in re.findall(r"[a-z]+", text.lower()) if len(t) > 2]
    if remove_stop:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    if do_stem:
        tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)


def fit_features(train_docs, n_components=100, ngram_range=(1, 1)):
    """Fit TF-IDF and PCA on training documents only. Returns (vec, pca, X, Z)."""
    vec = TfidfVectorizer(min_df=3, max_df=0.7, sublinear_tf=True, ngram_range=ngram_range)
    X = vec.fit_transform(train_docs)
    pca = PCA(n_components=n_components, random_state=SEED, svd_solver="arpack")
    Z = normalize(pca.fit_transform(X))
    return vec, pca, X, Z


def transform(docs, vec, pca):
    X = vec.transform(docs)
    return X, normalize(pca.transform(X))
