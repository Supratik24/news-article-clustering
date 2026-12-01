"""Assign a new article to a topic.

python -m src.predict "The striker scored twice in the final."
"""
import os
import sys

import joblib
from sklearn.preprocessing import normalize

from .preprocessing import preprocess

MODEL = os.path.join(os.path.dirname(__file__), "..", "outputs", "models", "news_clusterer.joblib")


def load_model(path=MODEL):
    if not os.path.exists(path):
        raise FileNotFoundError("Model not found. Run: python run_pipeline.py")
    return joblib.load(path)


def predict(text, model):
    """Return (topic, {topic: distance to cluster centre}), or (None, {}) if no known words."""
    X = model["vectorizer"].transform([preprocess(text)])
    if X.nnz == 0:
        return None, {}
    z = normalize(model["pca"].transform(X))
    distances = model["kmeans"].transform(z)[0]
    by_topic = {model["mapping"][i]: float(d) for i, d in enumerate(distances)}
    return min(by_topic, key=by_topic.get), by_topic


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m src.predict "article text"')
    topic, distances = predict(" ".join(sys.argv[1:]), load_model())
    if topic is None:
        sys.exit("No known words in the text. Try a longer English news sentence.")
    print("Topic:", topic)
    for name, d in sorted(distances.items(), key=lambda kv: kv[1]):
        print(f"  {name:14s} distance {d:.3f}")
