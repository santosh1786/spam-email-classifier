"""Spam Detection model implementation."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import numpy as np


class TextClassifier:
    """Text classification using TF-IDF and ML models."""

    def __init__(self, model_type="logistic"):
        if model_type == "naive_bayes":
            estimator = MultinomialNB()
        else:
            estimator = LogisticRegression(max_iter=1000, random_state=42)

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("clf", estimator),
        ])

    def train(self, texts: list, labels: list):
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list) -> np.ndarray:
        return self.pipeline.predict(texts)

    def evaluate(self, texts: list, labels: list) -> str:
        predictions = self.predict(texts)
        return classification_report(labels, predictions)


def get_top_features(pipeline, n=20):
    """Extract top features from the trained pipeline."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()
    if hasattr(clf, "coef_"):
        top_indices = np.argsort(np.abs(clf.coef_[0]))[-n:]
        return [feature_names[i] for i in top_indices]
    return []
