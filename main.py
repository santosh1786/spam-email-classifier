"""Spam Email Classifier - Main entry point."""

from src.preprocess import preprocess_corpus
from src.model import TextClassifier
from sklearn.model_selection import train_test_split
import pandas as pd


def main(data_path: str = "data/dataset.csv"):
    print("=== Spam Detection Pipeline ===")

    df = pd.read_csv(data_path)
    texts = preprocess_corpus(df["text"].tolist())
    labels = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    classifier = TextClassifier(model_type="logistic")
    classifier.train(X_train, y_train)
    report = classifier.evaluate(X_test, y_test)
    print(report)


if __name__ == "__main__":
    main()
