"""Text preprocessing for spam detection."""

import re
import string


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Simple whitespace tokenizer with filtering."""
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 2]
    return tokens


def remove_stopwords(tokens: list, stopwords: set) -> list:
    return [t for t in tokens if t not in stopwords]


def preprocess_corpus(texts: list) -> list:
    """Full preprocessing pipeline for a list of texts."""
    processed = []
    for text in texts:
        cleaned = clean_text(text)
        tokens = tokenize(cleaned)
        processed.append(" ".join(tokens))
    return processed
