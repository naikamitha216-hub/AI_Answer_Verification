"""
Feature Extraction for Descriptive Answer Grading.

Extracts numerical features from:
    - Answer key
    - Student answer

Features:
    1. Word matching
    2. Keyword coverage
    3. MiniLM semantic similarity
    4. Answer length ratio
    5. Student answer word count
    6. Answer key word count
"""

import re
import numpy as np

from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

FEATURE_COLUMNS = [
    "word_match",
    "keyword_coverage",
    "semantic_similarity",
    "length_ratio",
    "student_word_count",
    "key_word_count"
]

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "for", "by", "with", "and", "or", "but",
    "that", "this", "these", "those", "it", "its",
    "as", "from", "into", "than", "then", "so",
    "which", "who", "what", "when", "where",
    "why", "how", "do", "does", "did", "can",
    "could", "should", "would", "may", "might",
    "will", "shall", "has", "have", "had"
}


def tokenize(text):
    """Convert text into lowercase word tokens."""

    return re.findall(r"[a-z0-9]+", str(text).lower())


def content_words(text):
    """Remove common stopwords."""

    return [
        word for word in tokenize(text)
        if word not in STOPWORDS
    ]


@lru_cache(maxsize=1)
def load_minilm():
    """Load MiniLM once and reuse it."""

    return SentenceTransformer(MODEL_NAME)


def calculate_word_match(answer_key, student_answer):
    """
    Calculate unique-word overlap.

    Denominator: unique words in the answer key.
    """

    key_words = set(tokenize(answer_key))
    student_words = set(tokenize(student_answer))

    if not key_words:
        return 0.0

    matched = key_words.intersection(student_words)

    return len(matched) / len(key_words)


def calculate_keyword_coverage(answer_key, student_answer):
    """
    Calculate answer-key content-word coverage.
    """

    key_words = set(content_words(answer_key))
    student_words = set(content_words(student_answer))

    if not key_words:
        return 0.0

    matched = key_words.intersection(student_words)

    return len(matched) / len(key_words)


def calculate_semantic_similarity(answer_key, student_answer):
    """
    Calculate MiniLM cosine similarity.
    """

    model = load_minilm()

    embeddings = model.encode(
        [answer_key, student_answer],
        normalize_embeddings=True
    )

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return float(np.clip(similarity, -1.0, 1.0))


def extract_features(answer_key, student_answer):
    """
    Extract all six numerical features.
    """

    key_words = tokenize(answer_key)
    student_words = tokenize(student_answer)

    word_match = calculate_word_match(
        answer_key,
        student_answer
    )

    keyword_coverage = calculate_keyword_coverage(
        answer_key,
        student_answer
    )

    semantic_similarity = calculate_semantic_similarity(
        answer_key,
        student_answer
    )

    key_count = len(key_words)
    student_count = len(student_words)

    length_ratio = (
        student_count / key_count
        if key_count > 0 else 0.0
    )

    return {
        "word_match": word_match,
        "keyword_coverage": keyword_coverage,
        "semantic_similarity": semantic_similarity,
        "length_ratio": length_ratio,
        "student_word_count": student_count,
        "key_word_count": key_count
    }


def extract_dataset_features(data):
    """
    Extract features for every dataset row.
    """

    rows = []

    for _, row in data.iterrows():

        features = extract_features(
            row["answer_key"],
            row["student_answer"]
        )

        rows.append(features)

    import pandas as pd

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


if __name__ == "__main__":

    answer_key = (
        "Photosynthesis is the process by which "
        "plants prepare food using sunlight."
    )

    student_answer = (
        "Plants use sunlight to prepare their food."
    )

    result = extract_features(
        answer_key,
        student_answer
    )

    print("\nFEATURE EXTRACTION RESULT")
    print("-" * 40)

    for name, value in result.items():
        print(f"{name}: {value}")
