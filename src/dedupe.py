"""Deduplication for near-identical feedback entries."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import AppConfig, DEFAULT_CONFIG


def dedupe_feedback(df: pd.DataFrame, config: AppConfig = DEFAULT_CONFIG) -> Tuple[pd.DataFrame, List[str]]:
    """Remove near-duplicate feedback rows using TF-IDF cosine similarity."""
    df = df.copy()
    warnings: List[str] = []

    if len(df) < 2:
        return df, warnings

    texts = df["cleaned_text"].fillna("").tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf = vectorizer.fit_transform(texts)
    sim = cosine_similarity(tfidf)

    to_drop = set()
    for i in range(len(df)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(df)):
            if sim[i, j] >= config.dedupe_similarity_threshold:
                to_drop.add(j)

    if to_drop:
        df = df.drop(df.index[list(to_drop)]).reset_index(drop=True)
        warnings.append(f"Removed {len(to_drop)} near-duplicate entries")

    return df, warnings
