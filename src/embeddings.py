"""Embedding generation with caching."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from joblib import dump, load

from .config import AppConfig, DEFAULT_CONFIG

CACHE_DIR = Path(".cache/embeddings")


def _hash_texts(texts: List[str], model_name: str) -> str:
    joined = "\n".join(texts) + f"|{model_name}"
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def generate_embeddings(
    df: pd.DataFrame, config: AppConfig = DEFAULT_CONFIG, cache: bool = True
) -> np.ndarray:
    """Generate embeddings for cleaned_text using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    texts = df["cleaned_text"].fillna("").tolist()
    model = SentenceTransformer(config.embedding_model_name)

    cache_key = _hash_texts(texts, config.embedding_model_name)
    cache_path = CACHE_DIR / f"{cache_key}.joblib"

    if cache and cache_path.exists():
        return load(cache_path)

    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)

    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        dump(embeddings, cache_path)

    return embeddings
