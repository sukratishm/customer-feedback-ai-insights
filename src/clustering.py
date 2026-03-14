"""Clustering utilities for feedback themes."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .config import AppConfig, DEFAULT_CONFIG


def cluster_embeddings(
    embeddings: np.ndarray, config: AppConfig = DEFAULT_CONFIG
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Cluster embeddings into themes using HDBSCAN with fallback."""
    meta: Dict[str, str] = {}
    if embeddings.shape[0] == 0:
        return np.array([]), meta
    if embeddings.shape[0] < 5:
        return np.arange(embeddings.shape[0]), {"method": "trivial"}

    try:
        import hdbscan

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=config.hdbscan_min_cluster_size,
            min_samples=config.hdbscan_min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(embeddings)
        meta["method"] = "hdbscan"
        return labels, meta
    except Exception:
        meta["method"] = "agglomerative"
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics.pairwise import cosine_distances

        distances = cosine_distances(embeddings)
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=config.clustering_distance_threshold,
        )
        labels = clusterer.fit_predict(distances)
        return labels, meta
