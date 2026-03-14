"""Evaluation utilities for synthetic ground truth."""
from __future__ import annotations

from typing import Dict

import pandas as pd
from sklearn.metrics import adjusted_rand_score, homogeneity_score, completeness_score, normalized_mutual_info_score


def evaluate_clustering(df: pd.DataFrame) -> Dict[str, float]:
    """Compute clustering quality metrics when ground_truth is present."""
    if "ground_truth" not in df.columns or df["ground_truth"].isna().all():
        return {}

    truth = df["ground_truth"].fillna("unknown")
    labels = df["cluster_id"].fillna(-1)

    return {
        "adjusted_rand": adjusted_rand_score(truth, labels),
        "nmi": normalized_mutual_info_score(truth, labels),
        "homogeneity": homogeneity_score(truth, labels),
        "completeness": completeness_score(truth, labels),
    }
