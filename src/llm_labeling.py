"""Optional LLM-based labeling interface."""
from __future__ import annotations

from typing import Callable, Dict, List

import pandas as pd


class LLMLabelerUnavailable(Exception):
    """Raised when LLM labeling is requested but no labeler is configured."""


def label_clusters_with_llm(
    df: pd.DataFrame,
    cluster_ids: List[int],
    llm_labeler: Callable[[List[str]], str] | None,
) -> Dict[int, str]:
    """Label clusters using a provided LLM labeler callable.

    The callable should accept a list of representative texts and return a short label.
    """
    if llm_labeler is None:
        raise LLMLabelerUnavailable("LLM labeling enabled, but no labeler callable provided.")

    label_map: Dict[int, str] = {}
    for cluster_id in cluster_ids:
        cluster_df = df[df["cluster_id"] == cluster_id]
        examples = cluster_df["cleaned_text"].head(8).tolist()
        label_map[cluster_id] = llm_labeler(examples)
    return label_map
