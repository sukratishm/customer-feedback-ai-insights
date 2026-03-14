"""Prioritization logic for themes."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import AppConfig, DEFAULT_CONFIG


PRIORITY_BUCKETS = [
    (0.75, "Fix now"),
    (0.55, "Explore next"),
    (0.35, "Monitor"),
    (0.0, "Nice-to-have"),
]


def _severity_score(text: str, severity_keywords: Dict[str, float]) -> float:
    if not text:
        return 0.0
    score = 0.0
    lowered = text.lower()
    for word, weight in severity_keywords.items():
        if word in lowered:
            score = max(score, weight)
    return score


def _recency_score(dates: pd.Series) -> float:
    dates = pd.to_datetime(dates, errors="coerce")
    if dates.notna().sum() == 0:
        return 0.0
    max_date = dates.max()
    deltas = (max_date - dates).dt.days
    deltas = deltas.fillna(deltas.max())
    scaled = 1 - (deltas / max(deltas.max(), 1))
    return float(scaled.mean())


def _segment_weight(segments: pd.Series, weights: Dict[str, float]) -> float:
    if segments.isna().all():
        return 1.0
    values = segments.fillna("").str.lower()
    mapped = values.map(lambda x: weights.get(x, 1.0))
    return float(mapped.mean())


def prioritize_themes(df: pd.DataFrame, config: AppConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Compute priority scores per theme."""
    if df.empty:
        return pd.DataFrame()

    grouped = df.groupby("theme")
    theme_counts = grouped.size().rename("count")
    total = theme_counts.sum()

    freq = (theme_counts / max(total, 1)).rename("frequency")
    neg_share = grouped["sentiment"].apply(lambda x: (x == "negative").mean()).rename("neg_share")
    recency = grouped["date"].apply(_recency_score).rename("recency")
    severity = grouped["cleaned_text"].apply(
        lambda x: np.mean([_severity_score(t, config.severity_keywords) for t in x])
    ).rename("severity")
    segment = grouped["customer_segment"].apply(lambda x: _segment_weight(x, config.segment_weights)).rename(
        "segment_weight"
    )

    score = (
        freq * 0.4
        + neg_share * 0.25
        + recency * 0.2
        + severity * 0.1
        + (segment - 1.0) * 0.05
    ).rename("priority_score")

    theme_df = pd.concat([theme_counts, freq, neg_share, recency, severity, segment, score], axis=1)

    def bucket(s: float) -> str:
        for threshold, label in PRIORITY_BUCKETS:
            if s >= threshold:
                return label
        return "Nice-to-have"

    theme_df["priority"] = theme_df["priority_score"].map(bucket)
    theme_df = theme_df.sort_values("priority_score", ascending=False)
    return theme_df
