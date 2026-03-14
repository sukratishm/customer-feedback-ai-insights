"""Pipeline orchestration helpers."""
from __future__ import annotations

from typing import Callable, Dict

import pandas as pd

from .clustering import cluster_embeddings
from .config import AppConfig, DEFAULT_CONFIG
from .dedupe import dedupe_feedback
from .embeddings import generate_embeddings
from .labeling import label_clusters
from .llm_labeling import LLMLabelerUnavailable, label_clusters_with_llm
from .preprocess import clean_feedback, parse_dates
from .prioritization import prioritize_themes
from .sentiment import add_sentiment

FEATURE_KEYWORDS = ["request", "feature", "add", "please", "would love", "need", "enable", "support"]
PRAISE_KEYWORDS = ["love", "great", "fantastic", "awesome", "thanks", "amazing", "good job"]


def classify_request_type(text: str) -> str:
    lowered = (text or "").lower()
    if any(k in lowered for k in PRAISE_KEYWORDS):
        return "praise"
    if any(k in lowered for k in FEATURE_KEYWORDS):
        return "feature_request"
    return "pain_point"


def run_pipeline(
    df: pd.DataFrame,
    config: AppConfig = DEFAULT_CONFIG,
    llm_labeler: Callable[[list[str]], str] | None = None,
) -> Dict[str, pd.DataFrame]:
    """Run the full analysis pipeline."""
    df = parse_dates(df)
    df, clean_warnings = clean_feedback(df, config)
    df, dedupe_warnings = dedupe_feedback(df, config)

    if df.empty:
        return {
            "feedback": df,
            "themes": pd.DataFrame(),
            "warnings": pd.DataFrame({"warning": clean_warnings + dedupe_warnings}),
        }

    embeddings = generate_embeddings(df, config)
    labels, _meta = cluster_embeddings(embeddings, config)
    df, label_map = label_clusters(df, labels)

    if config.use_llm_labeler:
        try:
            cluster_ids = sorted(df["cluster_id"].unique())
            llm_labels = label_clusters_with_llm(df, cluster_ids, llm_labeler)
            df["theme"] = df["cluster_id"].map(llm_labels).fillna(df["theme"])
        except LLMLabelerUnavailable:
            pass

    df = add_sentiment(df)
    df["request_type"] = df["cleaned_text"].map(classify_request_type)

    theme_df = prioritize_themes(df, config)
    theme_df["theme"] = theme_df.index

    return {
        "feedback": df,
        "themes": theme_df.reset_index(drop=True),
        "warnings": pd.DataFrame({"warning": clean_warnings + dedupe_warnings}),
    }


def compute_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment trends over time."""
    if df.empty or df["date"].isna().all():
        return pd.DataFrame()

    trend = (
        df.dropna(subset=["date"])
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .groupby([pd.Grouper(key="date", freq="W"), "sentiment"])
        .size()
        .reset_index(name="count")
    )
    return trend


def theme_details(df: pd.DataFrame, theme: str) -> Dict[str, pd.DataFrame]:
    """Gather details for a specific theme."""
    subset = df[df["theme"] == theme].copy()
    if subset.empty:
        return {}

    quotes = subset["original_text"].head(10).to_frame(name="quote")
    sources = subset["source"].value_counts().reset_index()
    sources.columns = ["source", "count"]

    segments = subset["customer_segment"].value_counts().reset_index()
    segments.columns = ["segment", "count"]

    trend = (
        subset.dropna(subset=["date"])
        .assign(date=lambda x: pd.to_datetime(x["date"]))
        .groupby([pd.Grouper(key="date", freq="W")])
        .size()
        .reset_index(name="count")
    )

    return {
        "quotes": quotes,
        "sources": sources,
        "segments": segments,
        "trend": trend,
    }
