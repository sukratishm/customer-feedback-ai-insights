"""Sentiment analysis utilities."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


analyzer = SentimentIntensityAnalyzer()


def classify_sentiment(text: str) -> Tuple[str, float]:
    """Classify sentiment using VADER."""
    if not text:
        return "neutral", 0.0
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]
    if compound <= -0.2:
        return "negative", compound
    if compound >= 0.2:
        return "positive", compound
    return "neutral", compound


def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment label and score columns."""
    df = df.copy()
    labels = []
    scores = []
    for text in df["cleaned_text"].fillna(""):
        label, score = classify_sentiment(text)
        labels.append(label)
        scores.append(score)
    df["sentiment"] = labels
    df["sentiment_score"] = scores
    return df
