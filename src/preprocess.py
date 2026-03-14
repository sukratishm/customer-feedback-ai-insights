"""Cleaning and normalization utilities."""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from .config import AppConfig, DEFAULT_CONFIG


def normalize_text(text: str) -> str:
    """Normalize whitespace and lowercase text."""
    if text is None:
        return ""
    return " ".join(str(text).split()).strip()


def clean_feedback(df: pd.DataFrame, config: AppConfig = DEFAULT_CONFIG) -> Tuple[pd.DataFrame, List[str]]:
    """Clean and normalize feedback rows."""
    warnings: List[str] = []
    df = df.copy()
    df["original_text"] = df["text"].astype(str)
    df["cleaned_text"] = df["text"].astype(str).map(normalize_text).str.lower()

    before = len(df)
    df = df[df["cleaned_text"].str.len() >= config.min_text_length]
    removed = before - len(df)
    if removed:
        warnings.append(f"Removed {removed} empty/short entries")

    return df, warnings


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date column if present."""
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df
