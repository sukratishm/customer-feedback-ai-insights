"""Data ingestion utilities for CSV and pasted text."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import pandas as pd

REQUIRED_COLUMNS = ["text"]
OPTIONAL_COLUMNS = ["id", "date", "source", "customer_segment", "rating"]
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS


@dataclass
class IngestionResult:
    df: pd.DataFrame
    warnings: List[str]


def ingest_csv(file_like) -> IngestionResult:
    """Ingest a CSV file into a normalized DataFrame."""
    warnings: List[str] = []
    df = pd.read_csv(file_like)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
            warnings.append(f"Added missing optional column: {col}")

    df = df[ALL_COLUMNS]
    return IngestionResult(df=df, warnings=warnings)


def ingest_pasted_text(lines: Iterable[str], source: Optional[str] = None) -> IngestionResult:
    """Convert pasted text lines into a DataFrame."""
    records = []
    for idx, line in enumerate(lines, start=1):
        text = str(line).strip()
        records.append(
            {
                "id": f"paste-{idx}",
                "date": pd.NA,
                "source": source or "pasted",
                "customer_segment": pd.NA,
                "rating": pd.NA,
                "text": text,
            }
        )
    df = pd.DataFrame.from_records(records, columns=ALL_COLUMNS)
    return IngestionResult(df=df, warnings=[])
