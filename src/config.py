"""Configuration and default settings for the app."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AppConfig:
    min_text_length: int = 3
    max_sample_quotes: int = 6
    embedding_model_name: str = "all-MiniLM-L6-v2"
    hdbscan_min_cluster_size: int = 12
    hdbscan_min_samples: int = 5
    clustering_distance_threshold: float = 0.75
    dedupe_similarity_threshold: float = 0.92

    use_llm_labeler: bool = False

    sentiment_labels: List[str] = None

    severity_keywords: Dict[str, float] = None
    segment_weights: Dict[str, float] = None

    def __post_init__(self) -> None:
        if self.sentiment_labels is None:
            object.__setattr__(self, "sentiment_labels", ["negative", "neutral", "positive"])
        if self.severity_keywords is None:
            object.__setattr__(
                self,
                "severity_keywords",
                {
                    "crash": 1.0,
                    "down": 0.9,
                    "outage": 1.0,
                    "broken": 0.8,
                    "blocked": 0.9,
                    "can't": 0.7,
                    "cannot": 0.7,
                    "slow": 0.5,
                    "lag": 0.5,
                    "bug": 0.6,
                    "error": 0.7,
                    "fail": 0.7,
                    "refund": 0.6,
                    "cancel": 0.6,
                    "churn": 0.8,
                },
            )
        if self.segment_weights is None:
            object.__setattr__(
                self,
                "segment_weights",
                {
                    "enterprise": 1.2,
                    "mid-market": 1.1,
                    "smb": 1.0,
                    "startup": 1.0,
                    "consumer": 0.9,
                },
            )


DEFAULT_CONFIG = AppConfig()
