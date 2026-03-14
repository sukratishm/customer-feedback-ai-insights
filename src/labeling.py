"""Theme labeling using heuristics and TF-IDF terms."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

THEME_KEYWORDS = [
    (re.compile(r"dark mode"), "Dark mode requests"),
    (re.compile(r"mobile|ios|android"), "Mobile experience issues"),
    (re.compile(r"login|signin|sign in|auth|sso"), "Login and SSO problems"),
    (re.compile(r"performance|slow|lag|latency"), "Slow performance"),
    (re.compile(r"dashboard|report"), "Dashboard and reporting gaps"),
    (re.compile(r"integration|api|webhook|zapier|slack|jira"), "Integration requests"),
    (re.compile(r"price|pricing|cost|expensive|billing|invoice"), "Pricing and billing concerns"),
    (re.compile(r"bug|error|crash|broken|fail"), "Product bugs and errors"),
    (re.compile(r"search|filter|sort"), "Search and filtering improvements"),
    (re.compile(r"export|csv|download"), "Export and data access requests"),
]


def _label_from_terms(terms: List[str], examples: List[str]) -> str:
    joined = " ".join(terms + examples).lower()
    for pattern, label in THEME_KEYWORDS:
        if pattern.search(joined):
            return label

    if terms:
        top_terms = " ".join(terms[:3])
        return top_terms.title()
    return "Other feedback"


def label_clusters(df: pd.DataFrame, labels: np.ndarray) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """Assign human-readable labels to clusters."""
    df = df.copy()
    df["cluster_id"] = labels

    if len(df) == 0:
        return df, {}

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    tfidf = vectorizer.fit_transform(df["cleaned_text"].fillna(""))
    terms = np.array(vectorizer.get_feature_names_out())

    label_map: Dict[int, str] = {}

    for cluster_id in sorted(df["cluster_id"].unique()):
        if cluster_id == -1:
            label_map[cluster_id] = "Other / Unclustered"
            continue

        mask = (df["cluster_id"] == cluster_id).to_numpy()
        cluster_tfidf = tfidf[mask]
        mean_scores = np.asarray(cluster_tfidf.mean(axis=0)).ravel()
        top_indices = mean_scores.argsort()[::-1][:8]
        top_terms = [t for t in terms[top_indices] if len(t) > 2]

        examples = df.loc[mask, "cleaned_text"].head(5).tolist()
        label = _label_from_terms(top_terms, examples)
        label_map[cluster_id] = label

    df["theme"] = df["cluster_id"].map(label_map)
    return df, label_map
