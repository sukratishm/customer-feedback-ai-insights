"""Reporting and export utilities."""
from __future__ import annotations

from typing import List

import pandas as pd


def _top_themes(theme_df: pd.DataFrame, n: int = 5) -> List[str]:
    if theme_df.empty:
        return []
    return theme_df.head(n).index.tolist()


def build_markdown_report(df: pd.DataFrame, theme_df: pd.DataFrame) -> str:
    """Build a markdown report for export."""
    total = len(df)
    unique_themes = df["theme"].nunique() if "theme" in df.columns else 0
    neg_pct = (df["sentiment"] == "negative").mean() * 100 if "sentiment" in df.columns else 0

    top_themes = _top_themes(theme_df, 5)

    lines = [
        "# Customer Feedback Analyzer Report",
        "",
        f"Total feedback entries: **{total}**",
        f"Unique themes: **{unique_themes}**",
        f"Negative sentiment: **{neg_pct:.1f}%**",
        "",
        "## Top Themes",
    ]
    for theme in top_themes:
        theme_row = theme_df.loc[theme]
        lines.append(
            f"- **{theme}** — {theme_row['count']} mentions, {theme_row['priority']} (score {theme_row['priority_score']:.2f})"
        )

    lines.append("")
    lines.append("## Roadmap Recommendations")

    if not theme_df.empty:
        quick_wins = theme_df[theme_df["priority"] == "Fix now"].head(5).index.tolist()
        risks = theme_df.sort_values(["neg_share", "severity"], ascending=False).head(5).index.tolist()
        opportunities = theme_df.sort_values(["frequency", "neg_share"], ascending=[False, True]).head(5).index.tolist()

        lines.append("### Quick Wins")
        for item in quick_wins:
            lines.append(f"- {item}")

        lines.append("### Major Risks")
        for item in risks:
            lines.append(f"- {item}")

        lines.append("### Strategic Opportunities")
        for item in opportunities:
            lines.append(f"- {item}")

    lines.append("")
    lines.append("## Theme Evidence")

    for theme, group in df.groupby("theme"):
        lines.append(f"### {theme}")
        examples = group["original_text"].dropna().head(5).tolist()
        for quote in examples:
            lines.append(f"> {quote}")
        lines.append("")

    return "\n".join(lines)


def build_executive_summary(df: pd.DataFrame, theme_df: pd.DataFrame) -> str:
    """Create a short executive summary for export."""
    total = len(df)
    neg_pct = (df["sentiment"] == "negative").mean() * 100 if "sentiment" in df.columns else 0
    top_themes = _top_themes(theme_df, 3)

    lines = [
        "# Executive Summary",
        "",
        f"Total feedback analyzed: **{total}**",
        f"Negative sentiment: **{neg_pct:.1f}%**",
        "",
        "## Top Themes",
    ]
    for theme in top_themes:
        count = int(theme_df.loc[theme, "count"])
        lines.append(f"- {theme} ({count} mentions)")
    return "\n".join(lines)


def export_clustered_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def export_markdown(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
