import pandas as pd

from src.prioritization import prioritize_themes


def test_prioritization_outputs_priority():
    df = pd.DataFrame(
        {
            "theme": ["A", "A", "B"],
            "sentiment": ["negative", "neutral", "negative"],
            "date": ["2026-01-01", "2026-01-05", "2026-01-02"],
            "cleaned_text": ["app crash", "slow performance", "login fails"],
            "customer_segment": ["enterprise", "smb", "enterprise"],
        }
    )
    theme_df = prioritize_themes(df)
    assert "priority" in theme_df.columns
    assert len(theme_df) == 2
