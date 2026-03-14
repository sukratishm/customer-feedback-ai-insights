import pandas as pd

from src.preprocess import clean_feedback, normalize_text


def test_normalize_text():
    assert normalize_text("  Hello   world ") == "Hello world"


def test_clean_feedback_removes_short():
    df = pd.DataFrame({"text": ["ok", "", "Valid feedback"]})
    cleaned, warnings = clean_feedback(df)
    assert len(cleaned) == 1
    assert "Removed" in warnings[0]
    assert "cleaned_text" in cleaned.columns
