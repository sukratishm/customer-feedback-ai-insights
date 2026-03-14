# Customer Feedback Analyzer

A Streamlit MVP for product managers to analyze large volumes of customer feedback, uncover themes, track sentiment, and generate evidence-backed roadmap recommendations.

## Features
- CSV upload or pasted text ingestion
- Embeddings + clustering to identify themes
- Theme labeling with product-friendly names
- Sentiment analysis and trends over time
- Prioritized roadmap recommendations
- Evidence-backed theme exploration with representative quotes
- Export to Markdown, executive summary, and CSV
- Built-in synthetic dataset generator for demos
- Optional AI Insights via OpenAI

## Tech Stack
- Python, Streamlit
- pandas for ingestion and transformation
- sentence-transformers for embeddings (local by default)
- HDBSCAN for clustering, with a fallback to agglomerative clustering
- VADER for sentiment analysis
- Plotly for charts
- OpenAI Python SDK for LLM insights (optional)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the App
```bash
streamlit run app.py
```

## OpenAI AI Insights (Optional)
Set the API key and enable the toggle in the sidebar:
```bash
export OPENAI_API_KEY="your_key_here"
```

Optional model override:
```bash
export OPENAI_MODEL="gpt-4.1-mini"
```

If `OPENAI_API_KEY` is missing, AI Insights are disabled and the app runs normally.

## Synthetic Data
The app includes a built-in generator for realistic PM-style feedback. It creates at least 2,000 entries with:
- varied phrasing
- duplicates and near-duplicates
- typos and messy text
- sentiment variation
- metadata (source, segment, date, rating)

A sample dataset is available at `sample_data/synthetic_feedback.csv`.

## Warm Up Embeddings Cache
Optional pre-download of the embedding model:
```bash
python scripts/warmup_embeddings.py
```

## Tests
```bash
pytest
```

## Optional LLM Labeler
The app ships with a local heuristic labeler. You can plug in an LLM labeler by wiring a callable into `run_pipeline`.
This is intentionally left as a hook to keep the MVP local and avoid mandatory external services.

Example interface (pseudo-code):
```python
from src.utils import run_pipeline

def llm_labeler(examples: list[str]) -> str:
    # Call your LLM here and return a short label string
    return "Mobile login failures"

results = run_pipeline(df, config, llm_labeler=llm_labeler)
```

## Notes and Tradeoffs
- Embeddings use `all-MiniLM-L6-v2` by default. The first run will download the model.
- HDBSCAN works well for unknown theme counts. If it fails for small datasets, the fallback clustering will still produce themes.
- Theme labeling is heuristic and non-LLM by default to keep the app fully local.
- NumPy is pinned to `<2.0` to avoid binary compatibility issues with some scientific packages.

## Project Structure
```
customer-feedback-analyzer/
  app.py
  requirements.txt
  README.md
  scripts/
    warmup_embeddings.py
  sample_data/
    synthetic_feedback.csv
  src/
    __init__.py
    config.py
    data_loader.py
    preprocess.py
    dedupe.py
    embeddings.py
    clustering.py
    labeling.py
    llm_labeling.py
    llm_insights.py
    sentiment.py
    prioritization.py
    reporting.py
    synthetic_data.py
    evaluation.py
    utils.py
  tests/
    test_preprocess.py
    test_clustering.py
    test_prioritization.py
    test_llm_insights.py
```
