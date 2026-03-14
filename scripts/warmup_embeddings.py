"""Download and cache the sentence-transformers model ahead of time."""
from __future__ import annotations

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def main() -> None:
    SentenceTransformer(MODEL_NAME)
    print(f"Model cached: {MODEL_NAME}")


if __name__ == "__main__":
    main()
