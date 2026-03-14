"""Regenerate the sample synthetic CSV without pandas dependency."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.synthetic_data import generate_synthetic_records


def main() -> None:
    records = generate_synthetic_records(n=2000, include_ground_truth=False, seed=42)
    output = ROOT / "sample_data" / "synthetic_feedback.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["id", "date", "source", "customer_segment", "rating", "text"]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({k: record.get(k, "") for k in fieldnames})


if __name__ == "__main__":
    main()
