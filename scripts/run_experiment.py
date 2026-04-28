"""CLI entry point for the experiment.

Usage:
    python -m scripts.run_experiment
    python -m scripts.run_experiment --n-splits 5 --target-recall 0.80
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make `src` importable when run as `python scripts/run_experiment.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="SMOTE vs. class-weight vs. undersampling comparison.")
    parser.add_argument("--n-splits", type=int, default=5, help="Stratified K-fold count (default: 5)")
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.80,
        help="Operating point: recall target used to pick the decision threshold (default: 0.80)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    agg, meta = run(
        n_splits=args.n_splits,
        target_recall=args.target_recall,
        random_state=args.random_state,
    )

    print("\n=== Dataset ===")
    print(json.dumps(meta, indent=2))
    print("\n=== Aggregated metrics (mean across folds) ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
