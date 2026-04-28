"""CLI for the Phase 2 remediation benchmark.

Usage:
    python -m scripts.run_phase2
    python -m scripts.run_phase2 --flip-rates 0.30,0.50 --flip-seeds 42,43 --remediations none,cleanlab_drop
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2_experiment import Phase2Config, run  # noqa: E402


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(","))


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def _strs(s: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in s.split(",") if x.strip())


def main() -> None:
    d = Phase2Config()
    p = argparse.ArgumentParser(description="Phase 2 — Cleanlab remediation benchmark")
    p.add_argument("--n-splits", type=int, default=d.n_splits)
    p.add_argument("--flip-rates", type=_floats, default=d.flip_rates)
    p.add_argument("--distributions", type=_strs, default=d.distributions)
    p.add_argument("--flip-seeds", type=_ints, default=d.flip_seeds)
    p.add_argument("--strategies", type=_strs, default=d.strategies)
    p.add_argument("--models", type=_strs, default=d.models)
    p.add_argument("--remediations", type=_strs, default=d.remediations)
    p.add_argument("--cleanlab-inner-folds", type=int, default=d.cleanlab_inner_folds)
    p.add_argument("--outer-random-state", type=int, default=d.outer_random_state)
    args = p.parse_args()

    config = Phase2Config(
        n_splits=args.n_splits,
        flip_rates=tuple(args.flip_rates),
        distributions=tuple(args.distributions),
        flip_seeds=tuple(args.flip_seeds),
        strategies=tuple(args.strategies),
        models=tuple(args.models),
        remediations=tuple(args.remediations),
        cleanlab_inner_folds=args.cleanlab_inner_folds,
        outer_random_state=args.outer_random_state,
    )
    run(config)


if __name__ == "__main__":
    main()
