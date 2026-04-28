"""CLI for the Bagged-PU benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.phase2_pu_experiment import Phase2PUConfig, run  # noqa: E402


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(","))


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def _strs(s: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in s.split(",") if x.strip())


def main() -> None:
    d = Phase2PUConfig()
    p = argparse.ArgumentParser(description="Phase 2 — Bagged-PU benchmark")
    p.add_argument("--n-splits", type=int, default=d.n_splits)
    p.add_argument("--flip-rates", type=_floats, default=d.flip_rates)
    p.add_argument("--distributions", type=_strs, default=d.distributions)
    p.add_argument("--flip-seeds", type=_ints, default=d.flip_seeds)
    p.add_argument("--n-bags-list", type=_ints, default=d.n_bags_list,
                   help="Comma-separated list of n_bags values to sweep, e.g. 5,10,25,50")
    p.add_argument("--outer-random-state", type=int, default=d.outer_random_state)
    args = p.parse_args()

    config = Phase2PUConfig(
        n_splits=args.n_splits,
        flip_rates=tuple(args.flip_rates),
        distributions=tuple(args.distributions),
        flip_seeds=tuple(args.flip_seeds),
        n_bags_list=tuple(args.n_bags_list),
        outer_random_state=args.outer_random_state,
    )
    run(config)


if __name__ == "__main__":
    main()
