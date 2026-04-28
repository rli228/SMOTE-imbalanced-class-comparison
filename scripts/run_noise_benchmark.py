"""CLI entry for the synthetic-noise benchmark (Phase 1.1).

Usage:
    python -m scripts.run_noise_benchmark
    python -m scripts.run_noise_benchmark --n-splits 5 --flip-seeds 42,43,44
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.noise_experiment import NoiseRunConfig, run  # noqa: E402


def _parse_floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(","))


def _parse_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def _parse_strs(s: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in s.split(",") if x.strip())


def main() -> None:
    default = NoiseRunConfig()
    p = argparse.ArgumentParser(description="Synthetic-noise benchmark for label-noise experiments")
    p.add_argument("--n-splits", type=int, default=default.n_splits)
    p.add_argument("--flip-rates", type=_parse_floats, default=default.flip_rates)
    p.add_argument("--distributions", type=_parse_strs, default=default.distributions)
    p.add_argument("--flip-seeds", type=_parse_ints, default=default.flip_seeds)
    p.add_argument("--strategies", type=_parse_strs, default=default.strategies)
    p.add_argument("--models", type=_parse_strs, default=default.models)
    p.add_argument("--outer-random-state", type=int, default=default.outer_random_state)
    args = p.parse_args()

    config = NoiseRunConfig(
        n_splits=args.n_splits,
        flip_rates=tuple(args.flip_rates),
        distributions=tuple(args.distributions),
        flip_seeds=tuple(args.flip_seeds),
        strategies=tuple(args.strategies),
        models=tuple(args.models),
        outer_random_state=args.outer_random_state,
    )
    run(config)


if __name__ == "__main__":
    main()
