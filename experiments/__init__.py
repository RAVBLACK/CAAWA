"""Reproducible comparison experiments across irrigation strategies."""

from .compare_baselines import (
    StrategyResult,
    generate_shared_scenario,
    run_comparison,
)

__all__ = [
    "StrategyResult",
    "generate_shared_scenario",
    "run_comparison",
]
