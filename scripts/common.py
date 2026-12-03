"""Shared helpers for the training scripts (Megan: DQN, Shaz: PPO).

The real code lives in ``wsa.training`` so the Colab notebooks use the exact same
settings; this file only makes ``python scripts/train_*.py`` work from a checkout.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wsa.training import (  # noqa: E402,F401
    DQN_DEFAULTS, REWARD_SCALE, ValidationCurve, benchmark_results,
    eval_against_benchmarks, make_dqn, set_global_seeds, training_env,
)
