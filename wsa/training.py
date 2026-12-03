"""Shared training helpers for ``scripts/train_dqn.py``, ``scripts/train_ppo.py``
and the Colab notebooks, so the hyper-parameters live in exactly one place.

Needs stable-baselines3 (``pip install -e ".[rl]"``); the rest of ``wsa`` does not.
"""
from __future__ import annotations

import pathlib
import random
from typing import Optional

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from . import EnvConfig, WorkforceSchedulingEnv, generate_company
from .benchmarks import GreedyPolicy, ManagerRulePolicy
from .evaluate import SB3Policy, evaluate, results_table, summarize
from .splits import MAIN_COMPANY_SEED, VALIDATION_SEEDS

REWARD_SCALE = 0.01   # dollars -> roughly [-2.6, 0] per step; keeps value targets well-scaled

# Kickoff slide 15: lr 1e-4, replay buffer 200k, batch 128, epsilon 1.0 -> 0.05, two 128-unit layers.
DQN_DEFAULTS = dict(
    learning_rate=1e-4,
    buffer_size=200_000,
    batch_size=128,
    learning_starts=5_000,
    gamma=1.0,                              # finite week, undiscounted cost
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    exploration_fraction=0.5,
    target_update_interval=2_000,
    train_freq=4,
    policy_kwargs=dict(net_arch=[128, 128]),
)


def training_env(seed: int, company_seed: int = MAIN_COMPANY_SEED) -> WorkforceSchedulingEnv:
    """Fresh random weeks every episode; seeded so runs are reproducible."""
    cfg = EnvConfig(company_seed=company_seed, reward_scale=REWARD_SCALE)
    env = WorkforceSchedulingEnv(cfg, generate_company(cfg))
    env.reset(seed=seed)
    return env


def set_global_seeds(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dqn(env, seed: int = 0, verbose: int = 1, tensorboard_log: Optional[str] = None, **overrides):
    """SB3 DQN with the slide-15 settings; pass any DQN keyword to override one of them."""
    kwargs = {**DQN_DEFAULTS, **overrides}
    return DQN("MlpPolicy", env, seed=seed, verbose=verbose, tensorboard_log=tensorboard_log, **kwargs)


def validation_setup(company_seed: int = MAIN_COMPANY_SEED):
    """Unscaled-dollar config + the company every policy is scored on."""
    cfg = EnvConfig(company_seed=company_seed)
    return cfg, generate_company(cfg)


def benchmark_results(agents: dict, n_weeks: int, company_seed: int = MAIN_COMPANY_SEED) -> dict[str, list[dict]]:
    """Score every policy in ``agents`` (name -> policy with ``reset``/``act``) plus the
    greedy and manager-rule benchmarks on the same validation weeks."""
    cfg, company = validation_setup(company_seed)
    seeds = VALIDATION_SEEDS[:n_weeks]
    policies = {**agents, "greedy": GreedyPolicy(), "manager_rule": ManagerRulePolicy()}
    return {name: evaluate(pol, seeds, cfg, company) for name, pol in policies.items()}


def eval_against_benchmarks(model, masked: bool, n_weeks: int, company_seed: int = MAIN_COMPANY_SEED) -> str:
    return results_table(benchmark_results({"agent": SB3Policy(model, masked=masked)}, n_weeks, company_seed))


class ValidationCurve(BaseCallback):
    """Every ``every`` steps, score the current policy on the first ``n_weeks`` validation
    weeks in raw dollars. Keeps ``timesteps`` / ``costs`` for a learning curve and saves the
    best-so-far model to ``best_path`` (checkpoint selection on validation, slide 14)."""

    def __init__(self, every: int = 50_000, n_weeks: int = 20, masked: bool = False,
                 best_path=None, company_seed: int = MAIN_COMPANY_SEED, verbose: int = 1):
        super().__init__(verbose)
        self.every, self.n_weeks, self.masked = every, n_weeks, masked
        self.best_path = pathlib.Path(best_path) if best_path else None
        self.cfg, self.company = validation_setup(company_seed)
        self.seeds = VALIDATION_SEEDS[:n_weeks]
        self.timesteps: list[int] = []
        self.costs: list[float] = []
        self.best_cost = float("inf")

    def _evaluate(self) -> float:
        rows = evaluate(SB3Policy(self.model, masked=self.masked), self.seeds, self.cfg, self.company)
        return summarize(rows)["cost_mean"]

    def _record(self) -> None:
        cost = self._evaluate()
        self.timesteps.append(self.num_timesteps)
        self.costs.append(cost)
        tag = ""
        if cost < self.best_cost:
            self.best_cost = cost
            if self.best_path is not None:
                self.best_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(self.best_path)
            tag = "  <- best so far"
        if self.verbose:
            print(f"[{self.num_timesteps:>9,} steps] validation cost ${cost:,.0f}{tag}", flush=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            self._record()
        return True

    def _on_training_end(self) -> None:
        if not self.timesteps or self.timesteps[-1] != self.num_timesteps:
            self._record()
