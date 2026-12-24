"""Shared helpers for the experiments: build day problems and score QAOA states."""
from __future__ import annotations

import numpy as np

from .classical import dp_schedule
from .model import Battery, qubo_diagonal, soc_qubo, soc_revenue, to_ising
from .qaoa import normalise, run

BAT = Battery()


def day_problem(prices_blocks: np.ndarray, bat: Battery = BAT) -> dict:
    """Everything QAOA and the scorer need for one window of block prices."""
    h, J = soc_qubo(prices_blocks, bat)
    _, hz, Jz = to_ising(h, J)
    revenue = qubo_diagonal(h, J)                # revenue of every bit string
    cost = normalise(-revenue, -hz, -Jz)          # minimise -revenue
    best, bits = dp_schedule(prices_blocks, bat)
    return {"prices": prices_blocks, "revenue": revenue, "cost": cost,
            "best": best, "best_bits": bits, "hz": -hz, "Jz": -Jz}


def best_of_n_prob(p_opt: np.ndarray, shots: int) -> np.ndarray:
    """Chance that at least one of `shots` samples is an optimal schedule."""
    return 1 - (1 - p_opt) ** shots


def score(probs: np.ndarray, revenue: np.ndarray, best: float) -> dict:
    """Score a probability distribution over schedules against the optimum."""
    opt = revenue >= best - 1e-6
    p_opt = float(probs[opt].sum())
    exp_rev = float(probs @ revenue)
    return {"p_opt": p_opt, "expected_revenue": exp_rev,
            "ratio": exp_rev / best if best > 1e-9 else np.nan,
            "n_opt_states": int(opt.sum())}


def score_params(params: np.ndarray | None, problems: list[dict]) -> list[dict]:
    """Score fixed angles on many problems (params None = uniform random guessing)."""
    out = []
    for pr in problems:
        if params is None:
            probs = np.full(len(pr["revenue"]), 1 / len(pr["revenue"]))
        else:
            probs = np.abs(run(params, pr["cost"])[0]) ** 2
        out.append(score(probs, pr["revenue"], pr["best"]))
    return out
