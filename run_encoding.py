"""Experiment 2: the same problem with two encodings.

Window: 08:00 to midnight, eight two-hour blocks, battery starts and ends empty.
  SOC encoding: 7 qubits, every bit string a valid schedule.
  Action encoding: 16 qubits (charge bit and discharge bit per block),
  with penalty terms for invalid schedules.
Angles are trained on 16 days of 2024 and tested on one day in six of 2025.
Writes results/encoding_<encoding>.csv. Each action run takes about 35 minutes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qbess.classical import dp_schedule
from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import BAT, day_problem
from qbess.model import action_qubo, block_values, qubo_diagonal, to_ising
from qbess.qaoa import normalise, run, train

MAX_P = 5
FIRST_BLOCK = 4  # 08:00


def action_problem(prices: np.ndarray, penalty_rule: str) -> dict:
    a, b = block_values(prices, BAT)
    lam = (np.abs(a).sum() + np.abs(b).sum() + 1) if penalty_rule == "safe" else max(np.abs(a).max(), np.abs(b).max())
    _, lin, J, pairs = action_qubo(prices, BAT, penalty=lam)
    cost_raw = qubo_diagonal(lin, J, pairs)
    _, hz, Jz = to_ising(lin, J, pairs)
    T = len(prices)
    idx = np.arange(2 ** (2 * T))
    c = (idx[:, None] >> np.arange(T)) & 1
    d = (idx[:, None] >> np.arange(T, 2 * T)) & 1
    S = np.cumsum(c - d, axis=1)
    valid = np.all((S >= 0) & (S <= 1), axis=1) & (S[:, -1] == 0) & ~np.any(c & d, axis=1)
    best, _ = dp_schedule(prices, BAT)
    exact = cost_raw[~valid].min() > -best + 1e-6  # every invalid string costs more than the optimum
    revenue = np.where(valid, -cost_raw, 0.0)       # an invalid result means: do not trade
    return {"cost": normalise(cost_raw, hz, Jz), "revenue": revenue, "valid": valid,
            "best": best, "exact": exact}


def soc_problem(prices):
    pr = day_problem(prices)
    pr["valid"] = np.ones_like(pr["revenue"], dtype=bool)
    pr["exact"] = True
    return pr


def evaluate(angles, problems):
    rows = []
    for p in range(0, MAX_P + 1):
        for pr in problems:
            if pr["best"] <= 1e-9:
                continue
            N = len(pr["revenue"])
            probs = np.full(N, 1 / N) if p == 0 else np.abs(run(angles[p], pr["cost"])[0]) ** 2
            opt = pr["valid"] & (pr["revenue"] >= pr["best"] - 1e-6)
            rows.append({"p": p, "p_valid": probs[pr["valid"]].sum(), "p_opt": probs[opt].sum(),
                         "share": probs @ pr["revenue"] / pr["best"], "exact": pr["exact"]})
    return pd.DataFrame(rows)


def main():
    which = sys.argv[1]  # soc, action_safe or action_tight
    df = load_prices()
    d24, m24, _ = daily_matrix(df, 2024)
    d25, m25, _ = daily_matrix(df, 2025)
    rng = np.random.default_rng(3)
    tr = np.sort(rng.choice(len(d24), 16, replace=False))
    build = soc_problem if which == "soc" else (lambda pr: action_problem(pr, which.split("_")[1]))
    train_pr = [build(block_prices(m24[i])[FIRST_BLOCK:]) for i in tr]
    test_pr = [build(block_prices(m25[i])[FIRST_BLOCK:]) for i in range(0, len(d25), 6)]
    angles = train(np.vstack([p["cost"] for p in train_pr]), MAX_P, iters=150, grid=(20, 10),
                   log=lambda s: print(which, s, flush=True))
    res = evaluate(angles, test_pr)
    summ = res.groupby("p").agg(days=("p_opt", "size"), p_valid=("p_valid", "mean"),
                                p_opt=("p_opt", "mean"), share=("share", "mean"),
                                penalty_exact_days=("exact", "sum")).reset_index()
    summ.insert(0, "encoding", which)
    Path("results").mkdir(exist_ok=True)
    summ.to_csv(f"results/encoding_{which}.csv", index=False, float_format="%.5f")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
