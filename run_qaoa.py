"""Experiment 1: train QAOA angles on 2024 days, test them on every 2025 day.

Each day is one 11-qubit problem (12 two-hour blocks, SOC encoding).
Writes results/qaoa_angles.json, results/qaoa_by_depth.csv and
results/qaoa_by_day.csv. Training takes about 4 minutes; later runs reuse
the saved angles unless you pass --retrain.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import best_of_n_prob, day_problem, score_params
from qbess.qaoa import train

OUT = Path("results")
MAX_P = 10
N_TRAIN = 60
SEED = 7


def main():
    OUT.mkdir(exist_ok=True)
    df = load_prices()
    d24, m24, _ = daily_matrix(df, 2024)
    d25, m25, rep = daily_matrix(df, 2025)
    rng = np.random.default_rng(SEED)
    train_idx = np.sort(rng.choice(len(d24), N_TRAIN, replace=False))
    train_pr = [day_problem(block_prices(m24[i])) for i in train_idx]
    test_pr = [day_problem(block_prices(m)) for m in m25]

    angle_file = OUT / "qaoa_angles.json"
    if angle_file.exists() and "--retrain" not in sys.argv:
        angles = {int(k): np.array(v) for k, v in json.load(open(angle_file))["angles"].items()}
        train_s = json.load(open(angle_file))["train_seconds"]
    else:
        t0 = time.perf_counter()
        batch = np.vstack([p["cost"] for p in train_pr])
        angles = train(batch, MAX_P)
        train_s = time.perf_counter() - t0
        json.dump({"train_days_2024": [str(d24[i]) for i in train_idx],
                   "angles": {p: a.tolist() for p, a in angles.items()},
                   "train_seconds": round(train_s, 1)},
                  open(angle_file, "w"), indent=1)

    rows, per_day = [], []
    for p in range(0, MAX_P + 1):
        sc = score_params(angles.get(p), test_pr)
        for day, s, pr in zip(d25, sc, test_pr):
            per_day.append({"date": str(day), "p": p, "best": pr["best"], **s})
        trade = [s for s, pr in zip(sc, test_pr) if pr["best"] > 1e-9]
        p_opt = np.array([s["p_opt"] for s in trade])
        rows.append({
            "p": p,
            "days": len(trade),
            "revenue_share": sum(s["expected_revenue"] for s in trade)
            / sum(pr["best"] for pr in test_pr if pr["best"] > 1e-9),
            "median_ratio": np.median([s["ratio"] for s in trade]),
            "median_p_opt": np.median(p_opt),
            "mean_p_opt": p_opt.mean(),
            "find_opt_10_shots": best_of_n_prob(p_opt, 10).mean(),
            "find_opt_100_shots": best_of_n_prob(p_opt, 100).mean(),
            "find_opt_1000_shots": best_of_n_prob(p_opt, 1000).mean(),
        })
    by_depth = pd.DataFrame(rows)
    by_depth.to_csv(OUT / "qaoa_by_depth.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_day).to_csv(OUT / "qaoa_by_day.csv", index=False, float_format="%.5f")
    print(f"train {train_s:.0f}s; test days {len(d25)}, no-trade days "
          f"{sum(pr['best'] <= 1e-9 for pr in test_pr)}")
    print(by_depth.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
