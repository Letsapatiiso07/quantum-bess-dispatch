"""Experiment 5: longer windows mean more qubits.

Windows of 6 to 24 two-hour blocks (5 to 23 qubits) starting at midnight on
2025 days, using the angles trained on one-day (11-qubit) problems without
retraining. Writes results/scaling.csv.
"""
import json
import time
from datetime import timedelta

import numpy as np
import pandas as pd

from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import day_problem, score
from qbess.qaoa import run

SIZES = {5: 20, 7: 20, 11: 20, 15: 20, 19: 20, 23: 8}
DEPTHS = [4, 10]


def main():
    angles = {int(k): np.array(v) for k, v in json.load(open("results/qaoa_angles.json"))["angles"].items()}
    d25, m25, _ = daily_matrix(load_prices(), 2025)
    pairs = [i for i in range(len(d25) - 1) if d25[i + 1] == d25[i] + timedelta(days=1)]
    rng = np.random.default_rng(5)
    rows = []
    for n, count in SIZES.items():
        T = n + 1
        starts = rng.choice(pairs, count, replace=False)
        for i in starts:
            blocks = np.concatenate([block_prices(m25[i]), block_prices(m25[i + 1])])[:T]
            pr = day_problem(blocks)
            if pr["best"] <= 1e-9:
                continue
            for p in DEPTHS:
                t = time.perf_counter()
                probs = np.abs(run(angles[p], pr["cost"])[0]) ** 2
                s = score(probs, pr["revenue"], pr["best"])
                rows.append({"qubits": n, "p": p, "date": str(d25[i]), "p_opt": s["p_opt"],
                             "share": s["expected_revenue"] / pr["best"],
                             "random_p_opt": s["n_opt_states"] / 2 ** n,
                             "sim_seconds": time.perf_counter() - t})
        sub = pd.DataFrame([r for r in rows if r["qubits"] == n])
        print(n, sub.groupby("p").p_opt.mean().round(4).to_dict(), f"random {sub.random_p_opt.mean():.2e}",
              f"{sub.sim_seconds.mean():.2f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/scaling_by_window.csv", index=False, float_format="%.6g")
    summ = df.groupby(["qubits", "p"]).agg(windows=("p_opt", "size"), p_opt=("p_opt", "mean"),
                                           random_p_opt=("random_p_opt", "mean"),
                                           share=("share", "mean"), sim_seconds=("sim_seconds", "mean")).reset_index()
    summ.to_csv("results/scaling.csv", index=False, float_format="%.6g")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
