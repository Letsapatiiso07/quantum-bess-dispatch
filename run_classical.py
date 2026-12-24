"""Experiment 4: classical methods on every day of 2025.

- dynamic programming (exact for the block model)
- MILP with HiGHS (cross-check)
- simulated annealing
- a half-hourly LP with continuous power (what the coarse block model gives up)
- scheduling on yesterday's prices (what perfect foresight hides)
Writes results/classical_by_day.csv and results/classical_summary.json.
"""
import json
import time
from datetime import timedelta

import numpy as np
import pandas as pd

from qbess.classical import anneal_schedule, dp_schedule, lp_halfhourly, milp_schedule
from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import BAT
from qbess.model import soc_qubo, soc_revenue


def timed(f, *a, reps=1):
    t = time.perf_counter()
    for _ in range(reps):
        out = f(*a)
    return out, (time.perf_counter() - t) / reps


def main():
    d25, m25, rep = daily_matrix(load_prices(), 2025)
    anneal_schedule(*soc_qubo(block_prices(m25[0]), BAT))  # compile once
    rows = []
    for i, day in enumerate(d25):
        pb = block_prices(m25[i])
        (dp, bits), t_dp = timed(dp_schedule, pb, BAT, reps=20)
        milp, t_milp = timed(milp_schedule, pb, BAT)
        lp, t_lp = timed(lp_halfhourly, m25[i], BAT)
        h, J = soc_qubo(pb, BAT)
        hits = []
        t0 = time.perf_counter()
        for seed in range(10):
            sa, _ = anneal_schedule(h, J, sweeps=200, seed=seed)
            hits.append(sa >= dp - 1e-6)
        t_sa = (time.perf_counter() - t0) / 10
        prev = rows[-1] if rows and d25[i - 1] == day - timedelta(days=1) else None
        if prev is not None:
            _, bits_y = dp_schedule(block_prices(m25[i - 1]), BAT)
            persist = float(soc_revenue(bits_y, pb, BAT))
        else:
            persist = np.nan
        rows.append({"date": str(day), "block_best": dp, "milp": milp, "lp_halfhourly": lp,
                     "yesterday_schedule": persist, "anneal_hit_rate": np.mean(hits),
                     "t_dp_ms": t_dp * 1e3, "t_milp_ms": t_milp * 1e3, "t_lp_ms": t_lp * 1e3,
                     "t_anneal_ms": t_sa * 1e3, "cycles": int((np.diff(np.r_[0, bits, 0]) == -1).sum())})
    df = pd.DataFrame(rows)
    df.to_csv("results/classical_by_day.csv", index=False, float_format="%.3f")
    both = df.dropna(subset=["yesterday_schedule"])
    summary = {
        "days": len(df), "data_report": rep,
        "dp_equals_milp_all_days": bool(np.allclose(df.block_best, df.milp, atol=1e-4)),
        "block_best_total_gbp": round(df.block_best.sum()),
        "lp_halfhourly_total_gbp": round(df.lp_halfhourly.sum()),
        "block_share_of_lp": round(df.block_best.sum() / df.lp_halfhourly.sum(), 4),
        "yesterday_days": len(both),
        "yesterday_share_of_block_best": round(both.yesterday_schedule.sum() / both.block_best.sum(), 4),
        "yesterday_losing_days": int((both.yesterday_schedule < 0).sum()),
        "no_trade_days": int((df.block_best <= 1e-9).sum()),
        "cycles_per_day": df.cycles.value_counts().sort_index().to_dict(),
        "anneal_hit_rate": round(df.anneal_hit_rate.mean(), 4),
        "median_ms": {k: round(df[k].median(), 4) for k in ["t_dp_ms", "t_milp_ms", "t_lp_ms", "t_anneal_ms"]},
        "year_ms_dp": round(df.t_dp_ms.sum(), 2),
    }
    json.dump(summary, open("results/classical_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
