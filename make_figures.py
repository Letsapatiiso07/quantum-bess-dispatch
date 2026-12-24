"""Draw the README figures from the files in results/."""
import json
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import day_problem
from qbess.model import actions_from_soc
from qbess.qaoa import run

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
BLUE, ORANGE, GREY, GREEN = "#1f4e79", "#d9822b", "#8c8c8c", "#2e7d32"


def example_day():
    by_day = pd.read_csv("results/qaoa_by_day.csv")
    cl = pd.read_csv("results/classical_by_day.csv")
    p10 = by_day[by_day.p == 10].merge(cl[["date", "cycles"]], on="date")
    # a two-cycle day with a better-than-median spread, and a typical QAOA result
    two = p10[(p10.cycles == 2) & (p10.best >= p10.best.median())]
    pick = two.iloc[(two.p_opt - p10.p_opt.median()).abs().argsort().iloc[0]]
    d25, m25, _ = daily_matrix(load_prices(), 2025)
    i = d25.index(date.fromisoformat(pick.date))
    return pick.date, m25[i]


def fig_day(angles):
    day, p48 = example_day()
    pr = day_problem(block_prices(p48))
    acts = actions_from_soc(pr["best_bits"])
    probs = np.abs(run(angles[10], pr["cost"])[0]) ** 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    hours = np.arange(48) / 2
    ax1.step(hours, p48, where="post", color=GREY, lw=1, label="half-hourly price")
    ax1.step(np.arange(13) * 2, np.r_[pr["prices"], pr["prices"][-1]], where="post", color=BLUE, lw=2,
             label="two-hour block average")
    for t, a in enumerate(acts):
        if a:
            ax1.axvspan(2 * t, 2 * t + 2, color=GREEN if a > 0 else ORANGE, alpha=0.25, lw=0)
    ax1.plot([], [], color=GREEN, alpha=0.4, lw=8, label="charge")
    ax1.plot([], [], color=ORANGE, alpha=0.4, lw=8, label="discharge")
    ax1.set(xlim=(0, 24), xticks=range(0, 25, 4), xlabel="hour (UK time)", ylabel="GBP/MWh",
            title=f"{day}: best schedule, earns GBP {pr['best']:,.0f}")
    ax1.legend(fontsize=8, loc="lower center", ncol=2)
    order = np.argsort(probs)[::-1][:12]
    colors = [GREEN if pr["revenue"][k] >= pr["best"] - 1e-6 else BLUE for k in order]
    ax2.bar(range(12), probs[order], color=colors)
    ax2.axhline(1 / 2048, color=GREY, ls="--", lw=1, label="random guess (1 in 2,048)")
    handles = [ax2.get_legend_handles_labels()[0][0], Patch(color=GREEN, label="best schedule"),
               Patch(color=BLUE, label="other schedules")]
    ax2.legend(handles=handles, fontsize=8, loc="upper right")
    ax2.set_yscale("log")
    ax2.set(xticks=range(12), xticklabels=[f"{pr['revenue'][k]:,.0f}" for k in order],
            xlabel="revenue of schedule (GBP)", ylabel="chance per measurement",
            title="QAOA depth 10: the 12 likeliest schedules")
    ax2.tick_params(axis="x", labelsize=7, rotation=45)
    fig.tight_layout()
    fig.savefig("results/fig_example_day.png")
    plt.close(fig)


def fig_depth():
    d = pd.read_csv("results/qaoa_by_depth.csv")
    nz = pd.read_csv("results/noise_by_depth.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    q = d[d.p > 0]
    ax1.plot(q.p, q.mean_p_opt, "o-", color=BLUE, label=f"ideal simulator ({int(q.days.iloc[0])} days)")
    ax1.plot(nz.p, nz.p_opt_noisy, "s--", color=ORANGE, label=f"noisy model of IBM Fez ({int(nz.days.iloc[0])} days)")
    ax1.axhline(1 / 2048, color=GREY, ls=":", label="random guess")
    ax1.set_yscale("log")
    ax1.set(xlabel="QAOA depth p", ylabel="chance one measurement is the best schedule",
            title="Deeper circuits find the best schedule more often", xticks=range(1, 11))
    ax1.legend(fontsize=8)
    ax2.plot(q.p, 100 * q.revenue_share, "o-", color=BLUE, label="ideal simulator")
    ax2.plot(nz.p, 100 * nz.revenue_share_noisy, "s--", color=ORANGE, label="noisy model of IBM Fez")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.axhline(100, color=GREY, ls=":")
    ax2.set(xlabel="QAOA depth p", ylabel="% of best revenue, one measurement",
            title="Average revenue of a single measured schedule", xticks=range(1, 11), ylim=(0, 105))
    fig.tight_layout()
    fig.savefig("results/fig_depth.png")
    plt.close(fig)


def fig_scaling():
    s = pd.read_csv("results/scaling.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for p, c in ((4, ORANGE), (10, BLUE)):
        sub = s[s.p == p]
        ax.plot(sub.qubits, sub.p_opt, "o-", color=c, label=f"QAOA depth {p}")
    sub = s[s.p == 10]
    ax.plot(sub.qubits, sub.random_p_opt, "o:", color=GREY, label="random guess")
    ax.set_yscale("log")
    ax.set(xlabel="qubits (window of 6 to 24 two-hour blocks)", ylabel="chance one measurement is best",
           title="Longer windows: angles trained on 11 qubits, reused", xticks=sub.qubits)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/fig_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    angles = {int(k): np.array(v) for k, v in json.load(open("results/qaoa_angles.json"))["angles"].items()}
    fig_day(angles)
    fig_depth()
    fig_scaling()
    print("figures written")
