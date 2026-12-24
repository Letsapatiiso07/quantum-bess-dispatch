"""Experiment 3: run the trained circuits on a noisy model of IBM's Fez chip.

Uses Qiskit's FakeFez (noise figures copied from the real 156-qubit Heron
device) with the Aer simulator. Writes results/noise_by_depth.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez

from qbess.circuits import counts_to_probs, qaoa_circuit
from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import day_problem, score
from qbess.qaoa import run

SHOTS = 4000
DEPTHS = [1, 2, 3, 4, 6, 8]
DAY_STEP = 18


def run_depth(p, angles, d25, m25, backend, sim):
    rows = []
    for i in range(0, len(d25), DAY_STEP):
        pr = day_problem(block_prices(m25[i]))
        if pr["best"] <= 1e-9:
            continue
        qc = qaoa_circuit(pr["hz"], pr["Jz"], angles[p])
        tqc = transpile(qc, backend, optimization_level=3, seed_transpiler=11)
        counts = sim.run(tqc, shots=SHOTS, seed_simulator=5).result().get_counts()
        noisy = score(counts_to_probs(counts, 11), pr["revenue"], pr["best"])
        exact = score(np.abs(run(angles[p], pr["cost"])[0]) ** 2, pr["revenue"], pr["best"])
        rows.append({"p": p, "date": str(d25[i]), "cz_gates": tqc.count_ops().get("cz", 0),
                     "depth": tqc.depth(), "p_opt_noisy": noisy["p_opt"], "p_opt_exact": exact["p_opt"],
                     "share_noisy": noisy["expected_revenue"] / pr["best"],
                     "share_exact": exact["expected_revenue"] / pr["best"]})
    return pd.DataFrame(rows)


def summarise():
    """Merge the per-depth files. Needs results/classical_by_day.csv (run_classical.py)
    for each day's best revenue, used to weight the revenue share by day."""
    parts = sorted(Path("results").glob("noise_p*.csv"))
    df = pd.concat([pd.read_csv(f) for f in parts]) if parts else pd.read_csv("results/noise_by_day.csv")
    if "best" not in df:
        best = pd.read_csv("results/classical_by_day.csv")[["date", "block_best"]]
        df = df.merge(best.rename(columns={"block_best": "best"}), on="date")
    df = df.sort_values(["p", "date"])
    df.to_csv("results/noise_by_day.csv", index=False, float_format="%.5f")
    for f in Path("results").glob("noise_p*.csv"):
        f.unlink()
    summary = df.groupby("p").agg(days=("date", "size"), cz_gates=("cz_gates", "median"),
                                  depth=("depth", "median"), p_opt_exact=("p_opt_exact", "mean"),
                                  p_opt_noisy=("p_opt_noisy", "mean")).reset_index()
    for kind in ("exact", "noisy"):
        w = df.assign(x=df[f"share_{kind}"] * df.best).groupby("p")
        summary[f"revenue_share_{kind}"] = (w.x.sum() / w.best.sum()).to_numpy()
    summary["random_guess"] = 1 / 2 ** 11
    summary.to_csv("results/noise_by_depth.csv", index=False, float_format="%.4f")
    print(summary.to_string(index=False))


def main():
    """python run_noise.py 1 2 3 ...  (one CSV per depth), then python run_noise.py --summary"""
    if sys.argv[1:] == ["--summary"]:
        return summarise()
    depths = [int(a) for a in sys.argv[1:]] or DEPTHS
    angles = {int(k): np.array(v) for k, v in json.load(open("results/qaoa_angles.json"))["angles"].items()}
    d25, m25, _ = daily_matrix(load_prices(), 2025)
    backend = FakeFez()
    sim = AerSimulator.from_backend(backend, method="density_matrix")
    for p in depths:
        df = run_depth(p, angles, d25, m25, backend, sim)
        df.to_csv(f"results/noise_p{p}.csv", index=False)
        print(f"p={p}: {df.cz_gates.median():.0f} CZ gates, p_opt exact {df.p_opt_exact.mean():.3f}, "
              f"noisy {df.p_opt_noisy.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
