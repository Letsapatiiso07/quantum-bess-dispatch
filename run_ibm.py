"""Optional: run one day's QAOA circuit on real IBM Quantum hardware.

This has not been run on real hardware for the results in the README.

Real hardware needs a free IBM Quantum account. Save your own token once:

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="YOUR_TOKEN")

then run, for example:

    python run_ibm.py --date 2025-07-15 --p 2

With --fake the same code runs on Qiskit's model of the Fez chip, with no
account, which is how this script is tested.
"""
import argparse
import json
from datetime import date

import numpy as np
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez

from qbess.circuits import counts_to_probs, qaoa_circuit
from qbess.data import block_prices, daily_matrix, load_prices
from qbess.experiment import day_problem, score
from qbess.model import actions_from_soc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-07-15")
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--fake", action="store_true", help="use the FakeFez model, no account needed")
    args = ap.parse_args(argv)

    angles = json.load(open("results/qaoa_angles.json"))["angles"][str(args.p)]
    d25, m25, _ = daily_matrix(load_prices(), 2025)
    day = date.fromisoformat(args.date)
    pr = day_problem(block_prices(m25[d25.index(day)]))

    if args.fake:
        backend = FakeFez()
    else:
        backend = QiskitRuntimeService().least_busy(operational=True, simulator=False, min_num_qubits=11)
    print("backend:", backend.name)
    tqc = transpile(qaoa_circuit(pr["hz"], pr["Jz"], np.array(angles)), backend,
                    optimization_level=3, seed_transpiler=11)
    print("two-qubit gates:", tqc.count_ops().get("cz", 0) + tqc.count_ops().get("ecr", 0))
    job = SamplerV2(mode=backend).run([tqc], shots=args.shots)
    counts = job.result()[0].data.meas.get_counts()
    probs = counts_to_probs(counts, 11)
    s = score(probs, pr["revenue"], pr["best"])
    top = int(np.argmax(probs))
    bits = [(top >> k) & 1 for k in range(11)]
    print(f"best schedule found by dynamic programming: GBP {pr['best']:,.0f}")
    print(f"share of shots that hit it: {s['p_opt']:.3f} (random guessing: {s['n_opt_states'] / 2048:.4f})")
    print(f"most common schedule (+1 charge, -1 discharge per block): {actions_from_soc(bits).tolist()}")
    return s


if __name__ == "__main__":
    main()
