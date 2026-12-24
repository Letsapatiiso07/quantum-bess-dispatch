"""Qiskit circuits for the same QAOA, for device models and real hardware."""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def qaoa_circuit(hz: np.ndarray, Jz: np.ndarray, params: np.ndarray,
                 pairs: list[tuple[int, int]] | None = None, measure: bool = True) -> QuantumCircuit:
    """QAOA for the cost sum hz_i z_i + sum Jz_ij z_i z_j, scaled by its spread.

    The scaling matches qbess.qaoa.normalise, so angles trained with the
    numpy simulator can be used here unchanged.
    """
    n = len(hz)
    if pairs is None:
        pairs = [(k, k + 1) for k in range(n - 1)]
    scale = np.sqrt(np.sum(np.square(hz)) + np.sum(np.square(Jz)))
    p = len(params) // 2
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, b in zip(params[:p], params[p:]):
        for i in range(n):
            qc.rz(2 * g * hz[i] / scale, i)
        for w, (i, j) in zip(Jz, pairs):
            qc.rzz(2 * g * w / scale, i, j)
        qc.rx(2 * b, range(n))
    if measure:
        qc.measure_all()
    return qc


def counts_to_probs(counts: dict[str, int], n: int) -> np.ndarray:
    """Turn Qiskit counts into a probability vector indexed like the simulator."""
    probs = np.zeros(2 ** n)
    total = sum(counts.values())
    for key, c in counts.items():
        probs[int(key.replace(" ", ""), 2)] += c / total
    return probs
