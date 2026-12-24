import numpy as np
from qiskit.quantum_info import Statevector

from qbess.circuits import counts_to_probs, qaoa_circuit
from qbess.model import Battery, qubo_diagonal, soc_qubo, to_ising
from qbess.qaoa import energy_and_grad, interp, normalise, run

rng = np.random.default_rng(1)


def problem(T=8):
    p = rng.normal(80, 40, T)
    h, J = soc_qubo(p, Battery())
    _, hz, Jz = to_ising(h, J)
    return normalise(-qubo_diagonal(h, J), -hz, -Jz), -hz, -Jz


def test_state_is_normalised_and_p0_is_uniform():
    cost, _, _ = problem()
    psi = run(rng.uniform(0, 1, 6), cost)
    assert np.isclose(np.sum(np.abs(psi) ** 2), 1)
    assert np.allclose(np.abs(run(np.array([]), cost)) ** 2, 1 / 128)


def test_normalised_cost_has_unit_spread():
    cost, _, _ = problem()
    assert np.isclose(cost.mean(), 0) and np.isclose(cost.std(), 1)


def test_adjoint_gradient_matches_finite_differences():
    cost = np.vstack([problem()[0], problem()[0]])
    x = rng.uniform(0, 1, 8)
    _, g = energy_and_grad(x, cost)
    eps = 1e-6
    fd = [(energy_and_grad(x + e, cost)[0] - energy_and_grad(x - e, cost)[0]) / (2 * eps)
          for e in np.eye(8) * eps]
    assert np.allclose(g, fd, atol=1e-7)


def test_numpy_simulator_matches_qiskit_circuit():
    cost, hz, Jz = problem(9)
    x = rng.uniform(0, 1, 6)
    qc = qaoa_circuit(hz, Jz, x, measure=False)
    assert np.allclose(Statevector(qc).probabilities(), np.abs(run(x, cost)[0]) ** 2, atol=1e-12)


def test_interp_keeps_depth_one_and_grows():
    x = np.array([0.3, 0.6, 0.2, 0.1])
    y = interp(x)
    assert len(y) == 6
    assert np.allclose(y[[0, 2]], [0.3, 0.6]) and np.allclose(y[[3, 5]], [0.2, 0.1])


def test_counts_bit_order():
    # Qiskit writes qubit 0 as the rightmost character
    probs = counts_to_probs({"001": 3, "100": 1}, 3)
    assert np.isclose(probs[1], 0.75) and np.isclose(probs[4], 0.25)
