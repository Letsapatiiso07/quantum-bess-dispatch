import numpy as np
import pytest

from qbess.classical import anneal_schedule, dp_schedule, lp_halfhourly, milp_schedule
from qbess.model import (Battery, action_feasible, action_qubo, actions_from_soc, all_bitstrings,
                         qubo_diagonal, soc_qubo, soc_revenue, to_ising)

BAT = Battery()
rng = np.random.default_rng(0)


def random_prices(T, spikes=True):
    p = rng.normal(80, 30, T)
    if spikes:
        p[rng.integers(T)] = rng.uniform(-50, 400)
    return p


def test_battery_energy():
    assert BAT.e_in == 100 and np.isclose(BAT.e_out, 88)


@pytest.mark.parametrize("T", [4, 8, 12])
def test_soc_qubo_matches_direct_revenue(T):
    p = random_prices(T)
    h, J = soc_qubo(p, BAT)
    bits = all_bitstrings(T - 1)
    assert np.allclose(qubo_diagonal(h, J), soc_revenue(bits, p, BAT))


def test_ising_form_matches_qubo():
    p = random_prices(10)
    h, J = soc_qubo(p, BAT)
    c0, hz, Jz = to_ising(h, J)
    z = 1 - 2 * all_bitstrings(9)
    assert np.allclose(c0 + z @ hz + (z[:, :-1] * z[:, 1:]) @ Jz, qubo_diagonal(h, J))


def test_actions_from_soc():
    assert actions_from_soc([1, 0, 0, 1]).tolist() == [1, -1, 0, 1, -1]


def test_hand_example():
    # cheap, expensive, cheap, expensive: two cycles
    p = np.array([10.0, 200.0, 10.0, 200.0])
    best, bits = dp_schedule(p, BAT)
    assert bits.tolist() == [1, 0, 1]
    assert np.isclose(best, 2 * (88 * (200 - 10) - 100 * 10))


@pytest.mark.parametrize("seed", range(5))
def test_dp_equals_brute_force_and_milp(seed):
    global rng
    rng = np.random.default_rng(seed)
    p = random_prices(12)
    best, bits = dp_schedule(p, BAT)
    assert np.isclose(best, soc_revenue(all_bitstrings(11), p, BAT).max())
    assert np.isclose(soc_revenue(bits, p, BAT), best)
    assert np.isclose(milp_schedule(p, BAT), best)


def test_idle_when_no_spread():
    best, bits = dp_schedule(np.full(12, 50.0), BAT)
    assert best == 0 and not bits.any()


def test_lp_is_at_least_block_model():
    p48 = random_prices(48)
    blocks = p48.reshape(12, 4).mean(axis=1)
    assert lp_halfhourly(p48, BAT) >= dp_schedule(blocks, BAT)[0] - 1e-6


def test_lp_equals_block_model_on_flat_blocks():
    blocks = random_prices(12)
    p48 = np.repeat(blocks, 4)
    assert np.isclose(lp_halfhourly(p48, BAT), dp_schedule(blocks, BAT)[0], rtol=1e-6)


def test_anneal_finds_optimum():
    p = random_prices(12)
    h, J = soc_qubo(p, BAT)
    best, _ = dp_schedule(p, BAT)
    assert np.isclose(anneal_schedule(h, J, sweeps=300, seed=1)[0], best)


def test_action_encoding_penalty_is_exact():
    T = 6
    p = random_prices(T)
    _, lin, J, pairs = action_qubo(p, BAT)
    cost = qubo_diagonal(lin, J, pairs)
    bits = all_bitstrings(2 * T)
    valid = np.array([action_feasible(b[:T], b[T:]) for b in bits])
    assert valid.sum() == 2 ** (T - 1)   # one valid action string per SOC string
    best, _ = dp_schedule(p, BAT)
    assert np.isclose(cost[valid].min(), -best)
    assert cost[~valid].min() > cost[valid].max()
