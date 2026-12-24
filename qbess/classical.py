"""Classical solvers: exact dynamic programming, a MILP cross-check, a
half-hourly LP with continuous power, and simulated annealing."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from .model import Battery, block_values


def dp_schedule(prices: np.ndarray, bat: Battery) -> tuple[float, np.ndarray]:
    """Exact best schedule by dynamic programming over the two charge states.

    Returns (revenue, soc_bits) with soc_bits the n = T-1 boundary states.
    """
    a, b = block_values(prices, bat)
    T = len(prices)
    NEG = -1e18
    best = np.array([0.0, NEG])           # value of being empty / full at boundary 0
    choice = np.zeros((T, 2), dtype=int)  # previous state that led here
    for t in range(T):
        stay_empty = best[0]
        from_full = best[1] + a[t]        # discharge in block t
        to_full_from_empty = best[0] - b[t]
        stay_full = best[1]
        new = np.empty(2)
        new[0], choice[t, 0] = (stay_empty, 0) if stay_empty >= from_full else (from_full, 1)
        new[1], choice[t, 1] = (stay_full, 1) if stay_full > to_full_from_empty else (to_full_from_empty, 0)
        best = new
    states = np.zeros(T + 1, dtype=int)
    for t in range(T, 0, -1):
        states[t - 1] = choice[t - 1, states[t]]
    return float(best[0]), states[1:T]


def milp_schedule(prices: np.ndarray, bat: Battery) -> float:
    """The block model as a MILP (charge/discharge binaries), solved by HiGHS."""
    a, b = block_values(prices, bat)
    T = len(prices)
    # variables: c[0..T-1], d[0..T-1]; state of charge S_t = cumsum(c - d) in [0, 1]
    cost = np.concatenate([b, -a])
    A = lil_matrix((2 * T, 2 * T))
    for t in range(T):
        A[t, :t + 1] = 1
        A[t, T:T + t + 1] = -1
        A[T + t, t] = 1
        A[T + t, T + t] = 1
    lo = np.concatenate([np.zeros(T), np.full(T, -np.inf)])
    hi = np.concatenate([np.ones(T), np.ones(T)])
    lo[T - 1] = hi[T - 1] = 0  # end empty
    res = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi),
               integrality=np.ones(2 * T), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(res.message)
    return float(-res.fun)


def lp_halfhourly(prices48: np.ndarray, bat: Battery) -> float:
    """Best revenue with continuous power at half-hourly resolution.

    Same battery: up to 50 MW charging, stores up to one full charge
    (100 MWh bought), sells 88% of what it bought, same wear cost.
    Units are MWh bought from the grid.
    """
    N = len(prices48)
    step = 0.5
    cap = bat.e_in
    pmax = bat.power_mw * step
    eta = bat.round_trip
    # variables: c[0..N-1], u[0..N-1] (energy removed, in bought-MWh units)
    cost = np.concatenate([prices48, -eta * (prices48 - bat.wear_gbp_per_mwh)])
    A = lil_matrix((N, 2 * N))
    for t in range(N):
        A[t, :t + 1] = 1
        A[t, N:N + t + 1] = -1
    lo = np.zeros(N)
    hi = np.full(N, cap)
    hi[-1] = 0  # end empty
    res = linprog(cost, A_ub=np.vstack([A.toarray(), -A.toarray()]),
                  b_ub=np.concatenate([hi, -lo]), bounds=[(0, pmax)] * (2 * N),
                  method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(-res.fun)


@njit(cache=True)
def _anneal(h, J, sweeps, t_hot, t_cold, seed):
    np.random.seed(seed)
    n = len(h)
    x = np.zeros(n, dtype=np.int64)
    for i in range(n):
        x[i] = np.random.randint(0, 2)

    def value(x):
        v = 0.0
        for i in range(n):
            v += h[i] * x[i]
        for i in range(n - 1):
            v += J[i] * x[i] * x[i + 1]
        return v

    cur = value(x)
    best = cur
    best_x = x.copy()
    for s in range(sweeps):
        temp = t_hot * (t_cold / t_hot) ** (s / max(sweeps - 1, 1))
        for i in range(n):
            # change in revenue if bit i flips
            field = h[i]
            if i > 0:
                field += J[i - 1] * x[i - 1]
            if i < n - 1:
                field += J[i] * x[i + 1]
            delta = field if x[i] == 0 else -field
            if delta >= 0 or np.random.random() < np.exp(delta / temp):
                x[i] = 1 - x[i]
                cur += delta
                if cur > best:
                    best = cur
                    best_x[:] = x
    return best, best_x


def anneal_schedule(h: np.ndarray, J: np.ndarray, sweeps: int = 200, seed: int = 0):
    """Simulated annealing on the chain revenue (maximised). Returns (revenue, bits)."""
    scale = float(np.abs(h).sum() + np.abs(J).sum()) / max(len(h), 1)
    best, bits = _anneal(h.astype(np.float64), J.astype(np.float64), sweeps,
                         scale, scale * 1e-3, seed)
    return float(best), bits
