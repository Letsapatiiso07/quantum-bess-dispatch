"""The battery and its scheduling problem.

The battery is 50 MW with two hours of storage. The day is split into 12
two-hour blocks. In each block the battery charges at full power, discharges
at full power, or stands idle. A full charge buys 100 MWh from the grid, and
a full discharge sells 88 MWh back (88% round trip). Each MWh sold also costs
a wear (degradation) charge.

Because one block of charging fills the battery, its state of charge after
each block is either empty (0) or full (1). That gives the encoding used
here: one bit s_k per block boundary k = 1..T-1, with s_0 = s_T = 0 (start
and end the day empty). The action in block t follows from s_{t-1} and s_t:

    0 -> 1  charge      1 -> 0  discharge      0 -> 0, 1 -> 1  idle

Every bit string is a valid schedule, so no penalty terms are needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Battery:
    power_mw: float = 50.0
    block_hours: float = 2.0
    round_trip: float = 0.88
    wear_gbp_per_mwh: float = 10.0  # cost per MWh sold, an assumption

    @property
    def e_in(self) -> float:
        """MWh bought from the grid by one block of charging."""
        return self.power_mw * self.block_hours

    @property
    def e_out(self) -> float:
        """MWh sold to the grid by one block of discharging."""
        return self.e_in * self.round_trip


def block_values(prices: np.ndarray, bat: Battery) -> tuple[np.ndarray, np.ndarray]:
    """a[t] = income from discharging in block t, b[t] = cost of charging in it."""
    a = bat.e_out * (prices - bat.wear_gbp_per_mwh)
    b = bat.e_in * prices
    return a, b


# ---------------------------------------------------------------- SOC encoding

def soc_qubo(prices: np.ndarray, bat: Battery) -> tuple[np.ndarray, np.ndarray]:
    """Revenue R(s) = sum_k h[k] s_k + sum_k J[k] s_k s_{k+1}, for k = 0..n-1.

    Bit k is the state of charge after block k+1. n = T - 1 bits.
    """
    a, b = block_values(prices, bat)
    T = len(prices)
    h = a[1:] - b[:-1]            # s_k is charged in block k and sold in block k+1
    J = b[1:T - 1] - a[1:T - 1]   # s_k s_{k+1}: no action in block k+1
    return h, J


def soc_revenue(bits: np.ndarray, prices: np.ndarray, bat: Battery) -> np.ndarray:
    """Revenue of schedules given as rows of SOC bits (any leading shape)."""
    a, b = block_values(prices, bat)
    bits = np.asarray(bits, dtype=float)
    zeros = np.zeros(bits.shape[:-1] + (1,))
    s = np.concatenate([zeros, bits, zeros], axis=-1)
    prev, nxt = s[..., :-1], s[..., 1:]
    charge = nxt * (1 - prev)
    discharge = prev * (1 - nxt)
    return (discharge * a - charge * b).sum(axis=-1)


def actions_from_soc(bits: np.ndarray) -> np.ndarray:
    """+1 charge, -1 discharge, 0 idle for each block."""
    s = np.concatenate([[0], np.asarray(bits, dtype=int), [0]])
    return np.diff(s)


def all_bitstrings(n: int) -> np.ndarray:
    """Rows of bits for every integer 0..2^n-1; column k is bit k (qubit k)."""
    idx = np.arange(2 ** n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)


def qubo_diagonal(h: np.ndarray, J: np.ndarray, pairs: list[tuple[int, int]] | None = None,
                  const: float = 0.0) -> np.ndarray:
    """Value of const + sum h_i x_i + sum J_ij x_i x_j for every bit string.

    With pairs=None, J[k] couples bits k and k+1 (a chain).
    """
    n = len(h)
    if pairs is None:
        pairs = [(k, k + 1) for k in range(n - 1)]
    idx = np.arange(2 ** n, dtype=np.int64)
    out = np.full(2 ** n, const, dtype=float)
    for i in range(n):
        out += h[i] * ((idx >> i) & 1)
    for w, (i, j) in zip(J, pairs):
        out += w * (((idx >> i) & 1) & ((idx >> j) & 1))
    return out


def to_ising(h: np.ndarray, J: np.ndarray, pairs: list[tuple[int, int]] | None = None):
    """Write sum h_i x_i + sum J_ij x_i x_j with x = (1 - z) / 2.

    Returns (const, hz, Jz) so the value is const + sum hz_i z_i + sum Jz_ij z_i z_j.
    """
    n = len(h)
    if pairs is None:
        pairs = [(k, k + 1) for k in range(n - 1)]
    const = h.sum() / 2 + sum(J) / 4
    hz = -np.asarray(h, dtype=float) / 2
    Jz = np.asarray(J, dtype=float) / 4
    for w, (i, j) in zip(J, pairs):
        hz[i] -= w / 4
        hz[j] -= w / 4
    return const, hz, Jz


# ------------------------------------------------------------- action encoding

def action_qubo(prices: np.ndarray, bat: Battery, penalty: float | None = None):
    """The same problem with two bits per block: c_t (charge) and d_t (discharge).

    Bits 0..T-1 are c, bits T..2T-1 are d. Returns a cost to minimise,
    (const, h, J, pairs), equal to -revenue for valid schedules and larger for
    every invalid one. With S_t = sum_{u<=t} (c_u - d_u), the exact penalty is

        sum_{t<T} S_t (S_t - 1) + S_T^2 + sum_t c_t d_t,

    which is zero only when the state of charge stays in {0, 1}, the day ends
    empty, and no block both charges and discharges.
    """
    a, b = block_values(prices, bat)
    T = len(prices)
    n = 2 * T
    if penalty is None:
        penalty = float(np.abs(a).sum() + np.abs(b).sum()) + 1.0
    Q = np.zeros((n, n))  # upper-triangular quadratic terms
    lin = np.zeros(n)
    lin[:T] += b          # cost = -revenue = sum b c - sum a d
    lin[T:] -= a

    def add_square_terms(coef: np.ndarray, weight: float, linear_extra: np.ndarray | None = None):
        # weight * (coef . x)^2 = weight * sum_i coef_i^2 x_i + 2 weight sum_{i<j} coef_i coef_j x_i x_j
        nz = np.nonzero(coef)[0]
        for i in nz:
            lin[i] += weight * coef[i] ** 2
        for ii, i in enumerate(nz):
            for j in nz[ii + 1:]:
                Q[i, j] += 2 * weight * coef[i] * coef[j]
        if linear_extra is not None:
            lin[:] += linear_extra

    for t in range(T):
        coef = np.zeros(n)
        coef[:t + 1] = 1.0
        coef[T:T + t + 1] = -1.0
        if t < T - 1:
            add_square_terms(coef, penalty, -penalty * coef)  # S^2 - S
        else:
            add_square_terms(coef, penalty)                   # S^2
        Q[t, T + t] += penalty                                # c_t d_t
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if Q[i, j] != 0]
    J = np.array([Q[i, j] for i, j in pairs])
    return 0.0, lin, J, pairs


def action_feasible(c: np.ndarray, d: np.ndarray) -> bool:
    c = np.asarray(c, dtype=int)
    d = np.asarray(d, dtype=int)
    S = np.cumsum(c - d)
    return bool(np.all((S >= 0) & (S <= 1)) and S[-1] == 0 and not np.any(c & d))
