"""A fast statevector QAOA for problems with a diagonal cost.

The state after p layers is

    |psi> = M(beta_p) D(gamma_p) ... M(beta_1) D(gamma_1) |+>^n

with D(gamma) = exp(-i gamma C) and M(beta) = exp(-i beta sum_k X_k).
Many problems (a batch) are simulated at once, sharing one set of angles,
which is how angles are trained on past days and reused on new ones.
Gradients use the adjoint method, so one gradient costs about three runs.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def plus_state(batch: int, n: int) -> np.ndarray:
    return np.full((batch, 2 ** n), 2 ** (-n / 2), dtype=np.complex128)


def apply_mixer(psi: np.ndarray, beta: float, n: int) -> None:
    """In place: psi <- exp(-i beta sum_k X_k) psi."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    B = psi.shape[0]
    for k in range(n):
        v = psi.reshape(B, 2 ** (n - k - 1), 2, 2 ** k)
        a0 = v[:, :, 0, :].copy()
        v[:, :, 0, :] = c * a0 + s * v[:, :, 1, :]
        v[:, :, 1, :] = s * a0 + c * v[:, :, 1, :]


def apply_x_sum(psi: np.ndarray, n: int) -> np.ndarray:
    """Return (sum_k X_k) psi."""
    B = psi.shape[0]
    out = np.zeros_like(psi)
    for k in range(n):
        v = psi.reshape(B, 2 ** (n - k - 1), 2, 2 ** k)
        out += v[:, :, ::-1, :].reshape(B, -1)
    return out


def run(params: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Final states for a batch of diagonal costs, shape (batch, 2^n)."""
    cost = np.atleast_2d(cost)
    n = int(np.log2(cost.shape[1]))
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    psi = plus_state(cost.shape[0], n)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * cost)
        apply_mixer(psi, b, n)
    return psi


def energy_and_grad(params: np.ndarray, cost: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean over the batch of <C>, and its gradient by the adjoint method."""
    cost = np.atleast_2d(cost)
    B, N = cost.shape
    n = int(np.log2(N))
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    psi = run(params, cost)
    energy = float(np.mean(np.sum(np.abs(psi) ** 2 * cost, axis=1)))
    lam = cost * psi
    grad = np.zeros(2 * p)
    for l in range(p - 1, -1, -1):
        # d/dbeta_l: psi here is the state just after M(beta_l)
        grad[p + l] = 2 * np.mean(np.imag(np.sum(np.conj(lam) * apply_x_sum(psi, n), axis=1)))
        apply_mixer(psi, -betas[l], n)
        apply_mixer(lam, -betas[l], n)
        grad[l] = 2 * np.mean(np.imag(np.sum(np.conj(lam) * cost * psi, axis=1)))
        phase = np.exp(1j * gammas[l] * cost)
        psi *= phase
        lam *= phase
    return energy, grad


def normalise(cost: np.ndarray, hz: np.ndarray, Jz: np.ndarray) -> np.ndarray:
    """Centre a cost and divide by its spread over all bit strings.

    The spread of an Ising cost under the uniform distribution is
    sqrt(sum hz^2 + sum Jz^2), which needs no knowledge of the answer.
    """
    scale = np.sqrt(np.sum(hz ** 2) + np.sum(Jz ** 2))
    return (cost - cost.mean()) / scale


def interp(params: np.ndarray) -> np.ndarray:
    """Stretch depth-p angles to depth p+1 by linear interpolation (Zhou et al. 2020)."""
    p = len(params) // 2
    out = []
    for half in (params[:p], params[p:]):
        padded = np.concatenate([[0.0], half, [0.0]])
        new = [(i / p) * padded[i] + ((p - i) / p) * padded[i + 1] for i in range(p + 1)]
        out.append(np.array(new))
    return np.concatenate(out)


def train(cost_batch: np.ndarray, max_p: int, iters: int = 300, log=print,
          grid: tuple[int, int] = (38, 20)) -> dict[int, np.ndarray]:
    """Train one set of angles per depth on a batch of normalised costs.

    Depth 1 starts from a grid search; each deeper level starts from the
    previous level's angles, stretched by interp().
    """
    best = {}
    gs = np.linspace(0.02, 1.5, grid[0])
    bs = np.linspace(0.02, np.pi / 2 - 0.02, grid[1])
    grid = [(energy_and_grad(np.array([g, b]), cost_batch)[0], g, b) for g in gs for b in bs]
    _, g0, b0 = min(grid)
    x0 = np.array([g0, b0])
    for p in range(1, max_p + 1):
        if p > 1:
            x0 = interp(best[p - 1])
        res = minimize(energy_and_grad, x0, args=(cost_batch,), jac=True,
                       method="L-BFGS-B", options={"maxiter": iters})
        best[p] = res.x
        log(f"  p={p}: mean normalised energy {res.fun:.4f} ({res.nit} steps)")
    return best
