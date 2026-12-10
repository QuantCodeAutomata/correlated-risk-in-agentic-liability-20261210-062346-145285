"""Expected shortfall of finite discrete laws (paper Section 2, equation (1))."""

import cvxpy as cp
import numpy as np


def _validate(values: np.ndarray, probs: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if values.shape != probs.shape or values.ndim != 1:
        raise ValueError("values and probs must be 1-d arrays of equal length")
    if np.any(probs < -1e-15) or abs(probs.sum() - 1.0) > 1e-9:
        raise ValueError("probs must be a probability vector")
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must lie in (0, 1]")
    return values, probs


def es_discrete(values: np.ndarray, probs: np.ndarray, tau: float) -> float:
    """Average of the upper tail of mass tau, including the fractional atom at the quantile.

    Atoms are sorted by payout descending and probability is accumulated until tau is reached.
    """
    values, probs = _validate(values, probs, tau)
    order = np.argsort(-values, kind="stable")
    v, p = values[order], probs[order]
    cum_before = np.concatenate(([0.0], np.cumsum(p)[:-1]))
    taken = np.clip(tau - cum_before, 0.0, p)
    return float(np.dot(taken, v) / tau)


def es_ru(values: np.ndarray, probs: np.ndarray, tau: float) -> float:
    """ES via the Rockafellar-Uryasev representation inf_t {t + E(Z - t)_+ / tau}.

    The objective is convex piecewise linear in t, so the infimum is attained at an atom.
    """
    values, probs = _validate(values, probs, tau)
    t = values[:, None]
    objective = t[:, 0] + (probs[None, :] * np.maximum(values[None, :] - t, 0.0)).sum(axis=1) / tau
    return float(objective.min())


def es_ru_lp(values: np.ndarray, probs: np.ndarray, tau: float) -> float:
    """ES from the linear program min t + sum_i w_i u_i / tau, u_i >= z_i - t, u_i >= 0 (cvxpy)."""
    values, probs = _validate(values, probs, tau)
    t = cp.Variable()
    u = cp.Variable(len(values), nonneg=True)
    problem = cp.Problem(cp.Minimize(t + probs @ u / tau), [u >= values - t])
    problem.solve(solver=cp.SCIPY, scipy_options={"method": "highs"})
    return float(problem.value)
