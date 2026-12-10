"""Synthetic economies, record laws and random audit inputs for the experiments.

Economies are lists over states of lists of laws; a law is ``(probs, vectors)`` (see src/robust_es.py).
Record laws are arrays of shape (n_states, n_records) with entries P_theta(s).
"""

import numpy as np
from scipy.stats import binom


def bernoulli_economy(p: float) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Section 2 example: K=2, payouts (p, B) in state 1 and (B, p) in state 2, B ~ Bernoulli(p)."""
    probs = np.array([p, 1.0 - p])
    state1 = (probs, np.array([[p, 1.0], [p, 0.0]]))
    state2 = (probs, np.array([[1.0, p], [0.0, p]]))
    return [[state1], [state2]]


def binary_diagnostic_record_laws(error: float) -> np.ndarray:
    """Binary diagnostic with statewise error: P_1 = (1-error, error), P_2 = (error, 1-error)."""
    return np.array([[1.0 - error, error], [error, 1.0 - error]])


def three_state_economy() -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Section 3.1 example (p = 1/2): state theta puts probability 1/2 on v_theta and on 1 - v_theta."""
    v = [np.array([0.9, 0.6]), np.array([0.6, 0.9]), np.array([0.6, 0.6])]
    return [[(np.array([0.5, 0.5]), np.vstack([vt, 1.0 - vt]))] for vt in v]


def three_state_record_laws() -> np.ndarray:
    """Diagnostic laws (0,.5,.5), (.5,0,.5), (.5,.5,0) over records s=1,2,3 for states 1,2,3."""
    return np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])


def appendix_c_economy(p: float = 0.3) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Appendix C: two states, three architectures, two admitted laws per state, weights (.1, .15, .75)."""
    weights = np.array([0.1, 0.15, 0.75])
    first_two = {
        (0, 0): [(0.85, 0.30, 0.55), (0.45, 0.45, 0.65)],
        (0, 1): [(0.80, 0.32, 0.58), (0.50, 0.44, 0.62)],
        (1, 0): [(0.30, 0.90, 0.60), (0.45, 0.45, 0.65)],
        (1, 1): [(0.32, 0.84, 0.58), (0.44, 0.50, 0.64)],
    }
    economy: list[list[tuple[np.ndarray, np.ndarray]]] = [[], []]
    for (theta, _), (v1, v2) in first_two.items():
        v1, v2 = np.array(v1), np.array(v2)
        v3 = (p * np.ones(3) - weights[0] * v1 - weights[1] * v2) / weights[2]
        economy[theta].append((weights, np.vstack([v1, v2, v3])))
    return economy


def binary_report_record_laws(m: int, flip: float) -> np.ndarray:
    """Count of positive reports among m independent reports that flip the state with probability flip.

    State 1: count ~ Bin(m, 1-flip); state 2: count ~ Bin(m, flip). Columns are counts 0..m.
    """
    counts = np.arange(m + 1)
    return np.vstack([binom.pmf(counts, m, 1.0 - flip), binom.pmf(counts, m, flip)])


def reversed_loadings_economy(p: float, ell: float, h: float) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Appendix D.3 economy: payout p + g (B - p), loadings (ell, h) in state 1 and (h, ell) in state 2."""
    probs = np.array([p, 1.0 - p])

    def vectors(loadings: tuple[float, float]) -> np.ndarray:
        g = np.array(loadings)
        return np.vstack([p + g * (1.0 - p), p + g * (0.0 - p)])

    return [[(probs, vectors((ell, h)))], [(probs, vectors((h, ell)))]]


def random_equal_mean_law(rng: np.random.Generator, n_arch: int, p: float, n_atoms: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Random law on [0,1]^K with every coordinate mean exactly p (last atom solves the mean constraint)."""
    while True:
        weights = rng.dirichlet(np.ones(n_atoms) * 4.0)
        head = rng.uniform(0.0, 1.0, size=(n_atoms - 1, n_arch))
        last = (p - weights[:-1] @ head) / weights[-1]
        if np.all(last >= 0.0) and np.all(last <= 1.0):
            return weights, np.vstack([head, last])


def random_economy(rng: np.random.Generator, n_arch: int, p: float, n_atoms: int = 3) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Two states, one equal-mean law per state with general joint (dependent) payouts."""
    return [[random_equal_mean_law(rng, n_arch, p, n_atoms)] for _ in range(2)]


def random_record_laws(rng: np.random.Generator, n_records: int, tilt: float) -> tuple[np.ndarray, np.ndarray]:
    """Strictly positive, asymmetric record laws P (state 1) and Q (state 2) from an exponential family."""
    scores = np.linspace(-1.0, 1.0, n_records) + rng.normal(0.0, 0.2, n_records)
    base = rng.dirichlet(np.ones(n_records) * 3.0)
    p_law = base * np.exp(tilt * scores)
    q_law = base * np.exp(-tilt * scores * rng.uniform(0.5, 1.5))
    return p_law / p_law.sum(), q_law / q_law.sum()
