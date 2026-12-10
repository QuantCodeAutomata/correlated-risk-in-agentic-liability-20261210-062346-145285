"""Robust ES allocation programs (paper Section 2 equations (2)-(3), Section 3.1 endpoints, Section 4.2).

A *law* is a pair ``(probs, vectors)``: finitely many unit-payout vectors ``vectors[i]`` in [0,1]^K
with probabilities ``probs[i]``. An *economy* is a list over states of lists of admitted laws N_theta.
A *record law* array has shape (n_states, n_records) with entries P_theta(s), or
(n_family, n_states, n_records) for a family of record laws that nature may choose from.

Every minimax program is a linear program in epigraph form: allocations a_g in the simplex, a scalar r,
and for each scenario (state, law, record-law member) the Rockafellar-Uryasev constraints
t + sum_i w_i u_i / tau <= r, u_i >= a_g(i) . x_i + c_i - t, u_i >= 0, solved with cvxpy/HiGHS.
"""

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from src.es import es_discrete

Law = tuple[np.ndarray, np.ndarray]
Economy = list[list[Law]]
# (probs, groups, vectors, consts): atom i pays vectors[i] . a[groups[i]] + consts[i]
Scenario = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]

SOLVER_OPTIONS = {"method": "highs"}


def _contaminated(scenario: Scenario, delta: float, p: float) -> Scenario:
    """Mix with the common full-loss component of equation (11): p*delta at 1, (1-p)*delta at 0."""
    if delta == 0.0:
        return scenario
    probs, groups, vectors, consts = scenario
    k = vectors.shape[1]
    return (
        np.concatenate([(1.0 - delta) * probs, [p * delta, (1.0 - p) * delta]]),
        np.concatenate([groups, [0, 0]]).astype(int),
        np.vstack([vectors, np.zeros((2, k))]),
        np.concatenate([consts, [1.0, 0.0]]),
    )


def build_scenarios(
    economy: Economy,
    record_laws: np.ndarray | None = None,
    delta: float = 0.0,
    p: float | None = None,
) -> tuple[list[Scenario], int]:
    """Scenarios (one per state, admitted law and record-law member) and the number of allocation groups.

    Without record laws a single static allocation is used (one group). With record laws the allocation
    is chosen separately for each record s (group s), as in equation (3).
    """
    if delta > 0.0 and p is None:
        raise ValueError("p is required for a positive contamination cap")
    scenarios: list[Scenario] = []
    if record_laws is None:
        n_groups = 1
        for laws in economy:
            for probs, vectors in laws:
                keep = np.asarray(probs) > 0
                probs, vectors = np.asarray(probs)[keep], np.asarray(vectors)[keep]
                scen = (probs, np.zeros(len(probs), dtype=int), vectors, np.zeros(len(probs)))
                scenarios.append(_contaminated(scen, delta, p))
        return scenarios, n_groups
    record_laws = np.asarray(record_laws, dtype=float)
    if record_laws.ndim == 2:
        record_laws = record_laws[None]
    if record_laws.shape[1] != len(economy):
        raise ValueError("record laws must have one row per state")
    if np.any(np.abs(record_laws.sum(axis=2) - 1.0) > 1e-9):
        raise ValueError("each state-conditional record law must sum to one")
    n_groups = record_laws.shape[2]
    for member in record_laws:
        for theta, laws in enumerate(economy):
            for probs, vectors in laws:
                probs, vectors = np.asarray(probs), np.asarray(vectors)
                rec = np.repeat(np.arange(n_groups), len(probs))
                w = (member[theta][:, None] * probs[None, :]).ravel()
                x = np.tile(vectors, (n_groups, 1))
                keep = w > 0
                scen = (w[keep], rec[keep], x[keep], np.zeros(int(keep.sum())))
                scenarios.append(_contaminated(scen, delta, p))
    return scenarios, n_groups


def solve_minimax(scenarios: list[Scenario], n_groups: int, n_arch: int, tau: float) -> dict:
    """min over allocations (one simplex vector per group) of the max over scenarios of ES at tail mass tau.

    Returns {"charge": optimal worst-case ES, "allocation": array (n_groups, n_arch)}.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must lie in (0, 1]")
    a = cp.Variable(n_groups * n_arch, nonneg=True)
    r = cp.Variable()
    simplex = sp.kron(sp.eye(n_groups), np.ones((1, n_arch)), format="csr")
    constraints = [simplex @ a == 1]
    for probs, groups, vectors, consts in scenarios:
        n = len(probs)
        rows = np.repeat(np.arange(n), n_arch)
        cols = (groups[:, None] * n_arch + np.arange(n_arch)[None, :]).ravel()
        mat = sp.csr_matrix((vectors.ravel(), (rows, cols)), shape=(n, n_groups * n_arch))
        t = cp.Variable()
        u = cp.Variable(n, nonneg=True)
        constraints += [t + probs @ u / tau <= r, u >= mat @ a + consts - t]
    problem = cp.Problem(cp.Minimize(r), constraints)
    problem.solve(solver=cp.SCIPY, scipy_options=SOLVER_OPTIONS)
    if problem.status != "optimal":
        raise RuntimeError(f"LP not solved to optimality: {problem.status}")
    return {"charge": float(r.value), "allocation": np.asarray(a.value).reshape(n_groups, n_arch)}


def robust_charge(
    economy: Economy,
    tau: float,
    record_laws: np.ndarray | None = None,
    delta: float = 0.0,
    p: float | None = None,
) -> dict:
    """R_tau^0 (record_laws=None, equation (2)) or R_tau^E (equation (3)), optionally contaminated by delta."""
    scenarios, n_groups = build_scenarios(economy, record_laws, delta, p)
    n_arch = np.asarray(economy[0][0][1]).shape[1]
    return solve_minimax(scenarios, n_groups, n_arch, tau)


def perfect_information_charge(economy: Economy, tau: float, delta: float = 0.0, p: float | None = None) -> dict:
    """Charge when the state itself is the record (allocation chosen separately per state)."""
    return robust_charge(economy, tau, np.eye(len(economy)), delta, p)


def endpoint(economy: Economy, states: list[int] | None = None) -> dict:
    """r_inf(T) = min_a max_{theta in T} L_theta(a) with L_theta(a) the essential supremum of a.X (Section 3.1)."""
    states = list(range(len(economy))) if states is None else list(states)
    n_arch = np.asarray(economy[0][0][1]).shape[1]
    a = cp.Variable(n_arch, nonneg=True)
    r = cp.Variable()
    constraints = [cp.sum(a) == 1]
    for theta in states:
        for probs, vectors in economy[theta]:
            support = np.asarray(vectors)[np.asarray(probs) > 0]
            constraints.append(support @ a <= r)
    problem = cp.Problem(cp.Minimize(r), constraints)
    problem.solve(solver=cp.SCIPY, scipy_options=SOLVER_OPTIONS)
    if problem.status != "optimal":
        raise RuntimeError(f"endpoint LP not solved to optimality: {problem.status}")
    return {"charge": float(r.value), "allocation": np.asarray(a.value)}


def perfect_information_endpoint(economy: Economy) -> float:
    """r_inf^PI = max_theta min_a L_theta(a) (Section 3.2)."""
    return max(endpoint(economy, [theta])["charge"] for theta in range(len(economy)))


def record_overlap(record_laws: np.ndarray) -> float:
    """O_E = sum_s min_theta P_theta(s) (Section 3.1)."""
    return float(np.min(np.asarray(record_laws), axis=0).sum())


def record_state_sets(record_laws: np.ndarray) -> list[list[int]]:
    """Theta_s = {theta : P_theta(s) > 0} for each possible record s."""
    laws = np.asarray(record_laws)
    return [list(np.flatnonzero(laws[:, s] > 0)) for s in range(laws.shape[1]) if np.any(laws[:, s] > 0)]


def limiting_gain_factor(economy: Economy, record_laws: np.ndarray) -> dict:
    """Bracket of equation (6): r_inf(Theta) - max_s r_inf(Theta_s), with per-record endpoints."""
    static = endpoint(economy)["charge"]
    per_record = [endpoint(economy, states)["charge"] for states in record_state_sets(record_laws)]
    return {"static_endpoint": static, "record_endpoints": per_record, "gain": static - max(per_record)}


def routed_charge(economy: Economy, allocations: np.ndarray, record_laws: np.ndarray, tau: float) -> float:
    """Worst-case ES (over states and admitted laws) of a fixed routing rule a(s), exact discrete ES.

    allocations has shape (n_records, n_arch); record_laws has shape (n_states, n_records).
    """
    allocations = np.asarray(allocations, dtype=float)
    record_laws = np.asarray(record_laws, dtype=float)
    worst = -np.inf
    for theta, laws in enumerate(economy):
        for probs, vectors in laws:
            probs, vectors = np.asarray(probs), np.asarray(vectors)
            values = (allocations @ vectors.T).ravel()
            weights = (record_laws[theta][:, None] * probs[None, :]).ravel()
            keep = weights > 0
            worst = max(worst, es_discrete(values[keep], weights[keep] / weights[keep].sum(), tau))
    return float(worst)
