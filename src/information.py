"""Record laws, overlap, Chernoff information and routed savings for binary evidence designs.

Symbols follow the paper: P, Q are the record laws in the two states, O = sum_s min(P, Q) is the
overlap (Section 3.1), J = -log sum_s sqrt(P Q) is the Chernoff (Hellinger) information (Section 3.2),
A_d = sum_t J_t for a product design (Appendix A.5).
"""

import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp
from scipy.stats import binom

from src.es import es_discrete

TIE_TOLERANCE = 1e-12  # relative tolerance for likelihood-ratio ties


def chernoff_information(eps: float) -> float:
    """J = -log(2 sqrt(eps (1-eps))) of a symmetric binary source with error eps (Section 3.2)."""
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must lie in (0, 1/2)")
    return float(-np.log(2.0 * np.sqrt(eps * (1.0 - eps))))


def variance_constant(eps: float, cost: float) -> float:
    """nu = [log((1-eps)/eps)]^2 / c of a symmetric binary source (Appendix A.5)."""
    return float(np.log((1.0 - eps) / eps) ** 2 / cost)


def overlap(p_law: np.ndarray, q_law: np.ndarray) -> float:
    """O = sum_s min(P(s), Q(s)) (Section 3.1)."""
    return float(np.minimum(p_law, q_law).sum())


def log_information(log_p: np.ndarray, log_q: np.ndarray) -> float:
    """J = -log sum_s sqrt(P(s) Q(s)) evaluated in log space."""
    return float(-logsumexp(0.5 * (log_p + log_q)))


def information(p_law: np.ndarray, q_law: np.ndarray) -> float:
    """Chernoff information of the pair (P, Q), -log of the Hellinger affinity."""
    return -float(np.log(np.sqrt(p_law * q_law).sum()))


def binary_count_laws(k: int, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Count of positive reports among k symmetric tests of error eps: P = Bin(k, 1-eps), Q = Bin(k, eps)."""
    counts = np.arange(k + 1)
    return binom.pmf(counts, k, 1.0 - eps), binom.pmf(counts, k, eps)


def shared_error_log_laws(n: int, eta: float, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """log P_n(k), log Q_n(k) with P_n(k) = (1-eta) b_n(k;1-eps) + eta b_n(k;eps), Q_n(k) = P_n(n-k) (Appendix A.6)."""
    counts = np.arange(n + 1)
    if eta == 0.0:
        log_p = binom.logpmf(counts, n, 1.0 - eps)
    else:
        log_p = np.logaddexp(
            np.log1p(-eta) + binom.logpmf(counts, n, 1.0 - eps),
            np.log(eta) + binom.logpmf(counts, n, eps),
        )
    return log_p, log_p[::-1].copy()


def majority_error(k: int, eps: float) -> float:
    """alpha_k = Pr{Bin(k,1-eps) < k/2} + .5 Pr{Bin(k,1-eps) = k/2} (Appendix A.5)."""
    below = binom.cdf(np.ceil(k / 2.0) - 1, k, 1.0 - eps)
    tie = binom.pmf(k // 2, k, 1.0 - eps) if k % 2 == 0 else 0.0
    return float(below + 0.5 * tie)


def majority_errors(k_max: int, eps: float) -> np.ndarray:
    """alpha_k for k = 1..k_max."""
    return np.array([majority_error(k, eps) for k in range(1, k_max + 1)])


def routed_payout_law(alpha: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Payout law of majority routing in the Bernoulli economy: 1 w.p. alpha*p, p w.p. 1-alpha, 0 w.p. alpha*(1-p)."""
    return np.array([1.0, p, 0.0]), np.array([alpha * p, 1.0 - alpha, alpha * (1.0 - p)])


def static_charge_bernoulli(p: float, tau: float) -> float:
    """R_tau^0 of the Bernoulli economy for tau <= p: (1+p)/2 (Section 2)."""
    if tau > p:
        raise ValueError("closed form holds for tau <= p")
    return (1.0 + p) / 2.0


def majority_saving(alpha: float, p: float, tau: float, m_lambda: float = 1.0) -> float:
    """V = M*lambda*(R_tau^0 - ES of the routed payout) with exact ES (fractional atoms), tau <= p."""
    values, probs = routed_payout_law(alpha, p)
    return m_lambda * (static_charge_bernoulli(p, tau) - es_discrete(values, probs, tau))


def majority_saving_closed_form(alpha: float, p: float, tau: float, m_lambda: float = 1.0) -> float:
    """M*lambda*[(1-p)/2 - alpha p (1-p)/tau]_+ on the branch alpha*p < tau (Appendix A.5)."""
    return m_lambda * max((1.0 - p) / 2.0 - alpha * p * (1.0 - p) / tau, 0.0)


def ml_routing_bernoulli(p_law: np.ndarray, q_law: np.ndarray) -> np.ndarray:
    """Maximum-likelihood routing for the Bernoulli economy: architecture 1 where P > Q, 2 where Q > P, split at ties."""
    p_law, q_law = np.asarray(p_law), np.asarray(q_law)
    tie = np.isclose(p_law, q_law, rtol=TIE_TOLERANCE, atol=0.0)
    first = np.where(tie, 0.5, (p_law > q_law).astype(float))
    return np.column_stack([first, 1.0 - first])


def ml_routed_saving(p_law: np.ndarray, q_law: np.ndarray, p: float, tau: float, m_lambda: float = 1.0) -> float:
    """Saving of ML routing on the record pair (P, Q): ES of the routed payout in each state, worst case."""
    alloc = ml_routing_bernoulli(p_law, q_law)
    probs = np.array([p, 1.0 - p])
    worst = -np.inf
    for law, arch_const in ((p_law, 0), (q_law, 1)):
        # state 1: architecture 1 pays p, architecture 2 pays B; state 2 mirrored
        const_weight = alloc[:, arch_const]
        risky_weight = alloc[:, 1 - arch_const]
        values = np.concatenate([const_weight * p + risky_weight * 1.0, const_weight * p + risky_weight * 0.0])
        weights = np.concatenate([law * probs[0], law * probs[1]])
        keep = weights > 0
        worst = max(worst, es_discrete(values[keep], weights[keep] / weights[keep].sum(), tau))
    return m_lambda * (static_charge_bernoulli(p, tau) - worst)


def heterogeneous_majority_error(counts: list[int], errors: list[float]) -> float:
    """Statewise error of symmetric ML routing (tie split) for independent sources of different errors.

    The log-likelihood ratio is sum_t (2 n_t - k_t) log((1-eps_t)/eps_t) with n_t ~ Bin(k_t, 1-eps_t) in state 1.
    """
    llr = np.zeros(1)
    prob = np.ones(1)
    for k, eps in zip(counts, errors):
        if k == 0:
            continue
        weight = np.log((1.0 - eps) / eps)
        n = np.arange(k + 1)
        step_llr = (2 * n - k) * weight
        step_prob = binom.pmf(n, k, 1.0 - eps)
        llr = (llr[:, None] + step_llr[None, :]).ravel()
        prob = (prob[:, None] * step_prob[None, :]).ravel()
    scale = max(1.0, float(np.abs(llr).max()))
    tie = np.abs(llr) <= 1e-9 * scale
    return float(prob[llr < -1e-9 * scale].sum() + 0.5 * prob[tie].sum())


def product_overlap(laws: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """O of the product record of independent sources given as (P_i, Q_i) pairs (full enumeration)."""
    p_joint = np.ones(1)
    q_joint = np.ones(1)
    for p_law, q_law in laws:
        p_joint = np.outer(p_joint, p_law).ravel()
        q_joint = np.outer(q_joint, q_law).ravel()
    return overlap(p_joint, q_joint)


def contaminate(p_law: np.ndarray, q_law: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """P^gamma = (1-gamma) P + gamma Q, Q^gamma = (1-gamma) Q + gamma P (Section 4.1)."""
    if not 0.0 <= gamma < 0.5:
        raise ValueError("gamma must lie in [0, 1/2)")
    return (1 - gamma) * p_law + gamma * q_law, (1 - gamma) * q_law + gamma * p_law


def minimax_classification_error(p_law: np.ndarray, q_law: np.ndarray) -> float:
    """alpha_E: smallest attainable maximum of the two statewise errors over randomized classifiers (LP)."""
    n = len(p_law)
    # variables: phi(s) = Pr(decide state 1 | s) for each s, and the error bound e
    c = np.zeros(n + 1)
    c[-1] = 1.0
    a_ub = np.vstack([np.concatenate([-p_law, [-1.0]]), np.concatenate([q_law, [-1.0]])])
    b_ub = np.array([-p_law.sum(), 0.0])
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=[(0, 1)] * n + [(0, None)], method="highs")
    if res.status != 0:
        raise RuntimeError("classification LP failed")
    return float(res.x[-1])
