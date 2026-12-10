"""Private production of evidence (paper Section 5, Appendices D and G): record laws, incentive audit,
complete-liability programs, the Appendix D.3 construction and the one-test enforceable price."""

import cvxpy as cp
import numpy as np

from src.es import es_discrete

SOLVER_OPTIONS = {"method": "highs"}


def error_rate(effort: np.ndarray | float, kappa: float) -> np.ndarray | float:
    """Exponential accuracy eps(e) = (1/2) exp(-kappa e) (Section 5)."""
    return 0.5 * np.exp(-kappa * np.asarray(effort, dtype=float))


def grid_h(kappa: float, step: float) -> float:
    """Finite-deviation constant H_g = (e^{kappa d} - 1)/d for effort grid spacing d (Appendix G.2)."""
    return float(np.expm1(kappa * step) / step)


def panel_record_laws(efforts: np.ndarray, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    """Ordered-bit record laws (P, Q) of independent binary tests; bit 1 points to state 0 (Q is the reflection of P)."""
    eps = error_rate(efforts, kappa)
    p_law = np.ones(1)
    q_law = np.ones(1)
    for e in eps:
        p_law = np.concatenate([p_law * e, p_law * (1 - e)])
        q_law = np.concatenate([q_law * (1 - e), q_law * e])
    return p_law, q_law


def exponential_family_laws(r: np.ndarray, h: np.ndarray, effort: float) -> tuple[np.ndarray, np.ndarray]:
    """P_e(s) proportional to r_s exp(e h_s) paired with Q_e(s) proportional to r_s exp(-e h_s) (Appendix D.1)."""
    p_law = r * np.exp(effort * h)
    q_law = r * np.exp(-effort * h)
    return p_law / p_law.sum(), q_law / q_law.sum()


def max_record_ratio(p_new: np.ndarray, q_new: np.ndarray, p_old: np.ndarray, q_old: np.ndarray) -> float:
    """Largest multiplier max_s max{P_d(s)/P(s), Q_d(s)/Q(s)} of record probabilities after a cost reduction (condition (17))."""
    return float(max((p_new / p_old).max(), (q_new / q_old).max()))


def producer_value(p_law: np.ndarray, q_law: np.ndarray, w0: np.ndarray, w1: np.ndarray, pi0: float) -> float:
    """W(P,Q) = sum_s max_m {pi_0 P(s) W_0(m) + pi_1 Q(s) W_1(m)} for a payment menu (W_0, W_1) (Appendix D.1)."""
    gains = pi0 * np.outer(p_law, w0) + (1 - pi0) * np.outer(q_law, w1)
    return float(gains.max(axis=1).sum())


def complete_liability_program(
    efforts: np.ndarray, tau: float, kappa: float, p: float, ell: float, h: float, m_book: float, lam: float,
    setup: float, static_price: float, step: float, pi0: float,
) -> dict:
    """Largest cost coefficient omega of a funded contract with a panel of binary tests (Appendix D.4 style program).

    Variables: allocation a(s) per record, nonnegative payments T_theta(m, b) by state, message and claim outcome b,
    and omega. Constraints: truthful reporting, no cost-reducing deviation by any single test (finite reduction `step`,
    followed by the best report), participation, and funding F + Pi_tau(Z) <= P_tau^0 with
    Pi = max_theta {(1-lam) E Z + lam ES(Z)} over the joint claims-and-payments law (ES in Rockafellar-Uryasev form).
    """
    n_tests = len(efforts)
    p_law, q_law = panel_record_laws(efforts, kappa)
    n_rec = len(p_law)
    cost = float(np.sum(efforts))
    pr_b = np.array([p, 1.0 - p])  # claim outcome b = 1 (B = 1) and b = 0
    # unit payout of architecture k in state theta, outcome b: p + g (B - p), loadings reversed across states
    loadings = np.array([[ell, h], [h, ell]])
    x = np.stack([np.stack([p + loadings[th] * (1 - p), p + loadings[th] * (0 - p)]) for th in range(2)])  # (state, b, arch)

    omega = cp.Variable(nonneg=True)
    alloc = cp.Variable((n_rec, 2), nonneg=True)
    pay = [cp.Variable((n_rec, 2), nonneg=True) for _ in range(2)]  # pay[theta][m, b]
    w = [pay[th] @ pr_b for th in range(2)]  # W_theta(m)
    pis = (pi0, 1.0 - pi0)
    laws = (p_law, q_law)
    cons = [cp.sum(alloc, axis=1) == 1]
    value = sum(pis[0] * laws[0][s] * w[0][s] + pis[1] * laws[1][s] * w[1][s] for s in range(n_rec))
    for s in range(n_rec):
        for m in range(n_rec):
            cons.append(pis[0] * laws[0][s] * w[0][s] + pis[1] * laws[1][s] * w[1][s]
                        >= pis[0] * laws[0][s] * w[0][m] + pis[1] * laws[1][s] * w[1][m])
    cons.append(value >= omega * cost)
    for i in range(n_tests):
        if efforts[i] < step:
            continue
        dev = np.array(efforts, dtype=float)
        dev[i] -= step
        p_d, q_d = panel_record_laws(dev, kappa)
        v = cp.Variable(n_rec)
        for s in range(n_rec):
            for m in range(n_rec):
                cons.append(v[s] >= pis[0] * p_d[s] * w[0][m] + pis[1] * q_d[s] * w[1][m])
        cons.append(cp.sum(v) <= value - omega * step)
    for th in range(2):
        weights = np.outer(laws[th], pr_b)  # (record, outcome)
        claim = cp.hstack([m_book * (alloc @ x[th][b]) for b in range(2)])  # (2 * n_rec) ordered as [b][s]
        pay_flat = cp.hstack([pay[th][:, b] for b in range(2)])
        z = claim + pay_flat
        w_flat = np.concatenate([weights[:, b] for b in range(2)])
        t = cp.Variable()
        u = cp.Variable(2 * n_rec, nonneg=True)
        cons.append(u >= z - t)
        mean = w_flat @ z
        cons.append((1 - lam) * mean + lam * (t + w_flat @ u / tau) <= static_price - setup)
    problem = cp.Problem(cp.Maximize(omega), cons)
    problem.solve(solver=cp.SCIPY, scipy_options=SOLVER_OPTIONS)
    if problem.status == "infeasible":  # no contract covers setup plus the complete liability: nothing is funded
        return {"omega": 0.0, "total_payment": 0.0, "cost": cost, "funded": False}
    if problem.status != "optimal":
        raise RuntimeError(f"complete-liability program not optimal: {problem.status}")
    return {"omega": float(omega.value), "total_payment": float(value.value), "cost": cost, "funded": True}


def d3_construction(tau: float, kappa: float, p: float, ell: float, h: float, m_book: float, lam: float, setup: float,
                    static_charge: float) -> dict:
    """Appendix D.3 contract and its quantities at tail mass tau < p (uniform producer prior)."""
    v_star = lam * m_book * (1 - p) * (h - ell) / 2.0
    a_gap = v_star - setup
    a = a_gap / (4 * p * v_star)
    b = a_gap / (4 * (1 - lam) * (1 - p))
    eps = a * tau
    effort = -np.log(2 * a * tau) / kappa
    omega = kappa * a_gap**2 / (16 * p * v_star * (1 - lam)) * tau
    static_price = m_book * (p + lam * (static_charge - p))

    def price(bonus: float) -> float:
        worst = -np.inf
        for state in range(2):
            vals, probs = [], []
            for correct, pc in ((True, 1 - eps), (False, eps)):
                g = ell if correct else h
                for claim_b, pb in ((1, p), (0, 1 - p)):
                    y = p + g * (claim_b - p)
                    vals.append(m_book * y + (bonus if (claim_b == 0 and correct) else 0.0))
                    probs.append(pc * pb)
            vals, probs = np.array(vals), np.array(probs)
            worst = max(worst, (1 - lam) * float(vals @ probs) + lam * es_discrete(vals, probs, tau))
        return worst

    price_bonus, price_plain = price(b), price(0.0)
    efforts = np.linspace(0.0, 4 * effort + 1.0, 40001)
    util = (1 - p) * b * (1 - error_rate(efforts, kappa)) - omega * efforts
    return {
        "v_star": v_star, "A": a_gap, "a": a, "b": b, "eps": eps, "effort": effort, "omega": omega,
        "omega_over_tau": omega / tau, "omega_foc": kappa * eps * (1 - p) * b,
        "gross_saving": static_price - price_plain, "gross_saving_closed": v_star * (1 - 2 * p * eps / tau),
        "premium_increase": price_bonus - price_plain, "premium_increase_closed": (1 - lam) * (1 - p) * b * (1 - eps),
        "slack": static_price - setup - price_bonus, "static_price": static_price,
        "bonus_gap": m_book * ell - b,
        "utility": float((1 - p) * b * (1 - eps) - omega * effort),
        "utility_argmax_effort": float(efforts[np.argmax(util)]),
        "utility_argmax_gap": float(abs(efforts[np.argmax(util)] - effort)),
        "utility_inverted": float((1 - p) * b * eps - omega * effort),
        "utility_constant": float((1 - p) * b / 2 - omega * effort),
        "utility_zero_effort": float((1 - p) * b / 2),
    }


def best_panel_correctness(efforts: np.ndarray, kappa: float) -> float:
    """Best attainable probability of identifying the state from an ordered panel (maximum likelihood, uniform prior)."""
    p_law, q_law = panel_record_laws(efforts, kappa)
    return float(0.5 * np.maximum(p_law, q_law).sum())


def one_test_price(tau: float, effort_grid: np.ndarray, p: float, v_star: float, setup: float) -> tuple[float, float]:
    """Best grid effort and unit price of one test with recommendation routing, gross saving V*[1 - 2 p eps/tau] (Appendix G.2)."""
    a_gap = v_star - setup
    eps = error_rate(effort_grid, 1.0)
    valid = p * eps < tau
    gross = v_star * (1 - 2 * p * eps / tau)
    price = np.where(valid, np.maximum(gross - setup, 0.0) / effort_grid, 0.0)
    j = int(np.argmax(price))
    assert a_gap > 0
    return float(effort_grid[j]), float(price[j])
