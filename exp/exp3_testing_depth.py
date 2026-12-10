"""Experiment 3: optimal testing depth with source-level labeling errors (Proposition 8, Appendix A.6)."""

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

from src import config as cfg
from src.information import (
    chernoff_information, log_information, majority_error, majority_saving, ml_routed_saving, overlap, product_overlap,
    shared_error_log_laws,
)
from src.reporting import RESULTS_DIR, check_row, save_json, save_table
from src.robust_es import robust_charge
from data.generate_synthetic import bernoulli_economy

C1 = cfg.EXP3_C1


def info_curve(n_max: int, eta: float, eps: float) -> np.ndarray:
    """J_n for n = 1..n_max from the count laws P_n, Q_n (Appendix A.6)."""
    return np.array([log_information(*shared_error_log_laws(n, eta, eps)) for n in range(1, n_max + 1)])


def ordered_record_information(n: int, eta: float, eps: float) -> float:
    """Information of the full ordered record of n observations by enumeration (small n), to check sufficiency of the count."""
    total = 0.0
    for bits in itertools.product([0, 1], repeat=n):
        k = sum(bits)
        like = lambda e: e ** (n - k) * (1 - e) ** k  # noqa: E731
        p = (1 - eta) * like(eps) + eta * like(1 - eps)
        q = (1 - eta) * like(1 - eps) + eta * like(eps)
        total += np.sqrt(p * q)
    return float(-np.log(total))


def i_eta(eta: float) -> float:
    """I_eta = -log(2 sqrt(eta (1-eta))) (Proposition 8)."""
    return chernoff_information(eta)


def monotone_and_limit() -> tuple[pd.DataFrame, list[dict]]:
    """J_n nondecreasing in n, bounded by I_eta, converging to I_eta; data-processing bound by the majority estimate of U."""
    rows, bad_mono, bad_cap, bad_dp = [], 0, 0, 0
    for eta in cfg.EXP3_ETA_GRID:
        for eps in cfg.EXP3_EPS_GRID:
            j = info_curve(cfg.EXP3_N_MAX, eta, eps)
            j_big = log_information(*shared_error_log_laws(cfg.EXP3_N_MAX_LIMIT, eta, eps))
            ieta = i_eta(eta)
            bad_mono += int((np.diff(j) < -1e-12).any())
            bad_cap += int(j_big > ieta + 1e-9)
            # majority estimate of U = theta XOR B: error eta + (1-2 eta) e_n with e_n the majority error of n tests
            err = eta + (1 - 2 * eta) * np.array([majority_error(n, eps) for n in (1, 10, 100, 300)])
            info_u = -np.log(2 * np.sqrt(err * (1 - err)))
            j_sel = j[[0, 9, 99, 299]]
            bad_dp += int((info_u > j_sel + 1e-9).any())
            rows.append({"eta": eta, "eps": eps, "J_1": j[0], "J_10": j[9], "J_300": j[-1], f"J_{cfg.EXP3_N_MAX_LIMIT}": j_big,
                         "I_eta": ieta, "gap_at_limit_depth": ieta - j_big, "nondecreasing": bool((np.diff(j) >= -1e-12).all())})
    table = pd.DataFrame(rows)
    n = len(table)
    gaps = table.gap_at_limit_depth
    return table, [
        check_row("J_n nondecreasing in n for every (eta, eps)", bad_mono == 0, f"{n} pairs, n = 1..{cfg.EXP3_N_MAX}"),
        check_row("J_n <= I_eta and J_n -> I_eta (gap at deepest n is small)", bad_cap == 0 and bool((gaps < 5e-3).all()),
                  f"max gap {gaps.max():.2e} at n={cfg.EXP3_N_MAX_LIMIT}"),
        check_row("information of the majority estimate of U never exceeds J_n (data processing)", bad_dp == 0, f"{n} pairs"),
        check_row("count is sufficient: J_n equals the information of the ordered record (n <= 10)",
                  all(abs(ordered_record_information(n_, eta, eps) - log_information(*shared_error_log_laws(n_, eta, eps))) < 1e-10
                      for n_ in (1, 2, 5, 10) for eta in (0.05, 0.3) for eps in (0.1, 0.4)), "enumerated records"),
    ]


def likelihood_ratio_bounds() -> list[dict]:
    """P_n(k)/Q_n(k) lies in [eta/(1-eta), (1-eta)/eta] at every depth (uniform variance condition)."""
    ok, worst_lo, worst_hi = True, np.inf, 0.0
    for eta in cfg.EXP3_ETA_GRID:
        for eps in cfg.EXP3_EPS_GRID:
            for n in (1, 5, 20, 100, 300):
                lp, lq = shared_error_log_laws(n, eta, eps)
                lr = np.exp(lp - lq)
                lo, hi = eta / (1 - eta), (1 - eta) / eta
                ok &= bool(((lr >= lo * (1 - 1e-9)) & (lr <= hi * (1 + 1e-9))).all())
                worst_lo, worst_hi = min(worst_lo, (lr.min() - lo) / lo), max(worst_hi, lr.max() / hi)
    return [check_row("likelihood ratio of the mixture laws lies in [eta/(1-eta), (1-eta)/eta] at every depth", ok,
                      f"min relative margin above lower bound {worst_lo:.2e}; max ratio to upper bound {worst_hi:.6f}")]


def depth_search() -> tuple[pd.DataFrame, list[dict]]:
    """Maximizers of J_n/(c0 + c1 n); single switch in z = c0/c1; extremes nondecreasing in z."""
    rows, bad_switch, bad_monotone, n_saturated = [], 0, 0, 0
    n_grid = np.arange(1, cfg.EXP3_N_MAX + 1)
    for eta in cfg.EXP3_ETA_GRID:
        for eps in cfg.EXP3_EPS_GRID:
            j = info_curve(cfg.EXP3_N_MAX, eta, eps)
            prev_lo = prev_hi = 0
            for z in cfg.EXP3_FEE_RATIO_FINE:
                ratio = j / (z * C1 + C1 * n_grid)
                top = np.flatnonzero(ratio >= ratio.max() * (1 - 1e-12)) + 1
                lo, hi = int(top.min()), int(top.max())
                bad_monotone += int(lo < prev_lo or hi < prev_hi)
                prev_lo, prev_hi = lo, hi
            for z in cfg.EXP3_FEE_RATIOS:
                ratio = j / (z * C1 + C1 * n_grid)
                top = np.flatnonzero(ratio >= ratio.max() * (1 - 1e-12)) + 1
                rows.append({"eta": eta, "eps": eps, "z": z, "smallest_maximizer": int(top.min()), "largest_maximizer": int(top.max()),
                             "n_maximizers": len(top), "max_info_per_cost": float(ratio.max()), "at_grid_edge": bool(top.max() == cfg.EXP3_N_MAX)})
            # switching inequality: n2 > n1 is weakly preferred iff z (J2 - J1) >= J1 n2 - J2 n1
            for n1, n2 in [(1, 2), (1, 5), (2, 10), (5, 30), (10, 100), (20, 300)]:
                j1, j2 = j[n1 - 1], j[n2 - 1]
                if j2 - j1 < 1e-9:  # J saturated at machine precision: the deeper source is dominated (J2 = J1)
                    n_saturated += 1
                    continue
                z_star = (j1 * n2 - j2 * n1) / (j2 - j1)
                signs = []
                for z in np.geomspace(max(z_star, 1e-9) / 50, max(z_star, 1e-9) * 50 + 1, 60):
                    prefers = j2 / (z + n2) >= j1 / (z + n1) * (1 - 1e-12)
                    signs.append((prefers, z * (j2 - j1) >= j1 * n2 - j2 * n1 - 1e-12))
                agree = all(a == b for a, b in signs)
                flips = sum(signs[i][0] != signs[i + 1][0] for i in range(len(signs) - 1))
                bad_switch += int((not agree) or flips > 1)
    table = pd.DataFrame(rows)
    return table, [
        check_row("preference between two depths agrees with z(J2-J1) >= J1 n2 - J2 n1 and flips at most once in z",
                  bad_switch == 0, f"{len(cfg.EXP3_ETA_GRID) * len(cfg.EXP3_EPS_GRID) * 6 - n_saturated} (eta, eps, depth pair) cases; {n_saturated} pairs skipped with J2 = J1 to machine precision"),
        check_row("smallest and largest maximizing depths are nondecreasing in z", bad_monotone == 0,
                  f"{len(cfg.EXP3_FEE_RATIO_FINE)} fee ratios per (eta, eps)"),
        check_row("maximizing depth sets are finite and interior to the depth grid at the tabulated fee ratios (z <= 10)",
                  bool((~table.at_grid_edge).all()), f"{int(table.at_grid_edge.sum())} cases at the grid edge"),
    ]


def zero_error_boundary() -> tuple[pd.DataFrame, list[dict]]:
    """eta = 0: J_n = n I_eps, tilted variance <= n [log((1-eps)/eps)]^2, rate n I_eps/(c0 + c1 n) monotone in n."""
    rows, err_j, rate_increasing = [], 0.0, True
    n_grid = np.arange(1, cfg.EXP3_N_MAX + 1)
    for eps in cfg.EXP3_EPS_GRID:
        i_eps = chernoff_information(eps)
        j = info_curve(cfg.EXP3_N_MAX, 0.0, eps)
        err_j = max(err_j, float(np.abs(j - i_eps * n_grid).max()))
        for n in (1, 10, 100):
            k = np.arange(n + 1)
            llr = (2 * k - n) * np.log((1 - eps) / eps)
            w = np.sqrt(binom.pmf(k, n, 1 - eps) * binom.pmf(k, n, eps))
            w /= w.sum()  # tilted law proportional to sqrt(P Q)
            var = float((w * llr ** 2).sum() - (w * llr).sum() ** 2)
            rows.append({"eps": eps, "n": n, "tilted_variance": var, "bound_n_log_ratio_sq": n * np.log((1 - eps) / eps) ** 2})
        for z in cfg.EXP3_FEE_RATIOS:
            rate = j / (z * C1 + C1 * n_grid)
            rate_increasing &= bool((np.diff(rate) > 0).all())
    table = pd.DataFrame(rows)
    var_ok = bool((table.tilted_variance <= table.bound_n_log_ratio_sq * (1 + 1e-9)).all())
    # k sources of depth n at eta = 0 give the count of k*n tests; cost k c0 + k n c1 is minimized at k = 1 for a fixed total
    one_source = all(c0 * 1 + c1 * m < c0 * k + c1 * m for c0 in cfg.EXP3_FEE_RATIOS for c1 in (C1,) for m in (6, 12, 60) for k in (2, 3) if m % k == 0)
    return table, [
        check_row("eta = 0: J_n = n I_eps to machine precision", err_j < 1e-9, f"max abs error {err_j:.2e}"),
        check_row("eta = 0: tilted variance of the log-likelihood ratio is at most n [log((1-eps)/eps)]^2 (equality is not claimed)", var_ok,
                  f"max ratio {(table.tilted_variance / table.bound_n_log_ratio_sq).max():.4f}"),
        check_row("eta = 0: rate n I_eps/(c0 + c1 n) is strictly increasing in depth, so deeper single sources dominate splitting", rate_increasing,
                  "the rate rises toward I_eps/c1 and has no finite maximizer"),
        check_row("eta = 0: k sources of total depth m give the information of one source of depth m at higher cost", one_source, ""),
    ]


def zero_error_funding() -> tuple[pd.DataFrame, list[dict]]:
    """eta = 0 embedded in the Bernoulli-economy funding problem: single-source depth over log(1/tau) -> 1/I_eps."""
    eps, p, setup = cfg.EXP3_ETA_ZERO_EPS, cfg.EXP3_FUNDING_P, cfg.EXP3_FUNDING_F
    i_eps = chernoff_information(eps)
    rows = []
    for tau in cfg.EXP3_FUNDING_TAU:
        n_max = int(np.ceil(1.5 * np.log(1 / tau) / i_eps)) + 10
        v = np.array([max(majority_saving(majority_error(n, eps), p, tau), 0.0) for n in range(1, n_max + 1)])
        n = np.arange(1, n_max + 1)
        obj = np.maximum(v - setup, 0.0) / (cfg.EXP3_FUNDING_C0 + C1 * n)
        i = int(obj.argmax())
        rows.append({"tau": tau, "depth_star": int(n[i]), "depth_over_log": n[i] / np.log(1 / tau), "one_over_I_eps": 1 / i_eps,
                     "saving_star": v[i], "sources": 1})
    table = pd.DataFrame(rows)
    final = table.iloc[-1]
    return table, [check_row("eta = 0 funding: depth/log(1/tau) of the maximizing single source approaches 1/I_eps",
                             abs(final.depth_over_log * i_eps - 1) < 0.03,
                             f"depth*I_eps/log(1/tau) = {final.depth_over_log * i_eps:.4f} at tau={final.tau:g}")]


def fixed_source_overlap() -> tuple[pd.DataFrame, list[dict]]:
    """K-source records are garblings of K observations of U: overlap >= O_K; Proposition 1 bound on savings."""
    rng = np.random.default_rng(cfg.SEED)
    economy = bernoulli_economy(cfg.EXP3_FUNDING_P)
    p = cfg.EXP3_FUNDING_P
    rows, bad_overlap, bad_bound = [], 0, 0
    for k_src in cfg.EXP3_K_SOURCES:
        for eta in (0.1, 0.3):
            ones = np.arange(k_src + 1)
            o_k = overlap(binom.pmf(ones, k_src, eta), binom.pmf(ones, k_src, 1 - eta))  # K observations of U
            for _ in range(cfg.EXP3_DEPTH_SAMPLES // 4):
                depths = rng.integers(1, cfg.EXP3_DEPTH_MAX + 1, size=k_src)
                eps = float(rng.choice(cfg.EXP3_EPS_GRID))
                laws = []
                for n in depths:
                    lp, lq = shared_error_log_laws(int(n), eta, eps)
                    laws.append((np.exp(lp), np.exp(lq)))
                o_d = product_overlap(laws)
                bad_overlap += int(o_d < o_k - 1e-12)
                p_joint, q_joint = np.ones(1), np.ones(1)
                for a, b in laws:
                    p_joint, q_joint = np.outer(p_joint, a).ravel(), np.outer(q_joint, b).ravel()
                for tau in (0.5 * p * o_k, 0.1 * p * o_k, 0.01 * p * o_k):
                    saving = max(ml_routed_saving(p_joint, q_joint, p, tau), 0.0)
                    bound = robust_charge(economy, tau)["charge"] - robust_charge(economy, min(tau / o_k, 1.0))["charge"]
                    bad_bound += int(saving > bound + 1e-9)
                    rows.append({"K": k_src, "eta": eta, "eps": eps, "tau": tau, "O_K": o_k, "O_d": o_d, "saving": saving, "bound": bound})
    table = pd.DataFrame(rows)
    return table, [
        check_row("every K-source record has overlap >= O_K of K observations of U", bad_overlap == 0, f"{len(table) // 3} random records"),
        check_row("savings of K-source records are at most R_tau^0 - R_{tau/O_K}^0 and vanish for tau <= p O_K", bad_bound == 0 and float(table.saving.max()) < 1e-9,
                  f"max saving {table.saving.max():.2e} over {len(table)} (record, tau) cases"),
    ]


def figure(table: pd.DataFrame) -> None:
    """J_n against depth for eta=.1 and several eps, with the limit I_eta."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for eps in (0.05, 0.2, 0.4):
        ax.plot(np.arange(1, cfg.EXP3_N_MAX + 1), info_curve(cfg.EXP3_N_MAX, 0.1, eps), label=f"eps={eps}")
    ax.axhline(i_eta(0.1), color="k", ls="--", lw=0.8, label="I_eta (eta=.1)")
    ax.set(xscale="log", xlabel="depth n", ylabel="J_n", title="Record information with a shared labeling error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_information_depth.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    """Run experiment 3 and save aggregate results."""
    mono, checks = monotone_and_limit()
    checks += likelihood_ratio_bounds()
    depth, c = depth_search()
    checks += c
    zero, c = zero_error_boundary()
    checks += c
    fund, c = zero_error_funding()
    checks += c
    ov, c = fixed_source_overlap()
    checks += c
    for name, tab in (("limit", mono), ("depth_search", depth), ("zero_error_variance", zero), ("zero_error_funding", fund), ("fixed_source_overlap", ov)):
        save_table(f"exp3_{name}", tab)
    save_table("exp3_checks", pd.DataFrame(checks))
    save_json("exp3_metrics", {"n_pairs": len(mono), "max_gap_at_limit_depth": float(mono.gap_at_limit_depth.max())})
    figure(mono)
    print(pd.DataFrame(checks).to_string(index=False))
    print(depth[(depth.eta == 0.1) & (depth.eps == 0.2)].to_string(index=False))
    print(fund.to_string(index=False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
