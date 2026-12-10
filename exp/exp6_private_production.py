"""Experiment 6: linear private-production funding bound and its sharpness (Proposition 5, Appendices D and G)."""

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import reversed_loadings_economy
from src import config as cfg
from src.es import es_discrete
from src.information import chernoff_information, majority_error, minimax_classification_error, overlap
from src.private_production import (
    best_panel_correctness,
    complete_liability_program,
    d3_construction,
    error_rate,
    exponential_family_laws,
    grid_h,
    max_record_ratio,
    one_test_price,
    panel_record_laws,
    producer_value,
)
from src.reporting import RESULTS_DIR, check_row, comparison_row, save_json, save_table
from src.robust_es import perfect_information_charge, robust_charge

P, ELL, H, M, LAM, F, KAPPA = cfg.EXP6_P, cfg.EXP6_ELL, cfg.EXP6_H, cfg.EXP6_M, cfg.EXP6_LAMBDA, cfg.EXP6_F, cfg.EXP6_KAPPA
ECONOMY = reversed_loadings_economy(P, ELL, H)
STEP = cfg.EXP6_EFFORT_GRID_STEP
H_G = grid_h(KAPPA, STEP)
TOL = 1e-8
_CHARGE_CACHE: dict[float, float] = {}


def static_charge(t: float) -> float:
    """R_t^0 of the reversed-loadings economy by the epigraph LP (equation (2)); R_t^0 = p for t >= 1."""
    t = min(t, 1.0)
    if t not in _CHARGE_CACHE:
        _CHARGE_CACHE[t] = robust_charge(ECONOMY, t)["charge"]
    return _CHARGE_CACHE[t]


def calibration() -> tuple[list[dict], dict]:
    """Appendix G calibration: R_tau^0, P_tau^0, Vbar, B_tau by LPs and by the closed forms."""
    tau = 0.05
    r0 = static_charge(tau)
    r_pi = perfect_information_charge(ECONOMY, tau)["charge"]
    price = M * (P + LAM * (r0 - P))
    vbar = M * LAM * (r0 - r_pi)
    b_tau = price - F - M * P
    metrics = {"R0_lp": r0, "R0_closed": P + (1 - P) * (ELL + H) / 2, "R_PI_lp": r_pi, "P0": price, "Vbar": vbar, "B_tau": b_tau,
               "Vbar_closed": LAM * M * (1 - P) * (H - ELL) / 2}
    rows = [
        comparison_row("R_tau^0 (tau <= p)", cfg.EXP6_STATIC_CHARGE, r0),
        comparison_row("P_tau^0", cfg.EXP6_STATIC_PRICE, price),
        comparison_row("Vbar = M*lambda*Delta", cfg.EXP6_VBAR, vbar),
        comparison_row("B_tau = P_tau^0 - F - M p", cfg.EXP6_B_TAU, b_tau),
    ]
    return rows, metrics


def cost_reduction_condition(rng: np.random.Generator) -> tuple[list[dict], dict]:
    """Condition (17) for exponential-accuracy binary panels (H = kappa) and the exponential-family example (H = 2 max|h|)."""
    worst_binary, worst_family = 0.0, 0.0
    for n in cfg.EXP6_PANEL_SIZES:
        for _ in range(cfg.EXP6_EFFORT_SAMPLES):
            e = rng.uniform(0.05, 6.0, n)
            i = int(rng.integers(n))
            d = float(rng.uniform(1e-3, min(e[i], 1.0)))
            e_new = e.copy()
            e_new[i] -= d
            ratio = max_record_ratio(*panel_record_laws(e_new, KAPPA), *panel_record_laws(e, KAPPA))
            worst_binary = max(worst_binary, math.log(ratio) / d / KAPPA)
    for _ in range(cfg.EXP6_EFFORT_SAMPLES):
        n_rec = int(rng.integers(*cfg.EXP6_AUDIT_RECORD_RANGE))
        r, h = rng.uniform(0.2, 2.0, n_rec), rng.normal(0, 1, n_rec)
        e = float(rng.uniform(*cfg.EXP6_AUDIT_EFFORT_RANGE))
        d = float(rng.uniform(1e-3, e))
        ratio = max_record_ratio(*exponential_family_laws(r, h, e - d), *exponential_family_laws(r, h, e))
        worst_family = max(worst_family, math.log(ratio) / d / (2 * np.abs(h).max()))
    return [
        check_row("condition (17) with H = kappa for binary exponential-accuracy panels (max log-multiplier / (H d) <= 1)",
                  worst_binary <= 1 + 1e-12, f"max {worst_binary:.4f} over {len(cfg.EXP6_PANEL_SIZES) * cfg.EXP6_EFFORT_SAMPLES} draws"),
        check_row("condition (17) with H = 2 max|h_s| for exponential-family records", worst_family <= 1 + 1e-12, f"max {worst_family:.4f}"),
    ], {"max_multiplier_ratio_binary": worst_binary, "max_multiplier_ratio_family": worst_family}


def overlap_and_alpha() -> tuple[list[dict], pd.DataFrame]:
    """O and alpha_E for test panels: alpha_E <= min{O, 1/2}, and alpha_E = O/2 under reflection."""
    rows = []
    rng = np.random.default_rng(cfg.SEED)
    for n in cfg.EXP6_PANEL_SIZES[:4]:
        for _ in range(5):
            e = rng.uniform(0.3, 4.0, n)
            p_law, q_law = panel_record_laws(e, KAPPA)
            o = overlap(p_law, q_law)
            alpha = minimax_classification_error(p_law, q_law)
            rows.append({"tests": n, "O": o, "alpha_E": alpha, "O_over_2": o / 2, "correctness": best_panel_correctness(e, KAPPA)})
    table = pd.DataFrame(rows)
    return table, [
        check_row("alpha_E <= min{O, 1/2}", bool((table.alpha_E <= np.minimum(table.O, 0.5) + TOL).all()), f"{len(table)} panels"),
        check_row("alpha_E = O/2 under reflection", bool(np.allclose(table.alpha_E, table.O_over_2, atol=1e-7)),
                  f"max gap {(table.alpha_E - table.O_over_2).abs().max():.2e}"),
    ]


def audit_menus(rng: np.random.Generator) -> tuple[list[dict], dict]:
    """Random nonnegative payment menus and local deteriorations of exponential-family records against bound (32)/(19)."""
    price = M * (P + LAM * (static_charge(0.05) - P))
    b_tau = price - F - M * P
    worst, n_checked = 0.0, 0
    for _ in range(cfg.EXP6_AUDIT_MENUS):
        n_rec = int(rng.integers(*cfg.EXP6_AUDIT_RECORD_RANGE))
        r, h = rng.uniform(0.2, 2.0, n_rec), rng.normal(0, 1, n_rec)
        e = float(rng.uniform(*cfg.EXP6_AUDIT_EFFORT_RANGE))
        pi0 = float(rng.uniform(0.1, 0.9))
        w0, w1 = rng.exponential(1.0, cfg.EXP6_AUDIT_MESSAGES), rng.exponential(1.0, cfg.EXP6_AUDIT_MESSAGES)
        p_law, q_law = exponential_family_laws(r, h, e)
        base = producer_value(p_law, q_law, w0, w1, pi0)
        scale = b_tau / base  # largest payment scale compatible with funding (W(P,Q) <= B_tau)
        alpha = minimax_classification_error(p_law, q_law)
        h_const = 2 * np.abs(h).max()
        for _ in range(cfg.EXP6_AUDIT_DETERIORATIONS // cfg.EXP6_AUDIT_MENUS):
            d = float(rng.uniform(1e-3, e))
            dev = producer_value(*exponential_family_laws(r, h, e - d), w0, w1, pi0)
            omega_max = scale * (base - dev) / d  # incentive-compatible cost coefficient against this deterioration
            bound = (np.expm1(h_const * d) / d) * alpha / (1 - alpha) * b_tau  # bound (19) with the finite-d multiplier
            worst = max(worst, omega_max / bound)
            n_checked += 1
    return [check_row("random nonnegative menus: incentive-compatible omega <= bound (19) (finite-deviation form)", worst <= 1 + 1e-9,
                      f"{cfg.EXP6_AUDIT_MENUS} menus, {n_checked} deteriorations; max ratio {worst:.4f}")], {"audit_max_ratio": worst}


def liability_programs(rng: np.random.Generator) -> tuple[pd.DataFrame, list[dict]]:
    """Complete-liability LPs: maximal funded omega for random test panels against bounds (18), (19), (20)."""
    rows = []
    price = M * (P + LAM * (static_charge(0.05) - P))
    for k in range(cfg.EXP6_AUDIT_LPS):
        n = cfg.EXP6_LP_PANEL_SIZES[k % len(cfg.EXP6_LP_PANEL_SIZES)]
        tau = cfg.EXP6_AUDIT_TAU[(k // len(cfg.EXP6_LP_PANEL_SIZES)) % len(cfg.EXP6_AUDIT_TAU)]
        e = rng.uniform(*cfg.EXP6_LP_EFFORT_RANGE, n)
        out = complete_liability_program(e, tau, KAPPA, P, ELL, H, M, LAM, F, price, STEP, cfg.EXP6_PRODUCER_PRIOR)
        p_law, q_law = panel_record_laws(e, KAPPA)
        o = overlap(p_law, q_law)
        alpha = minimax_classification_error(p_law, q_law)
        b_tau = price - F - M * P
        bound19 = H_G * alpha / (1 - alpha) * b_tau
        setup_gap = M * LAM * (static_charge(tau) - static_charge(min(tau / o, 1.0)))
        funded_by_18 = F <= setup_gap + TOL
        ceiling20 = H_G * b_tau * tau / (2 * P - tau)
        rows.append({"tests": n, "tau": tau, "O": o, "alpha_E": alpha, "omega_max": out["omega"], "bound_19": bound19,
                     "setup_gap_18": setup_gap, "funded_requires_18": funded_by_18, "reflected_ceiling_20": ceiling20,
                     "total_payment": out["total_payment"], "funded": out["funded"]})
    table = pd.DataFrame(rows)
    positive = table[table.omega_max > 1e-9]
    n_unfunded = int((~table.funded).sum())
    return table, [
        check_row("complete-liability programs: optimal omega <= bound (19)", bool((table.omega_max <= table.bound_19 + 1e-7).all()),
                  f"{len(table)} programs; max ratio {(table.omega_max / table.bound_19).max():.4f}"),
        check_row("every program with positive omega satisfies the setup bound (18)", bool(positive.funded_requires_18.all()),
                  f"{len(positive)} programs with positive omega, {n_unfunded} infeasible (unfunded)"),
        check_row("optimal omega <= reflected ceiling H_g B_tau tau/(2p - tau) (tau < p)", bool((table.omega_max <= table.reflected_ceiling_20 + 1e-7).all()),
                  f"max ratio {(table.omega_max / table.reflected_ceiling_20).max():.4f}"),
    ]


def d3_table() -> tuple[pd.DataFrame, list[dict]]:
    """Appendix D.3 construction on a tail-mass grid."""
    rows = []
    for tau in cfg.EXP6_D3_A_GRID:
        r0 = static_charge(tau)
        rows.append({"tau": tau, **d3_construction(tau, KAPPA, P, ELL, H, M, LAM, F, r0)})
    t = pd.DataFrame(rows)
    omega_const = KAPPA * t.A.iloc[0] ** 2 / (16 * P * t.v_star.iloc[0] * (1 - LAM))
    checks = [
        check_row("omega/tau equals kappa A^2/(16 p V_* (1-lambda)) at every tau", bool(np.allclose(t.omega_over_tau, omega_const)),
                  f"constant {omega_const:.4f}"),
        check_row("optimal-response condition omega = kappa eps (1-p) b", bool(np.allclose(t.omega, t.omega_foc)), ""),
        check_row("effort e = -log(2 a tau)/kappa is the unique maximizer of producer utility (grid argmax)",
                  bool((t.utility_argmax_gap < 2e-3).all()), f"max gap {t.utility_argmax_gap.max():.1e}"),
        check_row("truthful reporting strictly beats constant and inverted reporting", bool(((t.utility > t.utility_constant) & (t.utility > t.utility_inverted)).all()), ""),
        check_row("participation: utility exceeds the zero-effort payment (1-p) b/2", bool((t.utility > t.utility_zero_effort).all()), ""),
        check_row("bonus b <= M*ell (below the gap between claims)", bool((t.bonus_gap >= -TOL).all()), f"b = {t.b.iloc[0]:.4f}"),
        check_row("gross saving V_*[1 - 2 p eps/tau] = V_* - A/2", bool(np.allclose(t.gross_saving, t.gross_saving_closed)),
                  f"max gap {(t.gross_saving - t.gross_saving_closed).abs().max():.1e}"),
        check_row("premium increase (1-lambda)(1-p) b (1-eps) < A/4", bool(np.allclose(t.premium_increase, t.premium_increase_closed) and (t.premium_increase < t.A / 4).all()), ""),
        check_row("funding slack positive at every tau < p", bool((t.slack > 0).all()), f"min slack {t.slack.min():.4f}"),
    ]
    rng = np.random.default_rng(cfg.SEED)
    gap = []
    for tau in cfg.EXP6_D3_A_GRID:
        eff = -np.log(2 * t.a.iloc[0] * tau) / KAPPA
        best_single = 1 - error_rate(eff, KAPPA)
        for _ in range(20):
            n = int(rng.integers(2, 5))
            split = rng.dirichlet(np.ones(n)) * eff
            gap.append(best_single - best_panel_correctness(split, KAPPA))
    checks.append(check_row("no finite panel at the same total effort beats the single test's correctness", min(gap) >= -1e-12, f"min margin {min(gap):.2e}"))
    return t, checks


def finite_comparison() -> tuple[pd.DataFrame, list[dict]]:
    """Appendix G.2 table: one-test enforceable price, hidden upper bound, and the envelope version."""
    v_star = LAM * M * (1 - P) * (H - ELL) / 2
    price0 = M * (P + LAM * (static_charge(0.05) - P))
    b_tau = price0 - F - M * P
    grid = np.arange(1, 4001) * STEP
    paper = {0.05: (1.78, 5.470, 8.710), 0.025: (2.78, 4.022, 3.733), 0.01: (3.97, 3.059, 1.375), 0.005: (4.82, 2.611, 0.670), 0.001: (6.71, 1.971, 0.131)}
    rows, comps = [], []
    w = cfg.EXP6_ENVELOPE_CHARGE_WIDTH
    f_lo, f_hi = cfg.EXP6_ENVELOPE_F_RANGE
    h_plus = cfg.EXP6_ENVELOPE_H_FACTOR * H_G
    for tau in cfg.EXP6_G2_TAU:
        e, price = one_test_price(tau, grid, P, v_star, F)
        hidden = b_tau * H_G * tau / (2 * P - tau)
        # exact check of the closed-form gross saving at the chosen effort by direct ES
        eps = float(error_rate(e, KAPPA))
        vals = np.array([P + H * (1 - P), P + ELL * (1 - P), P - H * P, P - ELL * P])
        probs = np.array([eps * P, (1 - eps) * P, eps * (1 - P), (1 - eps) * (1 - P)])
        gross_exact = M * LAM * (static_charge(tau) - es_discrete(vals, probs, tau))
        # envelope: best robust plan on the grid and the upper hidden ceiling
        eps_g = error_rate(grid, KAPPA)
        valid = P * eps_g < tau
        gross = v_star * (1 - 2 * P * eps_g / tau)
        numer = (gross - 2 * M * LAM * w - f_hi - (f_hi - F) * 0 - 0.0)  # P_-^0 - P_+^E - F_+ with +-M*lambda*w bounds
        l_obs = np.where(valid, np.maximum(numer - (F - F), 0.0) / (cfg.EXP6_ENVELOPE_C_FACTOR * grid), 0.0).max()
        b_plus = M * LAM * (static_charge(tau) + w - P) - f_lo
        u_hid = h_plus * max(b_plus, 0.0) * tau / (2 * P - tau)
        row = {"tau": tau, "test_effort": e, "feasible_price": price, "hidden_upper_bound": hidden, "separation": price > hidden,
               "gross_saving_exact": gross_exact, "gross_saving_closed": v_star * (1 - 2 * P * eps / tau),
               "continuous_ceiling_tau_over_t_minus_tau": b_tau * tau / (P - tau) if tau < P else np.nan,
               "envelope_L_obs": l_obs, "envelope_U_hid": u_hid}
        rows.append(row)
        if tau in paper:
            pe, pp, ph = paper[tau]
            comps += [comparison_row(f"tau={tau}: test effort", pe, e, 0.005), comparison_row(f"tau={tau}: feasible procurement", pp, price, 0.0005),
                      comparison_row(f"tau={tau}: hidden upper bound", ph, hidden, 0.0005)]
    t = pd.DataFrame(rows)
    env = t.set_index("tau")
    comps += [comparison_row("envelope L_obs at tau=.01", 2.915, env.loc[0.01, "envelope_L_obs"], 0.0005),
              comparison_row("envelope U_hid at tau=.01", 1.456, env.loc[0.01, "envelope_U_hid"], 0.0005),
              comparison_row("envelope U_hid at tau=.025", 3.953, env.loc[0.025, "envelope_U_hid"], 0.0005),
              comparison_row("envelope L_obs at tau=.025", 3.823, env.loc[0.025, "envelope_L_obs"], 0.0005)]
    return t, comps


def enforceable_repetition() -> tuple[pd.DataFrame, list[dict]]:
    """Repeated symmetric source with ML routing: Omega^obs log(1/tau) against (J/c)(Vbar - F), and the ratio test."""
    eps, cost = cfg.EXP6_ENFORCEABLE_ERROR, cfg.EXP6_ENFORCEABLE_COST
    j = chernoff_information(eps)
    vbar = LAM * M * (1 - P) * (H - ELL) / 2
    r0 = static_charge(0.05)
    k_max = int(math.ceil(1.6 * math.log(1 / min(cfg.EXP6_ENFORCEABLE_TAU)) / j))
    alphas = np.array([majority_error(k, eps) for k in range(1, k_max + 1)])
    rows = []
    for tau in cfg.EXP6_ENFORCEABLE_TAU:
        log_inv = math.log(1 / tau)
        best_price, best_k = 0.0, 0
        for k, a in enumerate(alphas, start=1):
            vals = np.array([P + H * (1 - P), P + ELL * (1 - P), P - H * P, P - ELL * P])
            probs = np.array([a * P, (1 - a) * P, a * (1 - P), (1 - a) * (1 - P)])
            saving = M * LAM * (r0 - es_discrete(vals, probs, tau))
            price = max(saving - F, 0.0) / (k * cost)
            if price > best_price:
                best_price, best_k = price, k
        row = {"tau": tau, "best_k": best_k, "omega_obs_best": best_price, "scaled_best": best_price * log_inv, "target_J_vbar_minus_F": j / cost * (vbar - F)}
        for eta in cfg.EXP6_ENFORCEABLE_ETA:
            k = int(math.ceil((1 + eta) * log_inv / j))
            a = alphas[k - 1]
            probs = np.array([a * P, (1 - a) * P, a * (1 - P), (1 - a) * (1 - P)])
            vals = np.array([P + H * (1 - P), P + ELL * (1 - P), P - H * P, P - ELL * P])
            saving = M * LAM * (r0 - es_discrete(vals, probs, tau))
            om = max(saving - F, 0.0) / (k * cost)
            row[f"scaled_eta{eta}"] = om * log_inv
            row[f"bound_eta{eta}"] = j / cost * (vbar - F) / (1 + eta)
        hidden = H_G * (M * (P + LAM * (r0 - P)) - F - M * P) * tau / (2 * P - tau) if tau < P else np.nan
        row["hidden_upper_bound"] = hidden
        row["ratio_hid_over_obs"] = hidden / best_price if best_price > 0 else np.nan
        row["ratio_over_tau_log"] = row["ratio_hid_over_obs"] / (tau * log_inv)
        rows.append(row)
    t = pd.DataFrame(rows)
    last = t.iloc[-1]
    b_tau = M * (P + LAM * (r0 - P)) - F - M * P
    limit = H_G * b_tau / (2 * P) / (j / cost * (vbar - F))
    checks = []
    for eta in cfg.EXP6_ENFORCEABLE_ETA:
        checks.append(check_row(f"scaled price with k = ceil((1+{eta}) log(1/tau)/J) approaches (J/c)(Vbar-F)/(1+{eta}) from below at the smallest tau",
                                last[f"scaled_eta{eta}"] <= last[f"bound_eta{eta}"] * (1 + 1e-9) and last[f"scaled_eta{eta}"] >= 0.9 * last[f"bound_eta{eta}"],
                                f"{last[f'scaled_eta{eta}']:.4f} vs {last[f'bound_eta{eta}']:.4f}"))
    checks += [
        check_row("optimized Omega^obs log(1/tau) is within 10% of (J/c)(Vbar - F) at the smallest tau", last.scaled_best >= 0.9 * last.target_J_vbar_minus_F,
                  f"{last.scaled_best:.4f} vs {last.target_J_vbar_minus_F:.4f}"),
        check_row("Omega^hid/Omega^obs falls with tau and ratio/(tau log(1/tau)) tends to H_g B_tau/(2p) / ((J/c)(Vbar - F)) within 5%",
                  bool(t.ratio_hid_over_obs.is_monotonic_decreasing and abs(last.ratio_over_tau_log / limit - 1) < 0.05),
                  f"ratio at smallest tau {last.ratio_hid_over_obs:.2e}; ratio/(tau log) {last.ratio_over_tau_log:.3f} vs limit {limit:.3f}"),
    ]
    return t, checks


def figure(g2: pd.DataFrame, enf: pd.DataFrame) -> None:
    """Hidden ceiling against feasible procurement, and the scaled enforceable ceiling."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(g2.tau, g2.feasible_price, "o-", label="enforceable one-test price")
    axes[0].plot(g2.tau, g2.hidden_upper_bound, "s--", label="private-production ceiling")
    axes[0].set(xscale="log", yscale="log", xlabel="tail mass tau", ylabel="unit price per effort", title="Appendix G.2 comparison")
    axes[0].legend()
    axes[1].plot(enf.tau, enf.scaled_best, "o-", label="optimized k")
    axes[1].axhline(enf.target_J_vbar_minus_F.iloc[0], color="k", ls=":", label="(J/c)(Vbar - F)")
    axes[1].set(xscale="log", xlabel="tail mass tau", ylabel="Omega_obs * log(1/tau)", title="Enforceable ceiling")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp6_private_production.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    """Run experiment 6 and save aggregate results."""
    rng = np.random.default_rng(cfg.SEED)
    comps, metrics = calibration()
    checks, m = cost_reduction_condition(rng)
    metrics.update(m)
    table_oa, c = overlap_and_alpha()
    checks += c
    c, m = audit_menus(rng)
    checks += c
    metrics.update(m)
    lp_table, c = liability_programs(rng)
    checks += c
    d3, c = d3_table()
    checks += c
    g2, c = finite_comparison()
    comps += c
    enf, c = enforceable_repetition()
    checks += c
    checks.append(check_row("reflected finite ceiling (tau/(2p - tau)) is below the unreflected ceiling (tau/(p - tau)) at every tau < p",
                            bool((g2.hidden_upper_bound < g2.continuous_ceiling_tau_over_t_minus_tau).all()), ""))
    checks.append(check_row("funded D.3 contract omega stays below the reflected ceiling H_g B_tau tau/(2p - tau)",
                            bool((d3.omega <= H_G * metrics["B_tau"] * d3.tau / (2 * P - d3.tau) + TOL).all()), ""))
    save_table("exp6_overlap_alpha", table_oa)
    save_table("exp6_liability_programs", lp_table)
    save_table("exp6_d3_construction", d3)
    save_table("exp6_finite_comparison", g2)
    save_table("exp6_enforceable_repetition", enf)
    save_table("exp6_comparison", pd.DataFrame(comps))
    save_table("exp6_checks", pd.DataFrame(checks))
    save_json("exp6_metrics", metrics)
    figure(g2, enf)
    with pd.option_context("display.width", 250, "display.max_colwidth", 140):
        print(pd.DataFrame(comps).to_string(index=False))
        print(pd.DataFrame(checks).to_string(index=False))
    return {"checks": checks, "comparison": comps}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
