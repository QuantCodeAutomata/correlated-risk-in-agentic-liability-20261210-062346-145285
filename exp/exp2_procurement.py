"""Experiment 2: inverse-logarithmic procurement ceiling for enforceable evidence (Proposition 2)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import bernoulli_economy, binary_report_record_laws
from src import config as cfg
from src.information import (
    binary_count_laws, chernoff_information, heterogeneous_majority_error, majority_error, majority_saving,
    majority_saving_closed_form, ml_routed_saving, overlap, variance_constant,
)
from src.reporting import RESULTS_DIR, check_row, comparison_row, save_json, save_table
from src.robust_es import endpoint, perfect_information_charge, perfect_information_endpoint, robust_charge

P, ML, EPS, COST = cfg.EXP2_P, cfg.EXP2_M_LAMBDA, cfg.EXP2_SOURCE_ERROR, cfg.EXP2_SOURCE_COST
J = chernoff_information(EPS)
J_STAR = J / COST  # best Chernoff information per unit cost of the one-type library
TOL = 1e-9


def k_max(tau: float) -> int:
    """Largest repetition count of the design menu: max(K_FACTOR*log(1/tau)/J, K_MIN_POINTS) (Section 3.2)."""
    return int(max(np.ceil(cfg.EXP2_K_FACTOR * np.log(1.0 / tau) / J), cfg.EXP2_K_MIN_POINTS))


def savings_curve(tau: float, kmax: int) -> np.ndarray:
    """V_k(tau) for k = 1..kmax under symmetric majority routing with exact ES (Appendix A.5)."""
    return np.array([majority_saving(majority_error(k, EPS), P, tau, ML) for k in range(1, kmax + 1)])


def ceiling(tau: float, setup: float) -> dict:
    """Omega(tau; F) = max_k [V_k - F]_+ / (k c) over repetitions and the maximizing design."""
    v = savings_curve(tau, k_max(tau))
    ks = np.arange(1, len(v) + 1)
    ratio = np.maximum(v - setup, 0.0) / (ks * COST)
    i = int(ratio.argmax())
    return {"omega": float(ratio[i]), "k_star": int(ks[i]) if ratio[i] > 0 else 0, "v_star": float(v[i]), "v_all": v}


def endpoints_block(economy) -> tuple[dict, list[dict], list[dict]]:
    """Step 1: r_inf, r_inf^PI, Delta and Vbar analytically and by endpoint LPs."""
    r_inf = endpoint(economy)["charge"]
    r_pi = perfect_information_endpoint(economy)
    delta = r_inf - r_pi
    vbar = ML * delta
    rows = [comparison_row("r_inf({1,2}) = (1+p)/2", (1 + P) / 2, r_inf, 1e-9),
            comparison_row("r_inf^PI = p", P, r_pi, 1e-9),
            comparison_row("Delta = (1-p)/2", (1 - P) / 2, delta, 1e-9)]
    return {"r_inf": r_inf, "r_inf_pi": r_pi, "delta": delta, "vbar": vbar}, rows, []


def limit_table() -> tuple[pd.DataFrame, list[dict]]:
    """Steps 2-4: Omega*log(1/tau) against J_*(Vbar-F) and the design limits along the tau grid."""
    vbar = ML * (1 - P) / 2
    records = []
    for setup in cfg.EXP2_SETUP_COSTS:
        for tau in cfg.EXP2_TAU_GRID + cfg.EXP2_TAU_GRID_EXTENDED:
            c = ceiling(tau, setup)
            logt = np.log(1.0 / tau)
            k = c["k_star"]
            target = J_STAR * (vbar - setup)
            records.append({
                "F": setup, "tau": tau, "omega": c["omega"], "omega_log": c["omega"] * logt, "limit": target,
                "ratio_to_limit": c["omega"] * logt / target, "k_star": k, "cost_over_log": k * COST / logt,
                "inverse_J_star": 1.0 / J_STAR, "v_star": c["v_star"], "v_star_over_vbar": c["v_star"] / vbar,
                "info_per_cost": k * J / (k * COST),
            })
    table = pd.DataFrame(records)
    checks = []
    for setup in cfg.EXP2_SETUP_COSTS:
        sub = table[table.F == setup].sort_values("tau", ascending=False)
        grid = sub[sub.tau.isin(cfg.EXP2_TAU_GRID)]
        final = sub.iloc[-1]
        at6 = sub[sub.tau == 1e-6].iloc[0]
        tail = sub[sub.tau <= 1e-10].ratio_to_limit.to_numpy()
        checks += [
            check_row(f"Omega*log(1/tau) is within {cfg.EXP2_RELATIVE_TOLERANCE:.0%} of J_*(Vbar-F) at tau=1e-6 (F={setup})",
                      abs(at6.ratio_to_limit - 1) < cfg.EXP2_RELATIVE_TOLERANCE, f"ratio {at6.ratio_to_limit:.4f}"),
            check_row(f"Omega*log(1/tau) approaches J_*(Vbar-F) from below as tau -> 0 (F={setup})",
                      bool(final.ratio_to_limit > 0.99 and (tail < 1 + 1e-9).all() and tail[-1] > tail[0]),
                      f"ratio {sub[sub.tau == 1e-10].ratio_to_limit.iloc[0]:.4f} at tau=1e-10, {final.ratio_to_limit:.4f} at tau={final.tau:g}"),
            check_row(f"optimal k grows like log(1/tau)/J: cost/log(1/tau) -> 1/J_* (F={setup})",
                      abs(final.cost_over_log * J_STAR - 1) < 0.05, f"{final.cost_over_log * J_STAR:.4f} at tau={final.tau:g}"),
            check_row(f"V_d*(tau) -> Vbar (F={setup})", final.v_star_over_vbar > 0.99, f"{final.v_star_over_vbar:.6f}"),
            check_row(f"information per cost of the maximizing design -> J_* (F={setup})", abs(final.info_per_cost - J_STAR) < 1e-12,
                      "single-type library: information per cost equals J_* for every design"),
            check_row(f"k* nondecreasing as tau falls (F={setup})", bool(np.all(np.diff(grid.k_star.to_numpy()) >= 0)),
                      f"k* = {grid.k_star.tolist()}"),
        ]
    return table, checks


def closed_form_and_lp() -> list[dict]:
    """Closed form of V_d on the branch alpha_k p < tau; ML routing against the contingent LP optimum."""
    worst, branch_n = 0.0, 0
    for tau in cfg.EXP2_TAU_GRID:
        for k in range(1, k_max(tau) + 1):
            a = majority_error(k, EPS)
            if a * P < tau:
                branch_n += 1
                worst = max(worst, abs(max(majority_saving(a, P, tau, ML), 0.0) - majority_saving_closed_form(a, P, tau, ML)))
    economy = bernoulli_economy(P)
    gaps = []
    for tau in cfg.EXP2_LP_TAU:
        r0 = robust_charge(economy, tau)["charge"]
        for k in cfg.EXP2_LP_K:
            lp = ML * (r0 - robust_charge(economy, tau, binary_report_record_laws(k, EPS))["charge"])
            p_law, q_law = binary_count_laws(k, EPS)
            ml = ml_routed_saving(p_law, q_law, P, tau, ML)
            gaps.append((lp - ml, lp, ml))
    gap = np.array(gaps)
    return [
        check_row("closed form V_d = M*lambda*[(1-p)/2 - alpha p (1-p)/tau]_+ on the branch alpha_k p < tau", worst < TOL,
                  f"max abs error {worst:.2e} over {branch_n} designs"),
        check_row("LP-optimal contingent saving is at least the symmetric ML-routing saving", bool((gap[:, 0] >= -1e-7).all()),
                  f"min LP - ML = {gap[:, 0].min():.2e}, max = {gap[:, 0].max():.2e} over {len(gap)} designs"),
    ]


def overlap_bounds() -> tuple[pd.DataFrame, list[dict]]:
    """Step 5: e^{-A_d - sqrt(nu C_d)/2} <= O_d <= e^{-A_d} for repetition designs (bound (30))."""
    nu = variance_constant(EPS, COST)
    rows = []
    for k in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]:
        a_d, c_d = k * J, k * COST
        p_law, q_law = binary_count_laws(k, EPS)
        o_d = overlap(p_law, q_law)
        rows.append({"k": k, "A_d": a_d, "O_d": o_d, "upper": np.exp(-a_d), "lower": np.exp(-a_d - np.sqrt(nu * c_d) / 2),
                     "holds": bool(np.exp(-a_d - np.sqrt(nu * c_d) / 2) <= o_d * (1 + 1e-9) and o_d <= np.exp(-a_d) * (1 + 1e-9))})
    table = pd.DataFrame(rows)
    return table, [check_row("overlap bound (30) holds for every evaluated design", bool(table.holds.all()), f"{len(table)} designs")]


def perfect_information_bound() -> tuple[pd.DataFrame, list[dict]]:
    """Step 6: H_tau = M*lambda*(R_tau^0 - R_tau^PI) bounds every V_d and tends to Vbar."""
    economy = bernoulli_economy(P)
    vbar = ML * (1 - P) / 2
    rows = []
    for tau in [0.5, 0.3, 0.2] + cfg.EXP2_TAU_GRID:
        h = ML * (robust_charge(economy, tau)["charge"] - perfect_information_charge(economy, tau)["charge"])
        if tau <= P:
            v = savings_curve(tau, k_max(tau)).max()
        else:  # closed-form routing saving needs tau <= p; use the contingent LP optimum
            r0 = robust_charge(economy, tau)["charge"]
            v = max(ML * (r0 - robust_charge(economy, tau, binary_report_record_laws(k, EPS))["charge"]) for k in cfg.EXP2_LP_K)
        rows.append({"tau": tau, "H_tau": h, "max_V_d": v, "bound_holds": bool(v <= h + 1e-7)})
    table = pd.DataFrame(rows)
    small = table[table.tau <= P]
    return table, [
        check_row("H_tau bounds every design saving", bool(table.bound_holds.all()), f"{len(table)} tail masses"),
        check_row("H_tau equals Vbar for tau <= p", bool(np.allclose(small.H_tau, vbar, atol=1e-7)), f"H = {small.H_tau.iloc[-1]:.6f}"),
    ]


def exclusion_checks() -> tuple[pd.DataFrame, list[dict]]:
    """Uniform exclusion: designs costing below (1-d) log(1/tau)/J_* have vanishing saving and cannot cover F > 0."""
    rows = []
    for share in (0.9, 0.75, 0.5):
        for tau in cfg.EXP2_TAU_GRID + cfg.EXP2_TAU_GRID_EXTENDED:
            kk = int(np.floor(share * np.log(1.0 / tau) / J_STAR / COST))
            v = max(savings_curve(tau, kk).max(), 0.0) if kk >= 1 else 0.0
            rows.append({"cost_share": share, "tau": tau, "k_max_below": kk, "max_saving_below": v})
    table = pd.DataFrame(rows)
    checks = []
    for share in (0.9, 0.75, 0.5):
        sub = table[table.cost_share == share].sort_values("tau", ascending=False)
        checks.append(check_row(f"designs below {share} log(1/tau)/J_* have vanishing saving",
                                sub.max_saving_below.iloc[-1] < 1e-6,
                                f"max saving {sub.max_saving_below.iloc[-1]:.2e} at tau={sub.tau.iloc[-1]:g}"))
    return table, checks


def zero_delta_economy() -> list[dict]:
    """Delta = 0 economy (identical endpoint problems in both states): no design is funded for F > 0."""
    same = bernoulli_economy(P)
    economy = [same[0], same[0]]
    delta = endpoint(economy)["charge"] - perfect_information_endpoint(economy)
    worst = 0.0
    for tau in (0.1, 0.05, 0.02):
        r0 = robust_charge(economy, tau)["charge"]
        for k in (1, 3, 6):
            worst = max(worst, ML * (r0 - robust_charge(economy, tau, binary_report_record_laws(k, EPS))["charge"]))
    return [check_row("Delta = 0 economy: endpoint gap is zero", abs(delta) < TOL, f"Delta = {delta:.2e}"),
            check_row("Delta = 0 economy: every design saving is zero so no design covers F > 0",
                      worst < min(cfg.EXP2_SETUP_COSTS), f"largest saving {worst:.2e}")]


def heterogeneous_menu() -> tuple[pd.DataFrame, list[dict]]:
    """Library of (error, cost) types: search designs (k_1, k_2, k_3) at tau = HETERO_TAU; information per cost -> J_*."""
    types = cfg.EXP2_HETEROGENEOUS_TYPES
    tau, setup = cfg.EXP2_HETERO_TAU, cfg.EXP2_SETUP_COSTS[1]
    js = [chernoff_information(e) / c for e, c in types]
    j_star, best_type = max(js), int(np.argmax(js))
    kmax = [int(np.ceil(cfg.EXP2_K_FACTOR * np.log(1 / tau) / (j * c))) for (e, c), j in zip(types, js)]
    best = {"omega": 0.0}
    for k1 in range(0, kmax[0] + 1):
        for k2 in range(0, 7):
            for k3 in range(0, 7):
                counts = [k1, k2, k3]
                cost = sum(k * c for k, (_, c) in zip(counts, types))
                if cost == 0:
                    continue
                a = heterogeneous_majority_error(counts, [e for e, _ in types])
                v = majority_saving(a, P, tau, ML)
                omega = max(v - setup, 0.0) / cost
                if omega > best["omega"]:
                    info = sum(k * chernoff_information(e) for k, (e, _) in zip(counts, types))
                    best = {"omega": omega, "counts": counts, "cost": cost, "saving": v, "info_per_cost": info / cost}
    table = pd.DataFrame([{"tau": tau, "F": setup, "J_star": j_star, **{f"k{i + 1}": k for i, k in enumerate(best["counts"])},
                           "cost": best["cost"], "saving": best["saving"], "omega": best["omega"],
                           "info_per_cost": best["info_per_cost"], "cost_share_best_type": best["counts"][best_type] * types[best_type][1] / best["cost"]}])
    ok = best["info_per_cost"] <= j_star + 1e-12 and best["info_per_cost"] > 0.9 * j_star
    return table, [check_row("heterogeneous menu: information per cost of the best design is close to but below J_*", ok,
                             f"{best['info_per_cost']:.4f} vs J_* = {j_star:.4f}; counts {best['counts']}")]


def figure(table: pd.DataFrame) -> None:
    """Static plot of Omega*log(1/tau) against the limit J_*(Vbar-F)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for setup in cfg.EXP2_SETUP_COSTS:
        sub = table[table.F == setup].sort_values("tau", ascending=False)
        line, = ax.plot(np.log10(sub.tau), sub.omega_log, "o-", label=f"F={setup}")
        ax.axhline(sub.limit.iloc[0], color=line.get_color(), ls="--", lw=0.8)
    ax.set(xlabel="log10(tau)", ylabel="Omega(tau;F) * log(1/tau)", title="Proposition 2: ceiling times log(1/tau) (dashed: J_*(Vbar-F))")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_ceiling.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    """Run experiment 2 and save aggregate results."""
    economy = bernoulli_economy(P)
    ends, rows, checks = endpoints_block(economy)
    table, c = limit_table()
    checks += c + closed_form_and_lp()
    ov, c = overlap_bounds()
    checks += c
    h, c = perfect_information_bound()
    checks += c
    ex, c = exclusion_checks()
    checks += c + zero_delta_economy()
    het, c = heterogeneous_menu()
    checks += c
    vbar = ends["vbar"]
    for setup in cfg.EXP2_SETUP_COSTS:
        at6 = table[(table.F == setup) & (table.tau == 1e-6)].iloc[0]
        rows.append(comparison_row(f"Omega*log(1/tau) at tau=1e-6 vs J_*(Vbar-F), F={setup}", J_STAR * (vbar - setup), at6.omega_log,
                                   cfg.EXP2_RELATIVE_TOLERANCE * J_STAR * (vbar - setup)))
    comparison = pd.DataFrame(rows)
    save_table("exp2_comparison", comparison)
    save_table("exp2_limit", table)
    save_table("exp2_overlap_bounds", ov)
    save_table("exp2_perfect_information_bound", h)
    save_table("exp2_exclusion", ex)
    save_table("exp2_heterogeneous", het)
    save_table("exp2_checks", pd.DataFrame(checks))
    save_json("exp2_metrics", {**ends, "J": J, "J_star": J_STAR})
    figure(table)
    print(comparison.to_string(index=False))
    print(table[table.F == 0.1][["tau", "omega_log", "limit", "ratio_to_limit", "k_star", "cost_over_log", "v_star_over_vbar"]].to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    return {"comparison": comparison, "checks": checks}


if __name__ == "__main__":
    run()
