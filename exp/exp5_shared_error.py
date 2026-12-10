"""Experiment 5: shared interpretation error and the uniform loss of evidence value (Proposition 3, Section 4.1)."""

from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import bernoulli_economy
from src import config as cfg
from src.information import (
    binary_count_laws,
    contaminate,
    ml_routed_saving,
    overlap,
    product_overlap,
    shared_error_log_laws,
)
from src.reporting import RESULTS_DIR, check_row, save_json, save_table
from src.robust_es import limiting_gain_factor, robust_charge

P = cfg.EXP5_P
ECONOMY = bernoulli_economy(P)
EPS = cfg.EXP5_SOURCE_ERROR
TOL = 1e-8


@lru_cache(maxsize=None)
def static_charge(tau: float) -> float:
    """R_t^0 of the economy by the epigraph LP (equation (2)); t is capped at 1."""
    return robust_charge(ECONOMY, min(tau, 1.0))["charge"]


def bound(tau: float, gamma_bar: float) -> float:
    """R_tau^0 - R_{tau/(2 gamma_bar)}^0 (Proposition 3), per unit M*lambda."""
    return static_charge(tau) - static_charge(tau / (2.0 * gamma_bar))


def contaminated_family(p_law: np.ndarray, q_law: np.ndarray, gamma_bar: float) -> np.ndarray:
    """Record-law family over gamma in [0, gamma_bar]: shape (members, 2 states, records)."""
    gammas = np.linspace(0.0, gamma_bar, cfg.EXP5_GAMMA_GRID_POINTS)
    return np.array([np.vstack(contaminate(p_law, q_law, g)) for g in gammas])


def overlap_identity() -> tuple[list[dict], pd.DataFrame]:
    """O(P^gamma, Q^gamma) = 2 gamma + (1-2 gamma) O(P, Q) for random asymmetric record laws and product designs."""
    rng = np.random.default_rng(cfg.SEED)
    worst, rows = 0.0, []
    for i in range(cfg.EXP5_N_RANDOM_RECORDS):
        n = int(rng.integers(2, 40))
        p_law, q_law = rng.dirichlet(np.ones(n) * rng.uniform(0.2, 2)), rng.dirichlet(np.ones(n) * rng.uniform(0.2, 2))
        gamma = float(rng.uniform(0, 0.499))
        o = overlap(p_law, q_law)
        o_gamma = overlap(*contaminate(p_law, q_law, gamma))
        worst = max(worst, abs(o_gamma - (2 * gamma + (1 - 2 * gamma) * o)))
        rows.append({"gamma": gamma, "O": o, "O_gamma": o_gamma, "identity_rhs": 2 * gamma + (1 - 2 * gamma) * o})
    for k in (1, 2, 3, 5, 10):
        laws = [binary_count_laws(k, EPS) for _ in range(2)]
        p_joint, q_joint = np.outer(laws[0][0], laws[1][0]).ravel(), np.outer(laws[0][1], laws[1][1]).ravel()
        for g in cfg.EXP5_GAMMA_BAR:
            o = product_overlap(laws)
            og = overlap(*contaminate(p_joint, q_joint, g))
            worst = max(worst, abs(og - (2 * g + (1 - 2 * g) * o)))
            assert og >= 2 * g - TOL
    table = pd.DataFrame(rows)
    return [check_row("overlap identity O(P^g, Q^g) = 2g + (1-2g) O(P, Q) for random asymmetric laws and product designs", worst < 1e-12,
                      f"max abs error {worst:.2e}")], table


def lp_robust_saving() -> tuple[pd.DataFrame, list[dict]]:
    """Robust saving of the LP-optimized contingent charge against the contaminated family, for small designs."""
    rows = []
    for gamma_bar in cfg.EXP5_GAMMA_BAR:
        for k in cfg.EXP5_K_LP:
            p_law, q_law = binary_count_laws(k, EPS)
            family = contaminated_family(p_law, q_law, gamma_bar)
            for tau in [t for t in cfg.EXP5_TAU_GRID if t >= 1e-3]:
                r0 = static_charge(tau)
                r_rob = robust_charge(ECONOMY, tau, family)["charge"]
                r_boundary = robust_charge(ECONOMY, tau, family[-1])["charge"]
                r_gammas = [robust_charge(ECONOMY, tau, member)["charge"] for member in family]
                rows.append({
                    "gamma_bar": gamma_bar, "k": k, "tau": tau, "saving_robust": r0 - r_rob, "saving_boundary": r0 - r_boundary,
                    "saving_gamma0": r0 - r_gammas[0], "bound": bound(tau, gamma_bar) if tau <= 2 * gamma_bar else np.nan,
                    "boundary_worst": bool(r_boundary >= max(r_gammas) - TOL), "max_charge_over_gamma": max(r_gammas), "r_robust": r_rob,
                    "overlap_boundary": 2 * gamma_bar + (1 - 2 * gamma_bar) * overlap(p_law, q_law),
                })
    table = pd.DataFrame(rows)
    within = table[table.bound.notna()]
    saving_monotone = all(
        (g.sort_values("gamma_bar").saving_boundary.diff().dropna() <= TOL).all() for _, g in table.groupby(["k", "tau"])
    )
    return table, [
        check_row("robust saving is between 0 and the saving of the boundary experiment gamma = gamma_bar",
                  bool(((table.saving_robust >= -TOL) & (table.saving_robust <= table.saving_boundary + TOL)).all()), f"{len(table)} cases"),
        check_row("robust saving <= M*lambda (R_tau^0 - R_{tau/(2 gamma_bar)}^0) whenever tau <= 2 gamma_bar",
                  bool((within.saving_robust <= within.bound + TOL).all()), f"{len(within)} cases; max excess {(within.saving_robust - within.bound).max():.2e}"),
        check_row("worst case over gamma in [0, gamma_bar] of the optimized charge is attained at gamma = gamma_bar",
                  bool(table.boundary_worst.all()), f"{len(table)} cases"),
        check_row("boundary-experiment saving does not increase with gamma_bar", saving_monotone, ""),
        check_row("the robust charge equals the optimized charge of the boundary experiment",
                  bool((np.abs(table.r_robust - (table.saving_robust * 0 + table.max_charge_over_gamma)) < 1e-7).all()),
                  f"max abs gap {(table.r_robust - table.max_charge_over_gamma).abs().max():.2e}"),
    ]


def uniform_bound() -> tuple[pd.DataFrame, list[dict]]:
    """Uniformity over source counts k and depths: ML-routed saving under the boundary experiment stays below the bound."""
    rows = []
    for gamma_bar in cfg.EXP5_GAMMA_BAR:
        for tau in cfg.EXP5_TAU_GRID:
            if tau > P:
                continue
            designs = [(f"k={k}", binary_count_laws(k, EPS)) for k in cfg.EXP5_K_GRID]
            for n in cfg.EXP5_DEPTHS:
                lp, lq = shared_error_log_laws(n, cfg.EXP5_DEPTH_ETA, EPS)
                designs.append((f"depth={n}", (np.exp(lp), np.exp(lq))))
            best = {"saving": -np.inf}
            for name, (p_law, q_law) in designs:
                pg, qg = contaminate(p_law, q_law, gamma_bar)
                saving = max(ml_routed_saving(pg, qg, P, tau), 0.0)  # the record can be ignored
                if saving > best["saving"]:
                    best = {"saving": saving, "design": name}
            b = bound(tau, gamma_bar) if tau <= 2 * gamma_bar else np.nan
            rows.append({"gamma_bar": gamma_bar, "tau": tau, "sup_saving_over_designs": best["saving"], "argmax_design": best["design"],
                         "bound": b, "within_bound": (best["saving"] <= b + TOL) if tau <= 2 * gamma_bar else True})
    table = pd.DataFrame(rows)
    tiny = table[table.tau <= 1e-3]
    f_cost = cfg.EXP5_SETUP_COST
    thresholds = {g: (float(table[(table.gamma_bar == g) & (table.sup_saving_over_designs < f_cost)].tau.max()) if (table.gamma_bar == g).any() else np.nan)
                  for g in cfg.EXP5_GAMMA_BAR}
    return table, [
        check_row("ML-routed saving of every design (counts k and depths) is at most the bound for tau <= 2 gamma_bar",
                  bool(table.within_bound.all()), f"{len(table)} (gamma_bar, tau) cells over {len(cfg.EXP5_K_GRID) + len(cfg.EXP5_DEPTHS)} designs"),
        check_row("the supremum of savings over designs vanishes (< 1e-9) at tau <= 1e-3 for every gamma_bar",
                  bool((tiny.sup_saving_over_designs.abs() < 1e-9).all()) if len(tiny) else False,
                  f"max {tiny.sup_saving_over_designs.max():.2e}"),
        check_row(f"saving falls below the positive setup cost F = {f_cost} for every gamma_bar at small enough tau (largest such tau: {thresholds})",
                  bool(all(np.isfinite(v) for v in thresholds.values())), ""),
    ]


def bound_vanishes() -> tuple[pd.DataFrame, list[dict]]:
    """R_tau^0 - R_{tau/(2 gamma_bar)}^0 is nonnegative, nondecreasing in tau and zero for tau <= 2 gamma_bar p."""
    rows = []
    ok_zero = ok_mono = True
    for g in cfg.EXP5_GAMMA_BAR:
        prev = -1.0
        for tau in sorted(t for t in cfg.EXP5_TAU_GRID if t <= 2 * g):
            b = bound(tau, g)
            rows.append({"gamma_bar": g, "tau": tau, "bound": b})
            ok_mono &= b >= -TOL and (tau > P or b >= prev - TOL)
            prev = b
            if tau <= 2 * g * P:
                ok_zero &= abs(b) < TOL
    return pd.DataFrame(rows), [
        check_row("bound is nonnegative, and nondecreasing in tau for tau <= p", ok_mono, ""),
        check_row("bound is zero for tau <= 2 gamma_bar p, so it tends to zero as tau -> 0", ok_zero, ""),
    ]


def full_support() -> list[dict]:
    """Any gamma > 0 makes every record compatible with every state, so the limiting gain of equation (6) is zero."""
    p_law, q_law = binary_count_laws(5, EPS)
    base = np.eye(2)  # perfect diagnostic with disjoint record supports
    base_gain = limiting_gain_factor(ECONOMY, base)["gain"]
    gains, full = [], True
    for g in cfg.EXP5_GAMMA_BAR:
        laws = np.vstack(contaminate(p_law, q_law, g))
        full &= bool((laws > 0).all())
        gains.append(limiting_gain_factor(ECONOMY, laws)["gain"])
    return [
        check_row("uncontaminated perfect diagnostic has a positive limiting gain (equation (6))", base_gain > 0, f"gain {base_gain:.4f}"),
        check_row("under any gamma_bar > 0, Theta_s = Theta for every record and the limiting gain is zero", full and max(abs(x) for x in gains) < TOL,
                  f"gains {np.round(gains, 10).tolist()}"),
    ]


def figure(uniform: pd.DataFrame) -> None:
    """Supremum saving over designs against tau with the Proposition 3 bound."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in cfg.EXP5_GAMMA_BAR:
        sub = uniform[uniform.gamma_bar == g]
        line, = ax.plot(sub.tau, sub.sup_saving_over_designs, marker="o", label=f"sup over designs, gamma_bar={g}")
        sb = sub[sub.bound.notna()]
        ax.plot(sb.tau, sb.bound, ls="--", color=line.get_color())
    ax.set(xscale="log", xlabel="tail mass tau", ylabel="saving per M*lambda", title="Shared error: saving vs Proposition 3 bound (dashed)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp5_shared_error.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    """Run experiment 5 and save aggregate results."""
    checks, ident = overlap_identity()
    lp_table, c = lp_robust_saving()
    checks += c
    uni, c = uniform_bound()
    checks += c
    bnd, c = bound_vanishes()
    checks += c
    checks += full_support()
    save_table("exp5_overlap_identity", ident)
    save_table("exp5_lp_robust_saving", lp_table)
    save_table("exp5_uniform_bound", uni)
    save_table("exp5_bound", bnd)
    save_table("exp5_checks", pd.DataFrame(checks))
    save_json("exp5_metrics", {"max_robust_saving_over_lp_cases": float(lp_table.saving_robust.max())})
    figure(uni)
    print(pd.DataFrame(checks).to_string(index=False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
