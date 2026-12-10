"""Experiment 4: common-failure contamination and the funding threshold.

Reproduces Figure 1 (Panels A and B), the Appendix C endpoints and Proposition 4's identities
(equations (13), (14), (31)) in the three-architecture economy.
"""

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import appendix_c_economy, binary_report_record_laws
from src import config as cfg
from src.es import es_discrete
from src.reporting import RESULTS_DIR, check_row, comparison_row, save_json, save_table
from src.robust_es import endpoint, perfect_information_charge, robust_charge, routed_charge

P, ML, F = cfg.EXP4_P, cfg.EXP4_M_LAMBDA, cfg.EXP4_SETUP_COST
TOL = cfg.EXP4_IDENTITY_TOLERANCE


def delta_bar(chi: float, tau: float) -> float:
    """Contamination cap delta_bar = chi*tau/p, so that chi_tau = p*delta_bar/tau = chi (Section 4.2)."""
    return chi * tau / P


def tau_hat(tau: float, delta: float) -> float:
    """tau_hat = (tau - p*delta)/(1 - delta) (Proposition 4)."""
    return (tau - P * delta) / (1.0 - delta)


def economy_checks(economy) -> list[dict]:
    """Appendix C construction: coordinates in [0,1], mean p for every architecture, probabilities >= .1."""
    coords_ok = all(np.all((v >= -1e-12) & (v <= 1 + 1e-12)) for laws in economy for _, v in laws)
    means = np.array([w @ v for laws in economy for w, v in laws])
    probs_ok = all(np.min(w) >= 0.1 - 1e-12 for laws in economy for w, _ in laws)
    n_laws = [len(laws) for laws in economy]
    return [
        check_row("all support-vector coordinates lie in [0,1]", coords_ok, ""),
        check_row("mean payout equals p for every architecture and law", np.abs(means - P).max() < 1e-12,
                  f"max deviation {np.abs(means - P).max():.2e}"),
        check_row("every support probability is at least .1; two states with two laws each", probs_ok and n_laws == [2, 2], ""),
    ]


def endpoints(economy) -> tuple[dict, list[dict], list[dict]]:
    """Static endpoint, lower-bound certificate, state-known endpoints and Delta (Appendix C)."""
    static = endpoint(economy)
    known = [endpoint(economy, [t])["charge"] for t in range(2)]
    delta = static["charge"] - max(known)
    first = [economy[0][0][1][0], economy[1][0][1][0], economy[0][1][1][0]]
    cert = np.array(cfg.EXP4_LOWER_BOUND_WEIGHTS) @ np.array(first)
    grid = np.arange(0, 1 + 1e-9, cfg.EXP4_BRUTE_FORCE_STEP)
    best = min(
        routed_charge(economy, np.array([[a, b, 1 - a - b]]), np.ones((2, 1)), 0.05)
        for a, b in itertools.product(grid, grid) if a + b <= 1 + 1e-9
    )
    rows = [
        comparison_row("static endpoint", cfg.EXP4_STATIC_ENDPOINT, static["charge"], 5e-4),
        comparison_row("state-known endpoint (state 1)", cfg.EXP4_STATE_KNOWN_ENDPOINT, known[0], 5e-4),
        comparison_row("state-known endpoint (state 2)", cfg.EXP4_STATE_KNOWN_ENDPOINT, known[1], 5e-4),
        comparison_row("Delta", cfg.EXP4_DELTA_PAPER, delta, 5e-4),
    ]
    for i, w in enumerate(cfg.EXP4_STATIC_PORTFOLIO):
        rows.append(comparison_row(f"static portfolio weight {i + 1}", w, static["allocation"][i], 5e-3))
    checks = [
        check_row("convex combination of first support vectors equals .582 in every coordinate",
                  np.abs(cert - cfg.EXP4_STATIC_ENDPOINT).max() < 1e-12, f"{np.round(cert, 6).tolist()}"),
        check_row("static charge at tau=.05 is the endpoint (ES = max support for tau <= .1)",
                  abs(robust_charge(economy, 0.05)["charge"] - static["charge"]) < TOL, ""),
        check_row("brute-force simplex grid never beats the LP optimum", best >= static["charge"] - TOL,
                  f"grid minimum {best:.4f} at step {cfg.EXP4_BRUTE_FORCE_STEP}"),
    ]
    return {"static": static["charge"], "known": known, "delta": delta}, rows, checks


def identity_31() -> list[dict]:
    """ES_{1-tau}(Z_delta) = p*delta/tau + k*ES_{1-tau_hat}(Z), k = 1 - chi (equation (31)); monotone in delta."""
    rng = np.random.default_rng(cfg.SEED)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(2, 8))
        z, w = rng.uniform(0, 1, n), rng.dirichlet(np.ones(n))
        tau = float(rng.uniform(0.02, 0.5))
        deltas = np.sort(rng.uniform(0, min(0.99 * tau / P, 0.5), 4))
        for d in deltas:
            lhs = es_discrete(np.concatenate([z, [1.0, 0.0]]), np.concatenate([(1 - d) * w, [P * d, (1 - P) * d]]), tau)
            chi = P * d / tau
            rhs = chi + (1 - chi) * es_discrete(z, w, tau_hat(tau, d))
            worst = max(worst, abs(lhs - rhs))
    return [check_row("identity (31) holds for scalar test laws", worst < TOL, f"max abs error {worst:.2e}")]


def worst_mixture_at_cap(economy) -> list[dict]:
    """The static robust charge is nondecreasing in the contamination share, so the cap delta_bar is the worst admitted mixture."""
    deltas = np.linspace(0.0, 0.25, 26)
    charges = [robust_charge(economy, 0.05, None, d, P)["charge"] for d in deltas]
    return [check_row("static robust charge is nondecreasing in delta (largest admitted delta is worst)",
                      bool(np.all(np.diff(charges) >= -1e-9)), f"charge from {charges[0]:.4f} to {charges[-1]:.4f}")]


def panel_a(economy, delta: float) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Panel A: perfect-information net budget (1-chi)*M*lambda*Delta - F, closed form and by LP at tau=.05."""
    records = []
    for chi in cfg.EXP4_CHI_GRID:
        closed = (1 - chi) * ML * delta - F
        if chi < 1:
            d = delta_bar(chi, 0.05)
            r0 = robust_charge(economy, 0.05, None, d, P)["charge"]
            rpi = perfect_information_charge(economy, 0.05, d, P)["charge"]
            numeric = ML * (r0 - rpi) - F
        else:
            numeric = -F
        records.append({"chi": chi, "net_budget_closed_form": closed, "net_budget_lp": numeric})
    table = pd.DataFrame(records)
    chi_f = 1 - F / (ML * delta)
    rows = [comparison_row(f"Panel A net budget at chi={c}", v, r["net_budget_closed_form"], 5e-3)
            for c, v, r in zip(cfg.EXP4_CHI_GRID, cfg.EXP4_PANEL_A_PAPER, records)]
    rows.append(comparison_row("break-even share chi_F = 17/22", 17 / 22, chi_f, 5e-6))
    checks = [check_row("Panel A closed form equals the contaminated perfect-information LP",
                        np.abs(table.net_budget_closed_form - table.net_budget_lp).max() < 1e-6,
                        f"max abs difference {np.abs(table.net_budget_closed_form - table.net_budget_lp).max():.2e}"),
              check_row("net budget is zero at chi_F", abs((1 - chi_f) * ML * delta - F) < 1e-9, "")]
    return table, rows, checks


def panel_b(economy) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    """Panel B: ceilings max_m [V_m^{delta_bar}(tau) - F]/m over m independent binary reports, with identities (13)-(14)."""
    records, savings, idents = [], [], []
    for chi in cfg.EXP4_CHI_GRID:
        for tau in cfg.EXP4_TAU_GRID:
            d = delta_bar(chi, tau)
            r0 = robust_charge(economy, tau, None, d, P)["charge"]
            vs = {}
            for m in cfg.EXP4_REPORT_COUNTS:
                rec = binary_report_record_laws(m, cfg.EXP4_FLIP)
                re = robust_charge(economy, tau, rec, d, P)["charge"]
                vs[m] = ML * (r0 - re)
                if chi < 1 and m in (3, 9):
                    th = tau_hat(tau, d)
                    r0_hat = robust_charge(economy, th)["charge"]
                    re_hat = robust_charge(economy, th, rec)["charge"]
                    idents.append(max(abs(r0 - (chi + (1 - chi) * r0_hat)), abs(re - (chi + (1 - chi) * re_hat)),
                                      abs(vs[m] - (1 - chi) * ML * (r0_hat - re_hat))))
                savings.append({"chi": chi, "tau": tau, "m": m, "saving": vs[m], "net_ceiling": (vs[m] - F) / m})
            ceilings = {m: max((v - F) / m, 0.0) for m, v in vs.items()}
            best_m = max(ceilings, key=ceilings.get)
            records.append({"chi": chi, "tau": tau, "ceiling": ceilings[best_m], "best_m": best_m if ceilings[best_m] > 0 else 0,
                            "static_charge": r0})
    table = pd.DataFrame(records)
    rows = []
    for chi, paper in cfg.EXP4_PANEL_B_PAPER.items():
        for tau, value in zip(cfg.EXP4_TAU_GRID, paper):
            got = table[(table.chi == chi) & (table.tau == tau)].ceiling.iloc[0]
            rows.append(comparison_row(f"Panel B ceiling chi={chi}, tau={tau}", value, got, 1e-3))
    sat = table[table.chi == 1.0]
    checks = [
        check_row("identities (13) and (14): direct contaminated program equals chi + k * uncontaminated program at tau_hat",
                  max(idents) < 1e-6, f"max abs difference {max(idents):.2e} over {len(idents)} programs"),
        check_row("ceiling falls as chi rises at every tau",
                  all(np.all(np.diff(table[table.tau == t].ceiling.to_numpy()) <= 1e-12) for t in cfg.EXP4_TAU_GRID), ""),
        check_row("ceiling is zero at chi=1", bool((sat.ceiling == 0).all()), ""),
    ]
    return table, pd.DataFrame(savings), rows, checks


def panel_b_chi_sensitivity(economy, delta: float) -> pd.DataFrame:
    """Panel B ceilings at share values near chi=.75, with the bound ((1-chi) M lambda Delta - F)/m_min on the ceiling."""
    records = []
    for chi in cfg.EXP4_CHI_SENSITIVITY:
        for tau in cfg.EXP4_TAU_GRID:
            d = delta_bar(chi, tau)
            r0 = robust_charge(economy, tau, None, d, P)["charge"]
            nets = [(ML * (r0 - robust_charge(economy, tau, binary_report_record_laws(m, cfg.EXP4_FLIP), d, P)["charge"]) - F) / m
                    for m in cfg.EXP4_REPORT_COUNTS]
            records.append({"chi": chi, "tau": tau, "ceiling": max(max(nets), 0.0),
                            "perfect_information_net_budget": (1 - chi) * ML * delta - F})
    return pd.DataFrame(records)


def saturation(economy) -> list[dict]:
    """chi_tau >= 1: every allocation has robust charge one and every diagnostic has zero saving."""
    out, ok = [], True
    for chi in (1.0, 1.25, 2.0):
        for tau in cfg.EXP4_TAU_GRID:
            d = min(delta_bar(chi, tau), 1.0)
            r0 = robust_charge(economy, tau, None, d, P)["charge"]
            re = robust_charge(economy, tau, binary_report_record_laws(9, cfg.EXP4_FLIP), d, P)["charge"]
            ok &= abs(r0 - 1) < TOL and abs(re - 1) < TOL
    out.append(check_row("for chi_tau >= 1 charges equal one and savings are zero", ok, "chi in {1, 1.25, 2}, all tau"))
    return out


def figure(table_a: pd.DataFrame, table_b: pd.DataFrame) -> None:
    """Static plot of Figure 1: Panel A net budget and Panel B ceilings against chi."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(table_a.chi, table_a.net_budget_closed_form, "o-")
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set(title="Panel A: perfect-information net budget", xlabel="common-loss share chi", ylabel="(1-chi)*M*lambda*Delta - F")
    for tau in cfg.EXP4_TAU_GRID:
        sub = table_b[table_b.tau == tau]
        axes[1].plot(sub.chi, sub.ceiling, "o-", label=f"tau={tau}")
    axes[1].set(title="Panel B: ceiling with independent reports", xlabel="common-loss share chi", ylabel="max_m (V_m - F)/m")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_figure1.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    """Run experiment 4 and save aggregate results."""
    economy = appendix_c_economy(P)
    checks = economy_checks(economy)
    ends, rows, c = endpoints(economy)
    checks += c + identity_31() + worst_mixture_at_cap(economy)
    table_a, rows_a, c = panel_a(economy, ends["delta"])
    checks += c
    table_b, savings, rows_b, c = panel_b(economy)
    checks += c + saturation(economy)
    save_table("exp4_panel_b_chi_sensitivity", panel_b_chi_sensitivity(economy, ends["delta"]))
    comparison = pd.DataFrame(rows + rows_a + rows_b)
    save_table("exp4_comparison", comparison)
    save_table("exp4_panel_a", table_a)
    save_table("exp4_panel_b", table_b)
    save_table("exp4_panel_b_savings_by_reports", savings)
    save_table("exp4_checks", pd.DataFrame(checks))
    save_json("exp4_metrics", {"endpoints": ends, "chi_F": 1 - F / (ML * ends["delta"])})
    figure(table_a, table_b)
    print(comparison.to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    return {"comparison": comparison, "checks": checks}


if __name__ == "__main__":
    run()
