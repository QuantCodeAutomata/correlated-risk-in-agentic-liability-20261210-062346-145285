"""Experiment 1: baseline robust ES pricing and the value of state-excluding evidence.

Reproduces the two-state Bernoulli example and the three-state exclusion example of Section 2 and
Section 3.1, and checks Proposition 1 (overlap bounds and limiting gain).
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import (
    bernoulli_economy,
    binary_diagnostic_record_laws,
    three_state_economy,
    three_state_record_laws,
)
from src import config as cfg
from src.es import es_discrete, es_ru, es_ru_lp
from src.reporting import check_row, comparison_row, save_json, save_table
from src.robust_es import (
    endpoint,
    limiting_gain_factor,
    perfect_information_endpoint,
    record_overlap,
    robust_charge,
    routed_charge,
)

TOL = 1e-8  # numerical tolerance for equality checks


def es_cross_checks() -> list[dict]:
    """Step 1: exact ES against the Rockafellar-Uryasev infimum (grid over atoms and LP) on random discrete laws."""
    rng = np.random.default_rng(cfg.SEED)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(1, 12))
        values = rng.uniform(0, 1, n)
        probs = rng.dirichlet(np.ones(n))
        tau = float(rng.choice([1.0, 0.5, 0.1, 0.03, 0.001]))
        exact = es_discrete(values, probs, tau)
        worst = max(worst, abs(exact - es_ru(values, probs, tau)), abs(exact - es_ru_lp(values, probs, tau)))
    return [check_row("exact discrete ES equals the Rockafellar-Uryasev infimum (equation (1))", worst < TOL,
                      f"max abs difference over 200 random laws = {worst:.2e}")]


def two_state() -> tuple[dict, list[dict]]:
    """Steps 2-5 on the two-state economy."""
    p, tau, err = cfg.EXP1_P, cfg.EXP1_TAU, cfg.EXP1_DIAGNOSTIC_ERROR
    ml = cfg.EXP1_M_LAMBDA
    economy = bernoulli_economy(p)
    rec = binary_diagnostic_record_laws(err)
    static = robust_charge(economy, tau)
    # static charge by grid search over a in [0,1] with exact ES in both states
    def worst_es(a: float) -> float:
        alloc = np.array([[a, 1 - a]])
        return routed_charge(economy, alloc, np.ones((2, 1)), tau)

    grid = np.linspace(0, 1, 1001)
    grid_values = np.array([worst_es(a) for a in grid])
    grid_charge, grid_a = float(grid_values.min()), float(grid[grid_values.argmin()])

    routing = np.array([[1.0, 0.0], [0.0, 1.0]])  # record s reports state s: use the architecture that pays p there
    routed_es = routed_charge(economy, routing, rec, tau)
    values = np.array([0.0, p, 1.0])
    probs = np.array([(1 - p) * err, 1 - err, p * err])
    state1_values = np.concatenate([routing[:, 0] * p + routing[:, 1] * 1.0, routing[:, 0] * p + routing[:, 1] * 0.0])
    state1_probs = np.concatenate([rec[0] * p, rec[0] * (1 - p)])
    atoms: dict[float, float] = {}
    for v, w in zip(state1_values, state1_probs):
        atoms[round(float(v), 10)] = atoms.get(round(float(v), 10), 0.0) + float(w)
    atom_probs = [atoms.get(0.0, 0.0), atoms.get(round(p, 10), 0.0), atoms.get(1.0, 0.0)]
    mean = float(np.dot(values, probs))

    cond_means = []
    for theta in range(2):
        for s in range(2):
            cond_means.append(float(routing[s] @ (economy[theta][0][1].T @ economy[theta][0][0])))
    contingent = robust_charge(economy, tau, rec)
    overlap = record_overlap(rec)

    prop1 = []
    for t in [x for x in cfg.EXP1_TAU_GRID if x <= overlap + 1e-15]:
        r0 = robust_charge(economy, t)["charge"]
        re = robust_charge(economy, t, rec)["charge"]
        r_low = robust_charge(economy, min(t / overlap, 1.0))["charge"]
        v = ml * (r0 - re)
        prop1.append({
            "tau": t, "R0": r0, "RE": re, "R0_tau_over_O": r_low, "saving": v,
            "saving_upper_bound": ml * (r0 - r_low),
            "bounds_hold": bool(r_low - TOL <= re <= r0 + TOL and -TOL <= v <= ml * (r0 - r_low) + TOL),
        })
    limits = {t: ml * (robust_charge(economy, t)["charge"] - robust_charge(economy, t, rec)["charge"])
              for t in cfg.EXP1_TAU_GRID}
    gain = limiting_gain_factor(economy, rec)
    r_inf_theta = endpoint(economy)["charge"]
    metrics = {
        "static_charge_lp": static["charge"], "static_charge_grid": grid_charge, "static_allocation_grid": grid_a,
        "static_allocation_lp": static["allocation"].ravel(),
        "routed_es": routed_es, "routed_probs_at_0_p_1": atom_probs, "routed_mean": mean,
        "saving": ml * (static["charge"] - routed_es), "contingent_charge_tau": contingent["charge"],
        "contingent_saving": ml * (static["charge"] - contingent["charge"]),
        "conditional_means": cond_means, "overlap": overlap, "proposition1": prop1,
        "saving_by_tau": limits, "r_inf_theta": r_inf_theta, "record_endpoints": gain["record_endpoints"],
        "limiting_gain": ml * gain["gain"], "r_inf_perfect_information": perfect_information_endpoint(economy),
    }
    paper = cfg.EXP1_REFERENCE
    rows = [
        comparison_row("two-state static charge R_tau^0 (tau=.1)", paper["static_charge"], static["charge"], 5e-4),
        comparison_row("routed ES", paper["routed_es"], routed_es, 5e-4),
        comparison_row("routed prob at 0", paper["routed_probs"][0], atom_probs[0], 5e-4),
        comparison_row("routed prob at .2", paper["routed_probs"][1], atom_probs[1], 5e-4),
        comparison_row("routed prob at 1", paper["routed_probs"][2], atom_probs[2], 5e-4),
        comparison_row("saving of the routed rule", paper["saving"], ml * (static["charge"] - routed_es), 5e-4),
        comparison_row("overlap O_E", paper["overlap"], overlap, 5e-4),
    ]
    checks = [
        check_row("static charge by grid search equals (1+p)/2 at a=(.5,.5)",
                  abs(grid_charge - (1 + p) / 2) < 1e-9 and abs(grid_a - 0.5) < 1e-9, f"grid {grid_charge:.6f} at a={grid_a:.3f}"),
        check_row("routed payout has mean p", abs(mean - p) < TOL, f"mean = {mean:.6f}"),
        check_row("E[a(S).X | S=s] = p for every record and state", max(abs(m - p) for m in cond_means) < TOL,
                  f"max deviation {max(abs(m - p) for m in cond_means):.2e}"),
        check_row("optimal contingent saving is at least the routed-rule saving", contingent["charge"] <= routed_es + TOL,
                  f"R_tau^E = {contingent['charge']:.6f}"),
        check_row("Proposition 1 bounds hold at every tau <= O_E", all(r["bounds_hold"] for r in prop1), f"{len(prop1)} tail masses"),
        check_row("endpoint r_inf({1,2}) = (1+p)/2 = .6", abs(r_inf_theta - 0.6) < TOL, f"{r_inf_theta:.6f}"),
        check_row("every record is compatible with both states, so limiting gain is zero", abs(gain["gain"]) < TOL, f"{gain['gain']:.2e}"),
        check_row("V_E(tau) decreases to zero as tau -> 0", limits[min(limits)] < 1e-3 and limits[min(limits)] <= limits[0.01] + TOL,
                  f"V_E(1e-6) = {limits[min(limits)]:.2e}"),
    ]
    return metrics | {"comparison": rows}, checks


def three_state() -> tuple[dict, list[dict]]:
    """Step 6: three-state exclusion example, endpoints and record-contingent problems at small tau."""
    economy, rec = three_state_economy(), three_state_record_laws()
    ml = cfg.EXP1_M_LAMBDA
    static = endpoint(economy)
    gain = limiting_gain_factor(economy, rec)
    sets = [[1, 2], [0, 2], [0, 1]]  # states compatible with records 1, 2, 3 (0-indexed state sets)
    per_set = {str(s): endpoint(economy, s)["charge"] for s in sets}
    by_tau = []
    for t in cfg.EXP1_THREE_STATE_TAU_GRID:
        r0 = robust_charge(economy, t)["charge"]
        re = robust_charge(economy, t, rec)["charge"]
        by_tau.append({"tau": t, "R0": r0, "RE": re, "saving": ml * (r0 - re)})
    paper = cfg.EXP1_REFERENCE
    rows = [
        comparison_row("three-state static endpoint r_inf(Theta)", paper["three_state_static"], static["charge"], 5e-4),
        comparison_row("endpoint of record excluding state 3, r_inf({1,2})", paper["three_state_records"][0], per_set["[0, 1]"], 5e-4),
        comparison_row("endpoint r_inf({1,3})", paper["three_state_records"][1], per_set["[0, 2]"], 5e-4),
        comparison_row("endpoint r_inf({2,3})", paper["three_state_records"][2], per_set["[1, 2]"], 5e-4),
        comparison_row("limiting gain", 0.0, ml * gain["gain"], 5e-4),
    ]
    smallest = by_tau[-1]
    checks = [
        check_row("record-contingent saving -> 0 as tau -> 0", smallest["saving"] < 1e-3, f"V_E({smallest['tau']:g}) = {smallest['saving']:.2e}"),
        check_row("every record excludes exactly one state", all(len(s) == 2 for s in record_sets(rec)), ""),
    ]
    return {"static_endpoint": static["charge"], "record_endpoints": per_set, "limiting_gain": ml * gain["gain"],
            "by_tau": by_tau, "comparison": rows}, checks


def record_sets(rec: np.ndarray) -> list[list[int]]:
    """Compatible state sets for each record column."""
    return [list(np.flatnonzero(rec[:, s] > 0)) for s in range(rec.shape[1])]


def run() -> dict:
    """Run all parts of experiment 1 and save aggregate results."""
    checks = es_cross_checks()
    two, c2 = two_state()
    three, c3 = three_state()
    checks += c2 + c3
    comparison = pd.DataFrame(two.pop("comparison") + three.pop("comparison"))
    prop1 = pd.DataFrame(two.pop("proposition1"))
    tau_table = pd.DataFrame([{"tau": t, "saving_two_state": v} for t, v in two.pop("saving_by_tau").items()])
    tau_table = tau_table.merge(pd.DataFrame(three["by_tau"]).rename(columns={"saving": "saving_three_state"})[["tau", "saving_three_state"]],
                                on="tau", how="outer").sort_values("tau", ascending=False)
    save_table("exp1_comparison", comparison)
    save_table("exp1_proposition1", prop1)
    save_table("exp1_saving_vs_tau", tau_table)
    save_table("exp1_checks", pd.DataFrame(checks))
    save_json("exp1_metrics", {"two_state": two, "three_state": three})
    print(comparison.to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    return {"comparison": comparison, "checks": checks}


if __name__ == "__main__":
    run()
