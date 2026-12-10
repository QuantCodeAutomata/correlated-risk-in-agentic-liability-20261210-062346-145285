"""Integration tests: every experiment workflow's paper-property checks hold (no files are written)."""

import numpy as np
import pytest

from exp import exp1_baseline, exp3_testing_depth, exp4_contamination, exp5_shared_error, exp6_private_production
from src.private_production import d3_construction, error_rate, grid_h, panel_record_laws


def failed(*results) -> list[str]:
    """Claims of every check row (dict with a 'holds' key) found in the nested results that do not hold."""
    out: list[str] = []
    for item in results:
        if isinstance(item, dict) and "holds" in item:
            if not item["holds"]:
                out.append(item["claim"])
        elif isinstance(item, (list, tuple)):
            out += failed(*item)
    return out


def test_exp1_two_state_and_three_state_examples():
    assert not failed(exp1_baseline.es_cross_checks(), exp1_baseline.two_state(), exp1_baseline.three_state())


def test_exp3_information_and_depth_properties():
    assert not failed(exp3_testing_depth.monotone_and_limit(), exp3_testing_depth.likelihood_ratio_bounds(),
                      exp3_testing_depth.zero_error_boundary(), exp3_testing_depth.fixed_source_overlap())


def test_exp4_identities_and_endpoints():
    economy = exp4_contamination.appendix_c_economy(0.3) if hasattr(exp4_contamination, "appendix_c_economy") else None
    if economy is None:
        from data.generate_synthetic import appendix_c_economy
        economy = appendix_c_economy(0.3)
    assert not failed(exp4_contamination.economy_checks(economy), exp4_contamination.endpoints(economy),
                      exp4_contamination.identity_31(), exp4_contamination.saturation(economy))


def test_exp5_overlap_identity_and_full_support():
    assert not failed(exp5_shared_error.overlap_identity(), exp5_shared_error.full_support(), exp5_shared_error.bound_vanishes())


def test_exp6_calibration_and_incentives():
    comps, metrics = exp6_private_production.calibration()
    assert all(c["verdict"] == "reproduced" for c in comps)
    assert metrics["B_tau"] == pytest.approx(26.0)
    assert not failed(exp6_private_production.d3_table(), exp6_private_production.overlap_and_alpha())


def test_exp6_finite_comparison_matches_reported_table():
    _, comps = exp6_private_production.finite_comparison()
    assert all(c["verdict"] == "reproduced" for c in comps)


def test_panel_laws_are_reflections_and_probabilities():
    p_law, q_law = panel_record_laws(np.array([0.5, 1.0, 2.0]), 1.0)
    assert p_law.sum() == pytest.approx(1.0) and q_law.sum() == pytest.approx(1.0)
    assert np.allclose(q_law, p_law[::-1])


def test_error_rate_and_grid_constant():
    assert error_rate(0.0, 1.0) == pytest.approx(0.5)
    assert grid_h(1.0, 0.01) == pytest.approx((np.exp(0.01) - 1) / 0.01)


def test_d3_omega_is_linear_in_tau():
    a = d3_construction(0.04, 1.0, 0.1, 0.2, 0.8, 100, 0.6, 1.0, 0.55)
    b = d3_construction(0.02, 1.0, 0.1, 0.2, 0.8, 100, 0.6, 1.0, 0.55)
    assert a["omega"] / 0.04 == pytest.approx(b["omega"] / 0.02)
    assert a["slack"] > 0 and b["slack"] > 0
