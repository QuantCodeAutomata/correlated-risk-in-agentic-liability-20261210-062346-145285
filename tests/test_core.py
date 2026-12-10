"""Unit tests for exact ES, robust LPs and information helpers on synthetic inputs."""

import numpy as np
import pytest

from data.generate_synthetic import bernoulli_economy, binary_diagnostic_record_laws
from src.es import es_discrete, es_ru, es_ru_lp
from src.information import (
    binary_count_laws, chernoff_information, information, majority_error, majority_saving,
    majority_saving_closed_form, minimax_classification_error, overlap,
)
from src.robust_es import record_overlap, robust_charge, routed_charge


def test_es_fractional_atom_and_mean_limit():
    values, probs = np.array([0.0, 0.2, 1.0]), np.array([0.008, 0.99, 0.002])
    assert es_discrete(values, probs, 0.1) == pytest.approx(0.216)
    assert es_discrete(values, probs, 1.0) == pytest.approx(values @ probs)


def test_es_matches_rockafellar_uryasev():
    rng = np.random.default_rng(0)
    for tau in (1.0, 0.3, 0.05):
        v, w = rng.uniform(size=7), rng.dirichlet(np.ones(7))
        assert es_discrete(v, w, tau) == pytest.approx(es_ru(v, w, tau))
        assert es_discrete(v, w, tau) == pytest.approx(es_ru_lp(v, w, tau), abs=1e-7)


def test_es_single_atom_and_invalid_tau():
    assert es_discrete(np.array([0.4]), np.array([1.0]), 0.01) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        es_discrete(np.array([0.4]), np.array([1.0]), 0.0)


def test_two_state_static_and_contingent_charge():
    economy = bernoulli_economy(0.2)
    assert robust_charge(economy, 0.1)["charge"] == pytest.approx(0.6)
    rec = binary_diagnostic_record_laws(0.01)
    assert robust_charge(economy, 0.1, rec)["charge"] == pytest.approx(0.216)
    assert routed_charge(economy, np.eye(2), rec, 0.1) == pytest.approx(0.216)
    assert record_overlap(rec) == pytest.approx(0.02)


def test_majority_saving_closed_form_and_overlap_identity():
    alpha = majority_error(3, 0.2)
    assert majority_saving(alpha, 0.2, 0.1) == pytest.approx(majority_saving_closed_form(alpha, 0.2, 0.1))
    p_law, q_law = binary_count_laws(4, 0.2)
    assert overlap(p_law, q_law) == pytest.approx(2 * majority_error(4, 0.2))
    assert minimax_classification_error(p_law, q_law) == pytest.approx(overlap(p_law, q_law) / 2)
    assert information(p_law, q_law) == pytest.approx(4 * chernoff_information(0.2))
