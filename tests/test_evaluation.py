import numpy as np
import pytest

from credit_risk.evaluation import (
    best_threshold,
    bootstrap_intervals,
    calibration_table,
    cost_sensitivity,
    decision_summary,
    no_model_cost,
    risk_band,
    theoretical_threshold,
)


def test_decision_summary_counts_and_cost():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1, 0.05])
    s = decision_summary(y, p, threshold=0.5, cost_missed=5, cost_false_alarm=1)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (1, 1, 1, 2)
    assert s["recall"] == 0.5 and s["precision"] == 0.5
    assert s["cost_per_customer"] == pytest.approx((5 * 1 + 1 * 1) / 5)


def test_best_threshold_matches_theory_for_calibrated_probabilities():
    # Outcomes drawn from the probabilities themselves = perfectly calibrated.
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 200_000)
    y = rng.binomial(1, p)
    found = best_threshold(y, p, cost_missed=5, cost_false_alarm=1)
    assert found == pytest.approx(theoretical_threshold(5, 1), abs=0.02)


def test_no_model_costs():
    costs = no_model_cost(np.array([1, 0, 0, 0]), cost_missed=5, cost_false_alarm=1)
    assert costs == {"flag_nobody": 1.25, "flag_everyone": 0.75}


def test_calibration_table_recovers_rates():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 50_000)
    table = calibration_table(rng.binomial(1, p), p, bins=5)
    assert len(table) == 5
    assert np.allclose(table["predicted"], table["observed"], atol=0.02)


@pytest.mark.parametrize("p, band", [(0.05, "Low"), (0.2, "Medium"), (0.4, "High"),
                                     (0.8, "Very high"), (1.0, "Very high")])
def test_risk_bands(p, band):
    assert risk_band(p) == band


def scored_customers(n: int, seed: int = 3):
    """Outcomes, calibrated probabilities, and a benchmark that only guesses."""
    rng = np.random.default_rng(seed)
    p = rng.beta(1, 3, n)
    return rng.binomial(1, p), p, rng.uniform(0, 1, n)


def test_bootstrap_intervals_surround_the_estimates():
    table = bootstrap_intervals(*scored_customers(2000), threshold=0.17, repeats=200)
    assert (table["low"] < table["estimate"]).all() and (table["estimate"] < table["high"]).all()
    assert table.loc["roc_auc_gain", "low"] > 0  # clearly better than guessing


def test_bootstrap_intervals_narrow_with_more_customers():
    small, large = (bootstrap_intervals(*scored_customers(n), threshold=0.17, repeats=200)
                    for n in (500, 8000))
    assert ((large["high"] - large["low"]) < (small["high"] - small["low"])).all()


def test_no_gain_when_the_benchmark_is_the_same_model():
    y, p, _ = scored_customers(500)
    gain = bootstrap_intervals(y, p, p, threshold=0.17, repeats=50).loc["roc_auc_gain"]
    assert (gain == 0).all()


def test_cost_sensitivity_lowers_the_line_as_misses_get_dearer():
    y, p, _ = scored_customers(20_000)
    table = cost_sensitivity(y, p, y, p, fixed_threshold=best_threshold(y, p))
    assert table["threshold"].is_monotonic_decreasing
    # Chosen and scored on the same customers here, so adapting can never lose.
    assert (table["saving"] >= table["saving_fixed"]).all()
    assert table.loc[5, "saving"] == table.loc[5, "saving_fixed"]
