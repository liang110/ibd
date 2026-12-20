"""Small numerical examples for the HMP2 control-aggregation checks."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import control_sensitivities as cs
from verify_control_sensitivities import transformed_endpoints


def test_order_even_median_and_half_credit():
    cases = np.array([0.5])
    controls = [np.array([1.0, 0.25, 0.75, 0.25]), np.array([0.5, 0.5, 1.0])]
    d = cs.control_run(cases, controls, "all")
    np.testing.assert_array_equal(d["first"], [[0, 0.5]])
    np.testing.assert_array_equal(d["control_specimens"], [[0.5, 1/3]])
    np.testing.assert_array_equal(d["control_mean"], [[0, 0]])
    np.testing.assert_array_equal(d["control_median"], [[0.5, 0.5]])
    np.testing.assert_array_equal(d["mean_minus_median"], [[-0.5, -0.5]])
    for n in (1, 2):
        k = cs.control_run(cases, controls, n)
        np.testing.assert_array_equal(k["control_median"], k["control_mean"])
    np.testing.assert_array_equal(cs.control_run(cases, controls, 1)["mean_total"], [[0, 0]])


def test_scale_precedes_aggregation_and_preserves_specimen_ranks():
    cases = np.array([0.30])
    controls = [np.array([0.01, 0.01, 0.99]), np.array([0.99, 0.01, 0.01])]
    raw = cs.control_run(cases, controls, "all")
    moved = cs.control_run(cases, controls, "all", (1, 1))
    for d in (raw, moved):
        assert d["first"].mean() == 0.5
        assert d["control_specimens"].mean() == 2/3
        assert d["control_median"].mean() == 1
    assert raw["control_mean"].mean() == 0
    assert moved["control_mean"].mean() == 1
    # The arithmetic midpoint of two transformed central scores can change rank.
    even = [np.array([0.01, 0.90])]
    assert cs.control_run(cases, even, "all")["control_median"].item() == 0
    assert cs.control_run(cases, even, "all", (2, 1))["control_median"].item() == 1


def test_nonidentity_map_keeps_distinct_extreme_scores():
    p = np.array([0, 1e-14, 0.5, 1-1e-13, 1-1e-14, 1.0])
    for g in cs.GRID:
        z = cs.transform(p, *g)
        assert z[0] == 0 and z[-1] == 1 and (z[1:] > z[:-1]).all()
    with pytest.raises(ValueError, match="Slope"):
        cs.transform(p, 1, 0)


def test_bootstrap_path_averages_run_aurocs_with_equal_person_mass():
    a = np.array([[1, 1], [2, 1], [0, 2], [2, 0]])
    b = np.array([[1, 1], [1, 0], [1, 1], [0, 2]])
    x = np.array([[0.25, 0.5], [0.875, 0.75]])
    t = [[np.array([0.25, 0.75, 0.25]), np.array([0.5, 0.25])],
         [np.array([0.75, 0.75, 0.75]), np.array([0.5, 0.25])]]
    runs = [cs.control_run(c, r, "all") for c, r in zip(x, t)]
    d = cs.evaluate(runs, a, b)
    for i, (wc, wt) in enumerate(zip(a, b)):
        for key, f in (("control_mean", np.mean), ("control_median", np.median)):
            expected = []
            for c, r in zip(x, t):
                expanded_cases = np.repeat(c, wc)
                expanded_controls = np.repeat([f(v) for v in r], wt)
                m = len(expanded_cases)
                ranks = rankdata(np.r_[expanded_cases, expanded_controls])
                expected.append((ranks[:m].sum() - m*(m+1)/2)/(m*len(expanded_controls)))
            assert d[key][i] == pytest.approx(np.mean(expected), abs=1e-14)
    with pytest.raises(ValueError, match="One-class"):
        cs.evaluate(runs, a, np.zeros_like(b))


def test_scale_grid_matches_log_domain_calculation():
    cases = np.array([0.09, 0.27, 0.71, 0.97])
    controls = [np.array([0.04, 0.07, 0.99]), np.array([0.05, 0.16, 0.91, 0.83])]
    wc, wt = np.array([[1, 1, 1, 1], [0, 2, 1, 1]]), np.array([[1, 1], [2, 0]])
    for scale in cs.GRID:
        d = cs.evaluate([cs.control_run(cases, controls, "all", scale)], wc, wt)
        m, h = transformed_endpoints(cases, controls, *scale, wc, wt)
        np.testing.assert_allclose(d["control_mean"][:2], m)
        np.testing.assert_allclose(d["control_median"][:2], h)


def test_pairing_precedes_percentiles_and_tied_maxima_share_credit():
    a = np.r_[0.3, [0.1, 0.3, 0.5], np.repeat(0.3, 10)]
    b = np.r_[0.3, [0.5, 0.3, 0.1], np.repeat(0.3, 10)]
    result = cs.summarize(cs.difference({"k": a}, {"k": b})["k"], True)
    assert result["lo_pp"] == pytest.approx(-38)
    assert result["hi_pp"] == pytest.approx(38)
    assert result["bonf_lo_pp"] == pytest.approx(-40 + 2/3)
    assert result["bonf_hi_pp"] == pytest.approx(40 - 2/3)
    assert result["negative"] == result["zero"] == result["positive"] == 1
    v = np.array([[1, -3, 1], [1, 2, 0], [0, 0, -2]])
    np.testing.assert_array_equal(cs.max_shares(v), [1.5, 1.5, 0])
    np.testing.assert_array_equal(cs.max_shares(abs(v)), [1.5, 0.5, 1])
