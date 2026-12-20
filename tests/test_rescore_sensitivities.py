"""Check participant-pair ranking kernels, tie handling and PR areas."""

import numpy as np
import pandas as pd
import pytest

from scripts.rescore_sensitivities import (
    ap_ref,
    arrays,
    continuous_pr,
    exact_group_means,
    exact_mean_matrix_rows,
    rank_auc,
    registry,
    scores,
    score_vectorized_draws,
    ranking,
    OBJECTS,
    COMMON,
)


def test_six_kernels_match_direct_weighted_auc():
    p = np.array([[0.7, 0.7, 0.4, 0.7, 0.2, 0.8], [0.3, 0.7, 0.8, 0.5, 0.7, 0.7]])
    groups = [np.array(v) for v in [[0, 1], [2], [3, 4], [5]]]
    starts = np.array([0, 2, 3, 5])
    n = np.array([2, 1, 2, 1])
    w = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [1, 1, 0, 2], [3, 0, 0, 1]], float)
    py = np.array([1, 1, 0, 0])
    y = np.repeat(py, n)
    result = scores(p, (y, py, w, n, starts, groups))
    wa = np.repeat(w, n, axis=1)
    we = np.repeat(w / n, n, axis=1)
    for mat, keys in ((p, ("A", "E", "C")), (exact_mean_matrix_rows(p)[None, :], ("B", "E_B", "D"))):
        targets = ((y, mat, wa), (y, mat, we), (py, [exact_group_means(v, groups) for v in mat], w))
        for key, (labels, probs, wt) in zip(keys, targets):
            direct = np.mean([score_vectorized_draws(labels, v, wt)["roc_auc"] for v in probs], axis=0)
            np.testing.assert_allclose(result[key], direct, atol=1e-14, rtol=0)


def test_leader_gap_is_separate_from_target_margin():
    names = COMMON + ("shallow_mlp_es_off", "shallow_mlp_es_on")
    panel = {}
    for i, name in enumerate(names):
        panel[name] = {}
        for o in OBJECTS:
            value = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2][i]
            if o == "D":
                value = [0.6, 0.72, 0.8, 0.5, 0.4, 0.3, 0.2][i]
            panel[name][o] = np.array([value, value, value])
    panel[names[1]]["D"][1] = 0.8
    results = {
        r["object_or_contrast"]: r
        for r in ranking("illustration", panel)
        if r["panel"] == "six_models_es_off"
    }
    db = results["D_vs_B"]
    assert db["target_runner_up"] == names[1]
    assert db["reference_leader"] == names[0]
    assert db["target_top2_margin"] == pytest.approx(0.08)
    assert db["target_vs_reference_leader_margin"] == pytest.approx(0.20)
    assert db["boot_tie_rate"] == 0.5
    assert db["did_top2"] == pytest.approx(-0.22)
    assert "target_vs_reference_leader_margin" not in results["C_vs_A"]
    assert results["C_vs_A"]["target_top2_margin"] == pytest.approx(0.1)


def test_pr_integrals_and_reference_weighting():
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.2, 0.9, 0.2, 0.1, 0.05])
    weights = np.array([[1, 1, 1, 1, 1], [1, 0, 2, 1, 1]])
    np.testing.assert_allclose(
        ap_ref(y, p, weights, 0.5), score_vectorized_draws(y, p, weights)["ap_std_05"]
    )
    for pi in [0.1, 0.3, 0.9]:
        wc = weights * y
        wn = weights * (1 - y)
        wstar = pi * wc / wc.sum(axis=1, keepdims=True) + (1 - pi) * wn / wn.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(
            ap_ref(y, p, weights, pi), score_vectorized_draws(y, p, wstar)["average_precision"]
        )
    assert continuous_pr(y, np.zeros(len(y))) == pytest.approx(0.4)
    assert continuous_pr(y, y.astype(float)) == pytest.approx(1.0)
    assert continuous_pr(np.array([0, 1]), np.array([1.0, 0.0])) == pytest.approx(1 - np.log(2))
    assert rank_auc(y, np.zeros(len(y))) == pytest.approx(0.5)


def test_incomplete_prediction_matrix_rejected():
    d = pd.DataFrame(
        dict(
            sample_id=["a", "b"] * 10,
            bootstrap_cluster=["p", "q"] * 10,
            outcome_ibd=[1, 0] * 10,
            split=np.repeat(np.arange(1, 11), 2),
            probability=[0.7, 0.2] * 10,
        )
    )
    with pytest.raises(ValueError, match="Incomplete run"):
        arrays(d.iloc[:-1], registry(d))
