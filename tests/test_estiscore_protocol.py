from __future__ import annotations

import copy
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate_cluster_weights import generate_shared_weights
from estiscore import (
    evaluate,
    evaluate_full,
    read_table,
    score_vectorized_draws,
    validate_declaration,
    validate_inputs,
)

BASE_DECL = json.loads((ROOT / "examples" / "declaration.json").read_text(encoding="utf-8"))


def exact_rational_metrics(y, probs, weights):
    items = [(Fraction(p), int(yi), Fraction(w)) for p, yi, w in zip(probs, y, weights)]
    unique_p = sorted({it[0] for it in items}, reverse=True)
    pgs, ngs = [], []
    for up in unique_p:
        pgs.append(sum((w for p, yi, w in items if p == up and yi == 1), Fraction(0)))
        ngs.append(sum((w for p, yi, w in items if p == up and yi == 0), Fraction(0)))
    npos = sum(pgs, Fraction(0))
    nneg = sum(ngs, Fraction(0))
    tot_w = npos + nneg
    pi = npos / tot_w
    tp, fp, auc_num, ap_num, ap_std_num = (
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
        Fraction(0),
    )
    for pg, ng in zip(pgs, ngs):
        tp += pg
        fp += ng
        auc_num += pg * (nneg - fp + Fraction(1, 2) * ng)
        if tp + fp > 0:
            ap_num += pg * (tp / (tp + fp))
        tpr = tp / npos
        fpr = fp / nneg
        if tpr + fpr > 0:
            ap_std_num += pg * (tpr / (tpr + fpr))
    auroc = auc_num / (npos * nneg)
    ap = ap_num / npos
    ap_adj = ap - pi
    ap_skill = ap_adj / (Fraction(1) - pi)
    ap_std_05 = ap_std_num / npos
    brier = sum((w * (p - yi) ** 2 for p, yi, w in items), Fraction(0)) / tot_w
    bs_ref = pi * (Fraction(1) - pi)
    bss = (bs_ref - brier) / bs_ref
    return {
        "roc_auc": float(auroc),
        "average_precision": float(ap),
        "ap_minus_prevalence": float(ap_adj),
        "ap_skill_normalized": float(ap_skill),
        "ap_std_05": float(ap_std_05),
        "brier": float(brier),
        "brier_skill_score": float(bss),
    }


def make_fixture():
    specimens = [
        ("u0_s1", "u0", 1, 1, 0, "15/16", "15/16", "14/16", "4/16"),
        ("u0_s2", "u0", 1, 2, 14, "15/16", "15/16", "4/16", "14/16"),
        ("u0_s3", "u0", 1, 3, 45, "14/16", "14/16", "12/16", "4/16"),
        ("u1_s1", "u1", 1, 1, 0, "6/16", "6/16", "14/16", "6/16"),
        ("u2_s1", "u2", 1, 1, 0, "4/16", "6/16", "6/16", "14/16"),
        ("u3_s1", "u3", 0, 1, 0, "5/16", "5/16", "10/16", "4/16"),
        ("u4_s1", "u4", 0, 1, 0, "7/16", "7/16", "4/16", "10/16"),
        ("u4_s2", "u4", 0, 2, 20, "7/16", "7/16", "8/16", "8/16"),
        ("u5_s1", "u5", 0, 1, 0, "10/16", "4/16", "2/16", "8/16"),
        ("u5_s2", "u5", 0, 2, 60, "4/16", "10/16", "8/16", "2/16"),
    ]
    rec_rows, ord_rows = [], []
    for sid, pid, y, rord, days, m1r1, m1r2, m2r1, m2r2 in specimens:
        ord_rows.append(
            {
                "target": "FixtureTarget",
                "sample_id": sid,
                "retained_order": rord,
                "days_since_enrollment": days,
            }
        )
        for model, r1, r2 in [("M1", m1r1, m1r2), ("M2", m2r1, m2r2), ("const", "8/16", "8/16")]:
            for split_id, val in [(1, r1), (2, r2)]:
                rec_rows.append(
                    {
                        "direction": "Src_to_FixtureTarget",
                        "model": model,
                        "split": split_id,
                        "sample_id": sid,
                        "bootstrap_cluster": pid,
                        "outcome_ibd": y,
                        "probability": float(Fraction(val)),
                    }
                )
    pids = ["u0", "u1", "u2", "u3", "u4", "u5"]
    draws = [
        [2, 1, 0, 1, 1, 1],
        [1, 2, 0, 2, 0, 1],
        [0, 1, 2, 1, 2, 0],
        [1, 1, 1, 0, 2, 1],
        [3, 0, 0, 1, 1, 1],
    ]
    w_rows = []
    for rep, mult in enumerate(draws):
        for pid, w in zip(pids, mult):
            w_rows.append({"direction": "Src_to_FixtureTarget", "replicate": rep, "bootstrap_cluster": pid, "weight": w})

    decl = copy.deepcopy(BASE_DECL)
    decl.pop("models")
    decl.update(
        {
            "direction": "Src_to_FixtureTarget",
            "target": "FixtureTarget",
            "model": "M2",
            "upstream_run_semantics": "source_cv_or_subsample_fold",
            "eligibility": "all_retained",
            "assessment_time": "after_collection_of_all_retained_specimens",
            "expected_runs": [1, 2],
            "expected_draws": 5,
            "min_valid_draws": 5,
        }
    )
    return decl, pd.DataFrame(rec_rows), pd.DataFrame(w_rows), pd.DataFrame(ord_rows), specimens


def test_exact_rational_all_six_objects_seven_metrics():
    decl, recs, weights, order, specimens = make_fixture()
    decl["metrics"] = list(decl["metrics"]) + ["brier_skill_score"]
    scores, contrasts = evaluate(decl, recs, weights, order)
    assert set(scores["object"]) == {"A", "B", "C", "D", "E", "E_B"}
    assert set(scores["metric"]) == {
        "roc_auc",
        "average_precision",
        "ap_minus_prevalence",
        "ap_skill_normalized",
        "ap_std_05",
        "brier",
        "brier_skill_score",
    }
    # Verify emitted prevalence and constant-prevalence Brier baseline
    row_a = scores.query("object == 'A' and metric == 'brier'").iloc[0]
    row_c = scores.query("object == 'C' and metric == 'brier'").iloc[0]
    assert np.isclose(row_a["weighted_prevalence"], 0.5, atol=1e-15)
    assert np.isclose(row_a["constant_brier_baseline"], 0.25, atol=1e-15)
    assert np.isclose(row_c["weighted_prevalence"], 0.5, atol=1e-15)
    assert np.isclose(row_c["constant_brier_baseline"], 0.25, atol=1e-15)

    y = [s[2] for s in specimens]
    pids = ["u0", "u1", "u2", "u3", "u4", "u5"]
    py = [1, 1, 1, 0, 0, 0]
    groups = [[i for i, s in enumerate(specimens) if s[1] == p] for p in pids]
    m_per = [len(groups[pids.index(s[1])]) for s in specimens]
    r1 = [Fraction(s[7]) for s in specimens]
    r2 = [Fraction(s[8]) for s in specimens]
    ens = [(a + b) / 2 for a, b in zip(r1, r2)]
    w_spec = [Fraction(1)] * 10
    w_eqp = [Fraction(1, m) for m in m_per]
    w_part = [Fraction(1)] * 6

    exact = {}
    a1, a2 = exact_rational_metrics(y, r1, w_spec), exact_rational_metrics(y, r2, w_spec)
    e1, e2 = exact_rational_metrics(y, r1, w_eqp), exact_rational_metrics(y, r2, w_eqp)
    q1 = [sum((r1[i] for i in g), Fraction(0)) / len(g) for g in groups]
    q2 = [sum((r2[i] for i in g), Fraction(0)) / len(g) for g in groups]
    c1, c2 = exact_rational_metrics(py, q1, w_part), exact_rational_metrics(py, q2, w_part)
    exact["A"] = {m: 0.5 * (a1[m] + a2[m]) for m in a1}
    exact["E"] = {m: 0.5 * (e1[m] + e2[m]) for m in e1}
    exact["C"] = {m: 0.5 * (c1[m] + c2[m]) for m in c1}
    exact["B"] = exact_rational_metrics(y, ens, w_spec)
    exact["E_B"] = exact_rational_metrics(y, ens, w_eqp)
    qbar = [sum((ens[i] for i in g), Fraction(0)) / len(g) for g in groups]
    exact["D"] = exact_rational_metrics(py, qbar, w_part)

    max_err = max(abs(r["point"] - exact[r["object"]][r["metric"]]) for _, r in scores.iterrows())
    assert max_err <= 4.440892098500626e-16

    for m in exact["A"]:
        eb_b = contrasts.query("contrast == 'E_B_minus_B' and metric == @m")["point"].iloc[0]
        d_eb = contrasts.query("contrast == 'D_minus_E_B' and metric == @m")["point"].iloc[0]
        d_b = contrasts.query("contrast == 'D_minus_B' and metric == @m")["point"].iloc[0]
        assert abs((eb_b + d_eb) - d_b) <= 1e-15


def test_non_dyadic_r3_exact_rational_aggregation():
    """Check each rounding step for R=3 and the Brier variance identity in Eq. (8)."""
    from estiscore import exact_group_means, exact_mean_matrix_rows

    decl, recs, weights, order, specimens = make_fixture()
    r1 = recs.loc[(recs["model"] == "M2") & (recs["split"] == 1)].copy()
    r2 = recs.loc[(recs["model"] == "M2") & (recs["split"] == 2)].copy()
    r3 = r1.copy()
    r3["split"] = 3
    r3["probability"] = np.clip(0.3 * r1["probability"].to_numpy() + 0.7 * r2["probability"].to_numpy(), 0.0, 1.0)
    recs3 = pd.concat([r1, r2, r3], ignore_index=True)
    decl["expected_runs"] = [1, 2, 3]
    decl["metrics"].append("brier_skill_score")
    scores, contrasts = evaluate(decl, recs3, weights, order)
    runs = np.stack([r.probability.to_numpy() for r in (r1, r2, r3)])
    groups = [np.flatnonzero(r1.bootstrap_cluster == p) for p in sorted(r1.bootstrap_cluster.unique())]
    y = [s[2] for s in specimens]
    py = [y[g[0]] for g in groups]
    equal = [Fraction(1, len(g)) for g in groups for _ in g]

    # Round once at the end of each mean, including between the two means in D.
    exact = [sum(map(Fraction, col)) / 3 for col in runs.T]
    assert exact[0] == Fraction(25, 48)
    ensemble = np.array(exact, dtype=np.float64)
    np.testing.assert_array_equal(exact_mean_matrix_rows(runs), ensemble)
    references = {}
    for vec, names in [(r, ("A", "E", "C")) for r in runs] + [(ensemble, ("B", "E_B", "D"))]:
        means = [float(sum(map(Fraction, vec[g])) / len(g)) for g in groups]
        np.testing.assert_array_equal(exact_group_means(vec, groups), means)
        for name, labels, probs, counts in zip(names, (y, y, py), (vec, vec, means),
                                                ([1] * len(y), equal, [1] * len(py))):
            references.setdefault(name, []).append(exact_rational_metrics(labels, probs, counts))
    assert len(scores) == 42
    for row in scores.itertuples():
        expected = np.mean([ref[row.metric] for ref in references[row.object]])
        assert row.point == pytest.approx(expected, rel=0, abs=1e-15)

    variance = np.mean([np.var(ensemble[g]) for g in groups])
    d_eb_brier = contrasts.query("contrast == 'D_minus_E_B' and metric == 'brier'")["point"].iloc[0]
    assert d_eb_brier == pytest.approx(-variance, rel=0, abs=1e-15)


def test_ap_std_05_is_strictly_prevalence_invariant():
    y = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.7, 0.4, 0.8, 0.5, 0.2], dtype=np.float64)
    W = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [4.0, 4.0, 4.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 4.0, 4.0, 4.0],
        ]
    )
    res = score_vectorized_draws(y, p, W)
    assert res["ap_skill_normalized"][1] > res["ap_skill_normalized"][0] > res["ap_skill_normalized"][2]
    assert np.allclose(res["ap_std_05"], res["ap_std_05"][0], atol=1e-15)


def test_constant_baseline_near_zero_guard_and_single_fit_collapse():
    decl, recs, weights, order, _ = make_fixture()
    decl["model"] = "const"
    scores, contrasts = evaluate(decl, recs, weights, order)
    for m in ["ap_minus_prevalence", "ap_skill_normalized"]:
        assert np.allclose(scores.query("metric == @m")["point"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(scores.query("metric == 'ap_std_05'")["point"].to_numpy(), 0.5, atol=1e-15)
    brier_zero = contrasts.query("metric == 'brier' and contrast in ['C_minus_E', 'D_minus_E_B']")
    assert (brier_zero["ci_excludes_zero"] == False).all()

    decl_r1 = copy.deepcopy(decl)
    decl_r1["model"] = "M2"
    decl_r1["upstream_run_semantics"] = "single_fit"
    decl_r1["expected_runs"] = [1]
    recs_r1 = recs.loc[recs["split"] == 1].copy()
    _, co_r1 = evaluate(decl_r1, recs_r1, weights, order)
    for pair in ["B_minus_A", "D_minus_C"]:
        vals = co_r1.query("contrast == @pair")["point"].to_numpy()
        assert np.allclose(vals, 0.0, atol=1e-15)


def test_calendar_window_bca_and_multimodel_turnover():
    decl, recs, weights, order, _ = make_fixture()
    decl["eligibility"] = "within_days_k"
    decl["assessment_time"] = "within_calendar_window_days"
    decl["order_key"] = "days_since_enrollment"
    decl["calendar_window_days"] = 30
    decl["interval"] = "bca_95"
    scores, contrasts = evaluate(decl, recs, weights, order)
    assert int(scores["n_specimens"].iloc[0]) == 8
    # Quantitative assertions on finite ordered BCa intervals
    assert np.all(np.isfinite(scores[["ci_low", "ci_high"]].to_numpy()))
    assert (scores["ci_low"] <= scores["ci_high"] + 1e-12).all()
    assert np.all(np.isfinite(contrasts[["ci_low", "ci_high"]].to_numpy()))

    # Multi-model declaration with leader turnover, top-2 margin CIs, Delta_DID, and C_vs_E/D_vs_E_B
    decl_m = copy.deepcopy(decl)
    decl_m.pop("model")
    decl_m["models"] = ["M1", "M2"]
    decl_m["eligibility"] = "all_retained"
    decl_m["assessment_time"] = "after_collection_of_all_retained_specimens"
    decl_m["order_key"] = "retained_order"
    decl_m.pop("calendar_window_days")
    decl_m["interval"] = "percentile_95"
    sc_m, _, rk_m = evaluate_full(decl_m, recs, weights, order)
    assert set(sc_m["model"]) == {"M1", "M2"}
    assert set(rk_m["metric"]) == {"roc_auc", "ap_std_05", "brier"}
    assert {"C_vs_E", "D_vs_E_B", "C_vs_A", "D_vs_A"}.issubset(set(rk_m["object_or_contrast"]))
    ca_row = rk_m.query("metric == 'roc_auc' and object_or_contrast == 'C_vs_A'").iloc[0]
    assert bool(ca_row["plugin_leader_flipped"]) is True
    assert np.isfinite(ca_row["did_top2_point"])
    a_row = rk_m.query("metric == 'roc_auc' and object_or_contrast == 'A'").iloc[0]
    assert np.isfinite(a_row["plugin_top2_margin_ci_low"])
    assert np.isfinite(a_row["plugin_top2_margin_ci_high"])
    assert a_row["plugin_top2_margin_ci_low"] <= a_row["plugin_top2_margin_ci_high"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_bca_nonpositive_denominator_falls_back_to_nominal_limits(monkeypatch, sign):
    from estiscore import norm, summarize_interval

    boot = np.linspace(0.0, 0.99, 50_000)
    jackknife = np.r_[-sign, np.zeros(99)]
    delta = jackknife.mean() - jackknife
    acceleration = (delta**3).sum() / (6 * (delta**2).sum()**1.5)
    z0 = sign * norm.ppf(1 - 0.5 / len(boot))
    denominators = 1 - acceleration * (z0 + norm.ppf([0.025, 0.975]))
    assert denominators.min() < 0 < denominators.max()

    # The invalid tail skips the CDF. The other tail crosses the nominal fallback,
    # so the interval must revert to the two ordinary percentile endpoints.
    calls = []
    cdf = norm.cdf
    def counted_cdf(z):
        calls.append(z)
        return cdf(z)
    monkeypatch.setattr(norm, "cdf", counted_cdf)
    _, _, lo, hi, _ = summarize_interval(np.r_[sign, boot], "bca_95", jackknife)
    assert len(calls) == 1
    np.testing.assert_array_equal([lo, hi], np.quantile(boot, [0.025, 0.975], method="linear"))


def test_permutation_invariant_tie_aware_ranking_and_brier_minimization():
    """Reversing the model order preserves rankings within relative and absolute tolerances of 1e-14."""
    demo_dir = ROOT / "examples"
    decl_12 = json.loads((demo_dir / "declaration.json").read_text(encoding="utf-8"))
    decl_21 = copy.deepcopy(decl_12)
    decl_21["models"] = list(reversed(decl_12["models"]))

    preds = read_table(demo_dir / "predictions.csv")
    weights, _ = generate_shared_weights(preds, decl_12["direction"], decl_12["expected_draws"], seed=20261212)
    order = read_table(demo_dir / "order.csv")

    sc_12, _, rk_12 = evaluate_full(decl_12, preds, weights, order)
    _, _, rk_21 = evaluate_full(decl_21, preds, weights, order)
    pd.testing.assert_frame_equal(rk_12, rk_21, check_exact=False, rtol=1e-14, atol=1e-14)

    # Lower Brier scores rank first.
    brier_a = rk_12.query("metric == 'brier' and object_or_contrast == 'A'").iloc[0]
    m1_b = sc_12.query("model == 'Model_1' and object == 'A' and metric == 'brier'")["point"].iloc[0]
    m2_b = sc_12.query("model == 'Model_2' and object == 'A' and metric == 'brier'")["point"].iloc[0]
    expected_brier_leader = "Model_1" if m1_b < m2_b else "Model_2"
    assert brier_a["plugin_leader"] == expected_brier_leader

    # Verify non-AUROC-only declaration still outputs rankings
    decl_brier_only = copy.deepcopy(decl_12)
    decl_brier_only["metrics"] = ["brier"]
    _, _, rk_brier = evaluate_full(decl_brier_only, preds, weights, order)
    assert not rk_brier.empty
    assert set(rk_brier["metric"]) == {"brier"}


def test_all_validation_rejection_rules_1_to_7():
    decl, recs, weights, order, _ = make_fixture()

    # Rule 1: duplicate primary key
    m2_row = recs.loc[recs["model"] == "M2"].iloc[[0]]
    with pytest.raises(ValueError, match="Rule 1"):
        evaluate(decl, pd.concat([recs, m2_row], ignore_index=True), weights, order)

    # Rule 2: conflicting labels within same participant & non-integer binary float
    recs_lbl = recs.copy()
    recs_lbl.loc[(recs_lbl["model"] == "M2") & (recs_lbl["sample_id"] == "u0_s2"), "outcome_ibd"] = 0
    with pytest.raises(ValueError, match="Rule 2"):
        evaluate(decl, recs_lbl, weights, order)
    recs_yfloat = recs.copy()
    recs_yfloat["outcome_ibd"] = recs_yfloat["outcome_ibd"].astype(float)
    recs_yfloat.loc[recs_yfloat["model"] == "M2", "outcome_ibd"] = 0.5
    with pytest.raises(ValueError, match="Rule 2"):
        evaluate(decl, recs_yfloat, weights, order)

    # Rule 3: out-of-range probability (no clipping)
    recs_oob = recs.copy()
    recs_oob.loc[recs_oob["model"] == "M2", "probability"] = 1.05
    with pytest.raises(ValueError, match="Rule 3"):
        evaluate(decl, recs_oob, weights, order)

    # Rule 4: incomplete run x specimen grid & non-integer float run_id
    recs_inc = recs.loc[~((recs["model"] == "M2") & (recs["sample_id"] == "u0_s1") & (recs["split"] == 2))].copy()
    with pytest.raises(ValueError, match="Rule 4"):
        evaluate(decl, recs_inc, weights, order)
    recs_rfloat = recs.copy()
    recs_rfloat["split"] = recs_rfloat["split"].astype(float)
    recs_rfloat.loc[(recs_rfloat["model"] == "M2") & (recs_rfloat["split"] == 1.0), "split"] = 1.5
    with pytest.raises(ValueError, match="Rule 4"):
        evaluate(decl, recs_rfloat, weights, order)

    # Rule 5: missing order, contradictory assessment_time, schema order_key/calendar loopholes, order validated under all_retained
    d5 = copy.deepcopy(decl)
    d5["eligibility"] = "first_two_retained"
    d5["assessment_time"] = "after_up_to_two_retained_collections"
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d5, recs, weights, order=None)

    d5_bad_key = copy.deepcopy(d5)
    d5_bad_key["order_key"] = "days_since_enrollment"
    with pytest.raises(ValueError, match="Rule 5"):
        validate_declaration(d5_bad_key)

    d5_bad_cal = copy.deepcopy(decl)
    d5_bad_cal["calendar_window_days"] = 30
    with pytest.raises(ValueError, match="Rule 5"):
        validate_declaration(d5_bad_cal)

    bad_order = order.copy()
    bad_order.loc[0, "retained_order"] = 99
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(decl, recs, weights, bad_order)

    # Rule 6: duplicate rule, missing semantics, and bca_95 minority class size 1 guard
    d6 = copy.deepcopy(decl)
    d6["rules"].append(copy.deepcopy(d6["rules"][-1]))
    with pytest.raises(ValueError, match="Rule 6"):
        validate_declaration(d6)
    d6_sem = copy.deepcopy(decl)
    d6_sem.pop("upstream_run_semantics")
    with pytest.raises(ValueError, match="Rule 6"):
        validate_declaration(d6_sem)

    recs_min1 = recs.loc[recs["bootstrap_cluster"].isin(["u0", "u3", "u4", "u5"])].copy()
    ord_min1 = order.loc[order["sample_id"].isin(recs_min1["sample_id"])].copy()
    w_min1, _ = generate_shared_weights(recs_min1, "Src_to_FixtureTarget", draws=10, seed=7)
    d6_bca = copy.deepcopy(decl)
    d6_bca["interval"] = "bca_95"
    d6_bca["expected_draws"] = 10
    d6_bca["min_valid_draws"] = 10
    with pytest.raises(ValueError, match="Rule 6"):
        evaluate(d6_bca, recs_min1, w_min1, ord_min1)

    # Rule 7: negative weights
    w_neg = weights.copy()
    w_neg.loc[0, "weight"] = -1
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate(decl, recs, w_neg, order)

    # Rule 7: valid two-class draws below min_valid_draws
    w_one = weights.copy()
    w_one.loc[(w_one["replicate"] == 0) & (w_one["bootstrap_cluster"].isin(["u0", "u1", "u2"])), "weight"] = 2
    w_one.loc[(w_one["replicate"] == 0) & (w_one["bootstrap_cluster"].isin(["u3", "u4", "u5"])), "weight"] = 0
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate(decl, recs, w_one, order)


def test_leading_zero_ids_within_days_k_weights_and_stratified_weights(tmp_path: Path):
    """Preserve leading-zero string IDs, align weights to within_days_k, and support arbitrary direction names."""
    decl, recs, _, order, _ = make_fixture()
    pid_map = {"u0": "0001", "u1": "1", "u2": "0003", "u3": "0004", "u4": "0005", "u5": "0006"}
    sid_map = {s: f"00{idx:03d}" for idx, s in enumerate(sorted(recs["sample_id"].unique()), start=1)}
    recs_lz = recs.copy()
    recs_lz["bootstrap_cluster"] = recs_lz["bootstrap_cluster"].map(pid_map)
    recs_lz["sample_id"] = recs_lz["sample_id"].map(sid_map)
    recs_lz["direction"] = "ExternalValidationCohortA"  # arbitrary label without '_to_'
    ord_lz = order.copy()
    ord_lz["sample_id"] = ord_lz["sample_id"].map(sid_map)
    # Push participant 0003 (u2) beyond day 30 so within_days_k drops a participant
    u2_sid = sid_map["u2_s1"]
    ord_lz.loc[ord_lz["sample_id"] == u2_sid, "days_since_enrollment"] = 90

    preds_p = tmp_path / "preds_lz.csv"
    ord_p = tmp_path / "order_lz.csv"
    w_p = tmp_path / "weights_lz.csv"
    recs_lz.to_csv(preds_p, index=False)
    ord_lz.to_csv(ord_p, index=False)
    assert set(read_table(preds_p).bootstrap_cluster) == set(pid_map.values())
    assert set(read_table(ord_p).sample_id) == set(sid_map.values())

    cmd_w = [
        sys.executable,
        str(ROOT / "generate_cluster_weights.py"),
        "--predictions",
        str(preds_p),
        "--direction",
        "ExternalValidationCohortA",
        "--order",
        str(ord_p),
        "--target",
        "FixtureTarget",
        "--eligibility",
        "within_days_k",
        "--calendar-window-days",
        "30",
        "--draws",
        "20",
        "--seed",
        "99",
        "--stratified",
        "--output",
        str(w_p),
    ]
    res_w = subprocess.run(cmd_w, check=True, capture_output=True, text=True)
    man = json.loads(res_w.stdout)
    assert man["n_participants"] == 5
    assert man["resampling_scheme"] == "class_stratified_multinomial"
    assert man["n_rejected_one_class_draws"] == 0

    decl_lz = copy.deepcopy(decl)
    decl_lz["direction"] = "ExternalValidationCohortA"
    decl_lz["eligibility"] = "within_days_k"
    decl_lz["assessment_time"] = "within_calendar_window_days"
    decl_lz["order_key"] = "days_since_enrollment"
    decl_lz["calendar_window_days"] = 30
    decl_lz["expected_draws"] = 20
    decl_lz["min_valid_draws"] = 20

    scores, _ = evaluate(decl_lz, read_table(preds_p), read_table(w_p), read_table(ord_p))
    assert int(scores["n_participants"].iloc[0]) == 5
    assert int(scores["n_specimens"].iloc[0]) == 7

    # Reject non-binary float in generate_shared_weights
    bad_y = recs_lz.copy()
    bad_y["outcome_ibd"] = 0.5
    with pytest.raises(ValueError, match="Rule 2"):
        generate_shared_weights(bad_y, "ExternalValidationCohortA", draws=10, seed=1)


def test_single_visit_cohort_exact_identity():
    decl, recs, weights, order, _ = make_fixture()
    decl["eligibility"] = "earliest_retained"
    decl["assessment_time"] = "at_first_retained_collection"
    scores, contrasts = evaluate(decl, recs, weights, order)
    assert int(scores["n_specimens"].iloc[0]) == int(scores["n_participants"].iloc[0]) == 6
    within_path = ["E_minus_A", "C_minus_E", "C_minus_A", "E_B_minus_B", "D_minus_E_B", "D_minus_B"]
    sub = contrasts.loc[contrasts["contrast"].isin(within_path)]
    assert len(sub) == 36
    assert np.allclose(sub["point"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(sub["ci_low"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(sub["ci_high"].to_numpy(), 0.0, atol=1e-15)
    assert (sub["ci_excludes_zero"] == False).all()


def test_hardened_fail_closed_cross_table_and_resample_size_checks():
    decl, recs, weights, order, _ = make_fixture()

    d_ord = copy.deepcopy(decl)
    d_ord["eligibility"] = "first_two_retained"
    d_ord["assessment_time"] = "after_up_to_two_retained_collections"
    ord_pid = order.copy()
    sid_to_pid = recs[["sample_id", "bootstrap_cluster"]].drop_duplicates().set_index("sample_id")["bootstrap_cluster"]
    ord_pid["bootstrap_cluster"] = ord_pid["sample_id"].map(sid_to_pid)
    ord_pid.loc[ord_pid["sample_id"] == "u0_s1", "bootstrap_cluster"] = "u1"
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d_ord, recs, weights, ord_pid)

    ord_float = order.copy()
    ord_float["retained_order"] = ord_float["retained_order"].astype(float)
    ord_float.loc[0, "retained_order"] = 1.5
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d_ord, recs, weights, ord_float)

    # Multi-model specimen->participant mismatch across models (Rule 5 if order supplied, Rule 7 without order)
    d_multi = copy.deepcopy(decl)
    d_multi.pop("model")
    d_multi["models"] = ["M1", "M2"]
    recs_bad_m = recs.copy()
    recs_bad_m.loc[(recs_bad_m["model"] == "M2") & (recs_bad_m["sample_id"] == "u0_s1"), "bootstrap_cluster"] = "u1"
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate_full(d_multi, recs_bad_m, weights, order)
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate_full(d_multi, recs_bad_m, weights, order=None)

    w_bad_sum = weights.copy()
    w_bad_sum.loc[(w_bad_sum["replicate"] == 0) & (w_bad_sum["bootstrap_cluster"] == "u0"), "weight"] = 5
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate(decl, recs, w_bad_sum, order)


def test_example_rejections_stop_at_last_accepted_draw():
    preds = read_table(ROOT / "examples" / "predictions.csv")
    weights, manifest = generate_shared_weights(preds, BASE_DECL["direction"], draws=200, seed=20261212)
    labels = preds.groupby("bootstrap_cluster", sort=True)["outcome_ibd"].first().to_numpy()
    rng = np.random.default_rng(20261212)
    accepted = []
    consumed = 0
    while len(accepted) < 200:
        row = rng.multinomial(6, np.full(6, 1 / 6))
        consumed += 1
        if 0 < row @ labels < 6:
            accepted.append(row)
    assert consumed == 208
    assert manifest["n_rejected_one_class_draws"] == 8
    assert consumed == manifest["accepted_valid_draws"] + manifest["n_rejected_one_class_draws"]
    np.testing.assert_array_equal(weights["weight"].to_numpy().reshape(200, 6), accepted)


def test_weights_generator_manifest_verification_and_cli(tmp_path: Path):
    decl, recs, _, order, _ = make_fixture()
    preds_p = tmp_path / "preds.csv"
    order_p = tmp_path / "order.csv"
    weights_p = tmp_path / "weights.csv"
    man_p = tmp_path / "weights_manifest.json"
    decl_p = tmp_path / "decl.json"
    out_p = tmp_path / "scores.csv"

    recs.to_csv(preds_p, index=False)
    order.to_csv(order_p, index=False)

    cmd_w = [
        sys.executable,
        str(ROOT / "generate_cluster_weights.py"),
        "--predictions",
        str(preds_p),
        "--direction",
        "Src_to_FixtureTarget",
        "--draws",
        "20",
        "--seed",
        "42",
        "--output",
        str(weights_p),
    ]
    r_w = subprocess.run(cmd_w, check=True, capture_output=True, text=True)
    man = json.loads(r_w.stdout)
    assert man["accepted_valid_draws"] == 20
    assert man_p.exists()

    decl["expected_draws"] = 20
    decl["min_valid_draws"] = 20
    decl_p.write_text(json.dumps(decl, indent=2), encoding="utf-8")

    # --validate-only with --weights-manifest
    cmd_v = [
        sys.executable,
        str(ROOT / "estiscore.py"),
        "--validate-only",
        "--declaration",
        str(decl_p),
        "--predictions",
        str(preds_p),
        "--weights",
        str(weights_p),
        "--weights-manifest",
        str(man_p),
        "--order",
        str(order_p),
    ]
    r_v = subprocess.run(cmd_v, check=True, capture_output=True, text=True)
    v_out = json.loads(r_v.stdout)
    assert v_out["status"] == "PASS"
    assert v_out["n_rejected_generation_draws"] == man["n_rejected_one_class_draws"]

    # Tampered SHA-256 manifest fails closed under Rule 7
    bad_man = copy.deepcopy(man)
    bad_man["sha256"] = "0" * 64
    bad_man_p = tmp_path / "bad_manifest.json"
    bad_man_p.write_text(json.dumps(bad_man, indent=2), encoding="utf-8")
    r_bad = subprocess.run(
        [
            sys.executable,
            str(ROOT / "estiscore.py"),
            "--validate-only",
            "--declaration",
            str(decl_p),
            "--predictions",
            str(preds_p),
            "--weights",
            str(weights_p),
            "--weights-manifest",
            str(bad_man_p),
            "--order",
            str(order_p),
        ],
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode != 0
    assert "Rule 7" in r_bad.stderr

    # Full scoring via CLI with manifest tracking
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "estiscore.py"),
            "--declaration",
            str(decl_p),
            "--predictions",
            str(preds_p),
            "--weights",
            str(weights_p),
            "--weights-manifest",
            str(man_p),
            "--order",
            str(order_p),
            "--output",
            str(out_p),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out_p.exists()
    out_df = pd.read_csv(out_p)
    assert int(out_df["n_rejected_generation_draws"].iloc[0]) == man["n_rejected_one_class_draws"]
    assert (tmp_path / "scores_contrasts.csv").exists()


def test_dense_weights_grid_and_tie_tolerance_ranking_consistency():
    """Reject missing (replicate, bootstrap_cluster) weight cells and align top-1/top-2 ordering to NEAR_ZERO_TOL."""
    decl, recs, weights, order, _ = make_fixture()

    # Dropping one cell (even with weight=0) from dense weights grid must halt before scoring under Rule 7
    zero_rows = weights.loc[weights["weight"] == 0]
    assert not zero_rows.empty
    w_missing = weights.drop(index=zero_rows.index[0]).copy()
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate(decl, recs, w_missing, order)

    # The two leading scores straddle a rounding boundary yet differ by only 2e-13.
    from estiscore import NEAR_ZERO_TOL, _canonical_leader_sets

    models = ["Alpha", "Beta", "Gamma"]
    mat = np.array(
        [
            [0.5000000000004, 0.5000000000004],
            [0.5000000000006, 0.5000000000006],
            [0.4000000000000, 0.4000000000000],
        ],
        dtype=np.float64,
    )
    lsets = _canonical_leader_sets(mat, models)
    assert lsets[0] == frozenset({"Alpha", "Beta"})
    # Under NEAR_ZERO_TOL-aligned canonical ordering, Alpha precedes Beta alphabetically inside the tied leader set
    plug_vals = mat[:, 0]
    in_leader = sorted([i for i in range(len(models)) if models[i] in lsets[0]], key=lambda i: models[i])
    assert models[in_leader[0]] == "Alpha"
    assert models[in_leader[1]] == "Beta"
    assert abs(plug_vals[1] - plug_vals[0]) <= NEAR_ZERO_TOL


def test_weights_manifest_missing_sha256_fails_closed(tmp_path: Path):
    """Explicit --weights-manifest lacking a non-empty sha256 digest must halt before scoring under Rule 7."""
    from estiscore import _verify_weights_manifest

    w_file = tmp_path / "weights.csv"
    w_file.write_text("direction,replicate,bootstrap_cluster,weight\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Rule 7"):
        _verify_weights_manifest(w_file, {"n_rejected_one_class_draws": 0})
    with pytest.raises(ValueError, match="Rule 7"):
        _verify_weights_manifest(w_file, {"sha256": "", "n_rejected_one_class_draws": 0})


def test_bca_stratified_weights_emits_warning():
    """Evaluating bca_95 on class-stratified cluster weights must emit an explicit UserWarning."""
    import warnings

    decl, recs, _, order, _ = make_fixture()
    decl["interval"] = "bca_95"
    decl["expected_draws"] = 40
    decl["min_valid_draws"] = 40
    w_strat, _ = generate_shared_weights(
        recs, decl["direction"], draws=40, seed=20261214, stratified=True
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evaluate_full(decl, recs, w_strat, order)
    assert any(
        issubclass(w.category, UserWarning) and "class-stratified" in str(w.message)
        for w in caught
    )


def test_multimodel_rejects_specimen_participant_and_label_mismatch():
    """Multi-model evaluation must reject specimen-ID, participant-ownership, or label mismatches across models."""
    decl, recs, weights, order, _ = make_fixture()
    decl_mm = copy.deepcopy(decl)
    decl_mm.pop("model")
    decl_mm["models"] = ["M1", "M2"]

    # 1) Specimen-ID mismatch between M1 and M2 (same participants, M2 missing one repeat specimen of u0)
    recs_drop_spec = recs.loc[~((recs["model"] == "M2") & (recs["sample_id"] == "u0_s2"))].copy()
    with pytest.raises(ValueError, match="Rule 7"):
        validate_inputs(decl_mm, recs_drop_spec, weights, order=None)
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate_full(decl_mm, recs_drop_spec, weights, order=None)

    # 2) Participant-ownership mismatch between M1 and M2 (u0_s1 reassigned to u1 in M2 only)
    recs_swap_pid = recs.copy()
    recs_swap_pid.loc[(recs_swap_pid["model"] == "M2") & (recs_swap_pid["sample_id"] == "u0_s1"), "bootstrap_cluster"] = "u1"
    with pytest.raises(ValueError, match="Rule 7"):
        validate_inputs(decl_mm, recs_swap_pid, weights, order=None)
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate_full(decl_mm, recs_swap_pid, weights, order=None)

    # 3) Participant label mismatch between M1 and M2 (all u0 specimens flipped to 0 in M2 only)
    recs_flip_lbl = recs.copy()
    recs_flip_lbl.loc[(recs_flip_lbl["model"] == "M2") & (recs_flip_lbl["bootstrap_cluster"] == "u0"), "outcome_ibd"] = 0
    with pytest.raises(ValueError, match="Rule 7"):
        validate_inputs(decl_mm, recs_flip_lbl, weights, order=None)
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate_full(decl_mm, recs_flip_lbl, weights, order=None)


def test_order_roster_completeness_rejects_globally_omitted_specimen():
    """Supplying --order target roster must detect specimens omitted across all runs and all models (Rule 5)."""
    decl, recs, weights, order, _ = make_fixture()
    # Omit trailing specimen u0_s3 across all runs and all models so internal run x specimen grid
    # and contiguous 1..2 retained_order of remaining u0 specimens stay intact without roster check.
    recs_omit_tail = recs.loc[recs["sample_id"] != "u0_s3"].copy()
    with pytest.raises(ValueError, match="Rule 5"):
        validate_inputs(decl, recs_omit_tail, weights, order=order)
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(decl, recs_omit_tail, weights, order=order)


def test_native_cross_window_contrasts_and_cli(tmp_path: Path):
    """Verify native cross-window decomposition API and --baseline-declaration CLI workflow."""
    from estiscore import evaluate_window_contrasts

    decl_all, recs, weights, order, _ = make_fixture()
    decl_first = copy.deepcopy(decl_all)
    decl_first["eligibility"] = "earliest_retained"
    decl_first["assessment_time"] = "at_first_retained_collection"

    win_df = evaluate_window_contrasts(decl_all, decl_first, recs, weights, order)
    sub_auc = win_df.query("path == 'run_averaged' and metric == 'roc_auc'").set_index("contrast")
    tot = sub_auc.loc["C_window_minus_C_baseline", "point"]
    fup = sub_auc.loc["E_window_minus_E_baseline", "point"]
    avg = sub_auc.loc["C_window_minus_E_window", "point"]
    base_avg = sub_auc.loc["C_baseline_minus_E_baseline", "point"]
    assert abs(base_avg) <= 1e-15
    assert abs(tot - (fup + avg)) <= 1e-15

    # Missing order table or participant-set mismatch must fail closed
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate_window_contrasts(decl_all, decl_first, recs, weights, order=None)

    ord_drop = order.copy()
    ord_drop.loc[ord_drop["sample_id"] == "u2_s1", "days_since_enrollment"] = 90
    decl_30d = copy.deepcopy(decl_all)
    decl_30d["eligibility"] = "within_days_k"
    decl_30d["assessment_time"] = "within_calendar_window_days"
    decl_30d["order_key"] = "days_since_enrollment"
    decl_30d["calendar_window_days"] = 30
    with pytest.raises(ValueError, match="Rule 7"):
        evaluate_window_contrasts(decl_all, decl_30d, recs, weights, ord_drop)

    # End-to-end CLI execution with --baseline-declaration and --window-contrasts-output
    preds_p = tmp_path / "preds.csv"
    weights_p = tmp_path / "weights.csv"
    order_p = tmp_path / "order.csv"
    decl_all_p = tmp_path / "decl_all.json"
    decl_first_p = tmp_path / "decl_first.json"
    out_scores_p = tmp_path / "scores" / "scores.csv"
    out_win_p = tmp_path / "windows" / "win_contrasts.csv"
    recs.to_csv(preds_p, index=False)
    weights.to_csv(weights_p, index=False)
    order.to_csv(order_p, index=False)
    decl_all_p.write_text(json.dumps(decl_all, indent=2), encoding="utf-8")
    decl_first_p.write_text(json.dumps(decl_first, indent=2), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "estiscore.py"),
            "--declaration",
            str(decl_all_p),
            "--baseline-declaration",
            str(decl_first_p),
            "--predictions",
            str(preds_p),
            "--weights",
            str(weights_p),
            "--order",
            str(order_p),
            "--output",
            str(out_scores_p),
            "--window-contrasts-output",
            str(out_win_p),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out_scores_p.exists() and out_win_p.exists()
    cli_win = pd.read_csv(out_win_p)
    pd.testing.assert_frame_equal(
        win_df[["path", "contrast", "metric", "point", "ci_low", "ci_high"]],
        cli_win[["path", "contrast", "metric", "point", "ci_low", "ci_high"]],
        check_exact=False,
        atol=1e-14,
    )


def test_cli_output_paths(tmp_path, monkeypatch, capsys):
    from estiscore import main
    from generate_cluster_weights import main as generate

    monkeypatch.chdir(tmp_path)
    data = ROOT / "examples"
    inputs = ["--predictions", str(data / "predictions.csv")]
    make = ["generate-cluster-weights", *inputs, "--direction", BASE_DECL["direction"],
            "--draws", "200", "--output", "draws/w.csv", "--manifest"]
    score = ["estiscore", *inputs, "--declaration", str(data / "declaration.json"),
             "--weights", "draws/w.csv", "--order", str(data / "order.csv"), "--output", "scores.csv"]
    monkeypatch.setattr(sys, "argv", make + ["draws/w.csv"])
    with pytest.raises(SystemExit, match="2"):
        generate()
    assert "must be distinct" in capsys.readouterr().err and not Path("draws").exists()
    monkeypatch.setattr(sys, "argv", make + ["meta/manifest.json"])
    generate()
    assert Path("meta/manifest.json").is_file()
    for args, error in [
        (["--window-contrasts-output", "windows.csv"], "requires --baseline-declaration"),
        (["--ranking-output", "scores_contrasts.csv"], "must be distinct"),
    ]:
        monkeypatch.setattr(sys, "argv", score + args)
        with pytest.raises(SystemExit, match="2"):
            main()
        assert error in capsys.readouterr().err and not Path("scores.csv").exists()
    monkeypatch.setattr(sys, "argv", score + ["--contrasts-output", "contrasts/c.csv", "--ranking-output", "ranks/r.csv"])
    main()
    assert all(Path(p).is_file() for p in ("scores.csv", "contrasts/c.csv", "ranks/r.csv"))


def test_rule5_rejects_swapped_specimen_participant_assignment():
    """Rule 5 must reject swapped sample_id -> participant_id assignments even when both ID sets match."""
    decl, recs, weights, order, _ = make_fixture()
    pid_map = recs[["sample_id", "bootstrap_cluster"]].drop_duplicates()
    swapped_order = order.merge(pid_map, on="sample_id", how="left")
    p0 = swapped_order.loc[swapped_order["sample_id"] == "u0_s1", "bootstrap_cluster"].iloc[0]
    p2 = swapped_order.loc[swapped_order["sample_id"] == "u2_s1", "bootstrap_cluster"].iloc[0]
    swapped_order.loc[swapped_order["sample_id"] == "u0_s1", "bootstrap_cluster"] = p2
    swapped_order.loc[swapped_order["sample_id"] == "u2_s1", "bootstrap_cluster"] = p0
    with pytest.raises(ValueError, match="Rule 5"):
        validate_inputs(decl, recs, weights, swapped_order)


def test_cross_window_rejects_mismatched_run_semantics_or_runs():
    """Cross-window declarations must match on upstream_run_semantics and expected_runs (Rule 6)."""
    from estiscore import evaluate_window_contrasts

    decl_all, recs, weights, order, _ = make_fixture()
    decl_base = copy.deepcopy(decl_all)
    decl_base["eligibility"] = "earliest_retained"
    decl_base["assessment_time"] = "at_first_retained_collection"

    decl_bad_sem = copy.deepcopy(decl_base)
    decl_bad_sem["upstream_run_semantics"] = "source_bootstrap_fit"
    with pytest.raises(ValueError, match="Rule 6"):
        evaluate_window_contrasts(decl_all, decl_bad_sem, recs, weights, order)

    decl_bad_runs = copy.deepcopy(decl_base)
    decl_bad_runs["expected_runs"] = [1]
    with pytest.raises(ValueError, match="Rule 6"):
        evaluate_window_contrasts(decl_all, decl_bad_runs, recs, weights, order)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"endpoint": "control status"}, "endpoint"),
        ({"positive_class": "Control"}, "positive_class"),
        ({"upstream_run_semantics": "source_bootstrap_fit"}, "upstream_run_semantics"),
        ({"rules": [BASE_DECL["rules"][0]]}, "decomposition requires"),
    ],
)
def test_incompatible_windows_fail_before_cli_output(tmp_path, monkeypatch, change, error):
    from estiscore import main

    decl, recs, weights, order, _ = make_fixture()
    base = dict(decl, eligibility="earliest_retained", assessment_time="at_first_retained_collection", **change)
    args = ["estiscore"]
    for name, obj in [("declaration", decl), ("baseline-declaration", base)]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        args.extend([f"--{name}", str(path)])
    for name, frame in [("predictions", recs), ("weights", weights), ("order", order)]:
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        args.extend([f"--{name}", str(path)])
    dest = tmp_path / "out"
    args.extend(["--output", str(dest / "scores.csv")])
    for mode in (["--validate-only"], []):
        monkeypatch.setattr(sys, "argv", args + mode)
        with pytest.raises(ValueError, match=error):
            main()
        assert not dest.exists()


def test_cross_window_requires_one_complete_shared_path():
    from estiscore import evaluate_window_contrasts

    decl, recs, weights, order, _ = make_fixture()
    base = dict(decl, eligibility="earliest_retained", assessment_time="at_first_retained_collection")
    base["rules"] = [r for r in decl["rules"] if r["object"] in {"D", "E_B"}]
    result = evaluate_window_contrasts(decl, base, recs, weights, order)
    assert set(result["path"]) == {"ensemble"}
    decl["rules"] = [r for r in decl["rules"] if r["object"] in {"C", "E"}]
    with pytest.raises(ValueError, match="decomposition requires"):
        evaluate_window_contrasts(decl, base, recs, weights, order)


def test_multi_visit_baseline_window_identity_hand_verifiable():
    """Hand-verifiable multi-visit baseline window check (G(w) = C(w) - E(w)):
    1 case with scores (0.9, 0.3, 0.3) at days (0, 7, 21) vs 1 control with score 0.5 at day 0.
    At 14 d: E(14)=1/2, C(14)=1 (G(14)=+1/2).
    At 28 d: E(28)=1/3, C(28)=1/2 (G(28)=+1/6).
    Hence C(28)-C(14) = -1/2 = [E(28)-E(14) = -1/6] + [G(28)-G(14) = -1/3].
    """
    from estiscore import evaluate_window_contrasts

    recs = pd.DataFrame([
        {"direction": "SRC_to_TGT", "model": "m1", "split": 1, "sample_id": "c1", "bootstrap_cluster": "P1", "outcome_ibd": 1, "probability": 0.9},
        {"direction": "SRC_to_TGT", "model": "m1", "split": 1, "sample_id": "c2", "bootstrap_cluster": "P1", "outcome_ibd": 1, "probability": 0.3},
        {"direction": "SRC_to_TGT", "model": "m1", "split": 1, "sample_id": "c3", "bootstrap_cluster": "P1", "outcome_ibd": 1, "probability": 0.3},
        {"direction": "SRC_to_TGT", "model": "m1", "split": 1, "sample_id": "n1", "bootstrap_cluster": "P0", "outcome_ibd": 0, "probability": 0.5},
    ])
    order = pd.DataFrame([
        {"target": "TGT", "sample_id": "c1", "bootstrap_cluster": "P1", "retained_order": 1, "days_since_enrollment": 0},
        {"target": "TGT", "sample_id": "c2", "bootstrap_cluster": "P1", "retained_order": 2, "days_since_enrollment": 7},
        {"target": "TGT", "sample_id": "c3", "bootstrap_cluster": "P1", "retained_order": 3, "days_since_enrollment": 21},
        {"target": "TGT", "sample_id": "n1", "bootstrap_cluster": "P0", "retained_order": 1, "days_since_enrollment": 0},
    ])
    weights = pd.DataFrame([
        {"direction": "SRC_to_TGT", "replicate": r, "bootstrap_cluster": pid, "weight": 1}
        for r in range(10)
        for pid in ("P0", "P1")
    ])
    base_decl = {
        "schema_version": "1.0",
        "direction": "SRC_to_TGT",
        "target": "TGT",
        "model": "m1",
        "endpoint": "constant binary status",
        "positive_class": "case",
        "positive_label": 1,
        "label_policy": "constant_within_participant",
        "upstream_run_semantics": "single_fit",
        "expected_runs": [1],
        "assessment_time": "within_calendar_window_days",
        "eligibility": "within_days_k",
        "order_key": "days_since_enrollment",
        "order_basis": "days since enrollment",
        "calendar_window_days": 14,
        "metrics": ["roc_auc"],
        "ties": "half_credit_auroc_grouped_threshold_step_ap",
        "point": "complete_eligible_target",
        "draw_set": "shared_target_participant_multiplicities",
        "expected_draws": 10,
        "min_valid_draws": 10,
        "one_class": "reject_draw",
        "interval": "percentile_95",
        "rules": [
            {"object": "E", "evaluation_record": "specimen", "target_weighting": "equal_participants", "within_person": "retain_specimens", "across_runs": "average_run_metrics"},
            {"object": "C", "evaluation_record": "participant", "target_weighting": "equal_participants", "within_person": "mean_probability", "across_runs": "average_run_metrics"},
        ],
    }
    win_decl = copy.deepcopy(base_decl)
    win_decl["calendar_window_days"] = 28

    with pytest.warns(UserWarning, match="identical participant weights"):
        out = evaluate_window_contrasts(win_decl, base_decl, recs, weights, order).set_index("contrast")
    assert abs(float(out.loc["C_window_minus_C_baseline", "point"]) - (-0.5)) <= 1e-12
    assert abs(float(out.loc["E_window_minus_E_baseline", "point"]) - (-1.0 / 6.0)) <= 1e-12
    assert abs(float(out.loc["C_window_minus_E_window", "point"]) - (1.0 / 6.0)) <= 1e-12
    assert abs(float(out.loc["C_baseline_minus_E_baseline", "point"]) - 0.5) <= 1e-12
    assert abs(float(out.loc["net_averaging_C_minus_E", "point"]) - (-1.0 / 3.0)) <= 1e-12


def test_equal_visit_bca_against_grouped_ap_and_relabelling():
    from estiscore import _midp_counts, summarize_interval

    decl, recs, _, _, _ = make_fixture()
    decl.update(interval="bca_95", expected_draws=2000, min_valid_draws=2000,
                metrics=["average_precision", "ap_std_05"])
    rows = []
    for pid, group in recs.query("model == 'M2'").groupby("bootstrap_cluster"):
        rows.append(group)
        last = group.loc[group.sample_id == group.sample_id.max()]
        rows.extend(last.assign(sample_id=f"{pid}_s{i}") for i in range(group.sample_id.nunique() + 1, 8))
    recs = pd.concat(rows, ignore_index=True)
    weights, _ = generate_shared_weights(recs, decl["direction"], draws=2000, seed=17)
    specimens = recs.groupby("sample_id").agg({"probability": "mean", "outcome_ibd": "first"})
    draws = np.vstack([np.ones(6), weights.weight.to_numpy().reshape(-1, 6), 1 - np.eye(6)])
    raw = score_vectorized_draws(specimens.outcome_ibd, specimens.probability, draws.repeat(7, axis=1) / 7)
    ap = raw["average_precision"]
    assert ap[0] == pytest.approx(179 / 189)
    assert _midp_counts(ap[1:-6], ap[0]) == (614, 120)
    assert summarize_interval(ap[:-6], "bca_95", ap[-6:])[2] == pytest.approx(0.49706514903750626, abs=1e-14)
    assert _midp_counts(np.array([-1e-13, -1e-16, 0, 1e-16, 1e-13]), 0.) == (1, 3)

    scores, contrasts = evaluate(decl, recs, weights)
    cols = ["point", "ci_low", "ci_high"]
    by_rule = scores.set_index(["object", "metric"])[cols]
    assert by_rule.loc[("B", "average_precision"), "ci_low"] == pytest.approx(0.49706514903750626, abs=1e-14)
    for left, right in [("A", "E"), ("B", "E_B")]:
        np.testing.assert_array_equal(by_rule.loc[left], by_rule.loc[right])
    ids = sorted(recs.bootstrap_cluster.unique())
    rename = dict(zip(ids, ids[::-1]))
    def permute(frame):
        return frame.assign(bootstrap_cluster=frame.bootstrap_cluster.map(rename)).sample(frac=1, random_state=2)
    for ref, actual in zip((scores, contrasts), evaluate(decl, permute(recs), permute(weights))):
        np.testing.assert_allclose(ref[cols], actual[cols], rtol=0, atol=1e-14)


def test_duplicate_columns_and_mixed_probability_precision(tmp_path):
    decl, recs, weights, order, _ = make_fixture()
    decl.update(model="M1", eligibility="earliest_retained", assessment_time="at_first_retained_collection")
    path = tmp_path / "input.csv.gz"
    for col in ["probability", "outcome_ibd", "y_prob"]:
        other = (1 - recs.probability).rename(col)
        for fields in [[other, recs], [recs, other]]:
            pd.concat(fields, axis=1).to_csv(path, index=False)
            with pytest.raises(ValueError, match="Rule 1"):
                read_table(path)
    recs.loc[recs.sample_id == "u2_s1", "probability"] = np.nextafter(.3125, 1.)
    mixed = pd.concat([recs, recs.iloc[:1].assign(model="ignored", probability="")])
    for frame in (recs, mixed):
        frame.to_csv(path, index=False)
        scores, _ = evaluate(decl, read_table(path), weights, order)
        assert scores.query("object == 'A' and metric == 'roc_auc'").point.item() == pytest.approx(2/3)


def test_stratified_roster_and_each_draw(tmp_path, monkeypatch):
    from estiscore import evaluate_window_contrasts, main, sha256_file

    decl, recs, _, order, _ = make_fixture()
    decl.update(interval="bca_95", expected_draws=32, min_valid_draws=32,
                eligibility="within_days_k", assessment_time="within_calendar_window_days",
                calendar_window_days=28, order_key="days_since_enrollment")
    weights, meta = generate_shared_weights(recs, decl["direction"], draws=32, seed=17, stratified=True)
    with pytest.warns(UserWarning, match="class-stratified"):
        win = evaluate_window_contrasts(decl, dict(decl, calendar_window_days=14), recs, weights, order)
    with pytest.warns(UserWarning, match="class-stratified"):
        scores, contrasts = evaluate(decl, recs, weights, order)
    for table in [win, scores, contrasts]:
        assert table.calendar_window_days.eq(28).all() and table.n_positive_participants.eq(3).all()
    bad = weights.copy()
    bad.loc[bad.replicate == 0, "weight"] = [1, 1, 0, 1, 1, 2]
    with pytest.raises(ValueError, match="both class counts"):
        validate_inputs(decl, recs, bad, order, weights_manifest=meta)
    mask = recs.bootstrap_cluster.isin(["u0", "u4"])
    recs.loc[mask, "outcome_ibd"] = 1 - recs.loc[mask, "outcome_ibd"]
    with pytest.raises(ValueError, match="participant_labels"):
        evaluate(decl, recs, weights, order)
    args = ["estiscore", "--output", str(tmp_path / "scores.csv")]
    for name, frame in [("weights", weights), ("order", order), ("predictions", recs)]:
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        args.extend([f"--{name}", str(path)])
    meta["sha256"] = sha256_file(tmp_path / "weights.csv")
    for name, obj in [("declaration", decl), ("weights-manifest", meta)]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(obj), encoding="utf8")
        args.extend([f"--{name}", str(path)])
    for mode in (["--validate-only"], []):
        monkeypatch.setattr(sys, "argv", args + mode)
        with pytest.raises(ValueError, match="participant_labels"):
            main()
        assert not (tmp_path / "scores.csv").exists()


def test_unstratified_manifest_and_rejections(tmp_path, monkeypatch):
    from estiscore import main, sha256_file

    decl, recs, _, _, _ = make_fixture()
    weights, meta = generate_shared_weights(recs, decl["direction"], draws=5)
    validate_inputs(decl, recs, weights, weights_manifest=meta)
    with pytest.raises(ValueError, match="participant_labels"):
        evaluate(decl, recs.assign(outcome_ibd=1 - recs.outcome_ibd), weights, weights_manifest=meta)
    with pytest.raises(ValueError, match="non-negative integer"):
        evaluate(decl, recs, weights, n_rejected_generation_draws=-1)

    dest = tmp_path / "scores.csv"
    args = ["estiscore", "--output", str(dest)]
    for key, df in (("weights", weights), ("predictions", recs)):
        path = tmp_path / f"{key}.csv"
        df.to_csv(path, index=False)
        args += [f"--{key}", str(path)]
    meta["sha256"] = sha256_file(tmp_path / "weights.csv")
    dec, man = tmp_path / "decl.json", tmp_path / "manifest.json"
    dec.write_text(json.dumps(decl), encoding="utf8")
    args += ["--declaration", str(dec), "--weights-manifest", str(man)]
    missing = meta.copy()
    del missing["participant_labels_sha256"]
    invalid = [(missing, "participant_labels")]
    invalid.extend((dict(meta, n_rejected_one_class_draws=x), "non-negative integer")
                   for x in [-999, 1.5, True, "1", None])
    for bad, message in invalid:
        man.write_text(json.dumps(bad), encoding="utf8")
        for mode in (["--validate-only"], []):
            monkeypatch.setattr(sys, "argv", args + mode)
            with pytest.raises(ValueError, match=message):
                main()
            assert not dest.exists()


def test_numeric_probability_tokens_and_booleans(tmp_path):
    decl, recs, weights, order, _ = make_fixture()
    path = tmp_path / "registry.csv"
    binary = recs.probability > 0.5
    recs.assign(probability=binary).rename(columns={"probability": "y_prob"}).to_csv(path, index=False)
    for frame in (read_table(path), recs.assign(probability=binary)):
        with pytest.raises(ValueError, match="Rule 3"):
            validate_inputs(decl, frame, weights, order)
    for value in [True, np.bool_(False), "inf", "nan", ".1_0", "FALSE"]:
        mixed = recs.astype({"probability": object})
        mixed.loc[recs.model == "M2", "probability"] = value
        with pytest.raises(ValueError, match="Rule 3"):
            evaluate(decl, mixed, weights, order)
    recs.assign(probability=np.resize(["0", "1", ".25", "5e-1", "+1.0E+0"], len(recs))).to_csv(path, index=False)
    validate_inputs(decl, read_table(path), weights, order)


def test_weighting_and_scoring_share_order_checks():
    decl, recs, weights, order, _ = make_fixture()
    first = dict(decl, eligibility="earliest_retained", assessment_time="at_first_retained_collection")
    for d in (decl, first):
        def generate(roster):
            return generate_shared_weights(recs, d["direction"], draws=5, order=roster, eligibility=d["eligibility"])
        w, m = generate(order)
        validate_inputs(d, recs, w, order, weights_manifest=m)
        for rank in [1, 4]:
            bad = order.copy()
            bad.loc[bad.sample_id == "u0_s2", "retained_order"] = rank
            with pytest.raises(ValueError, match="Rule 5"):
                generate(bad)
            with pytest.raises(ValueError, match="Rule 5"):
                validate_inputs(d, recs, weights, bad)


def test_explicit_prediction_target_must_match_selected_panel():
    decl, recs, weights, order, _ = make_fixture()
    recs["target"] = decl["target"]
    other = recs.assign(direction="Src_to_Other", target="Other")
    panel = pd.concat([recs, other], ignore_index=True)
    generate_shared_weights(panel, decl["direction"], draws=5)
    validate_inputs(decl, panel, weights, order)
    panel.loc[panel.model == decl["model"], "target"] = "Other"
    with pytest.raises(ValueError, match="Prediction target"):
        validate_inputs(decl, panel, weights, order)
    with pytest.raises(ValueError, match="Prediction target"):
        generate_shared_weights(panel, decl["direction"], draws=5)


def test_raw_weight_tokens_and_boolean_columns(tmp_path):
    decl, recs, weights, order, _ = make_fixture()
    path = tmp_path / "weights.csv.gz"
    for invalid in (True, "TRUE", np.bool_(False)):
        bad = weights.assign(weight=invalid).rename(columns={"weight": "multiplicity"})
        bad.to_csv(path, index=False)
        for frame in (bad, read_table(path)):
            with pytest.raises(ValueError, match="multiplicity.*Rule 7"):
                evaluate(decl, recs, frame, order)
    for invalid in (True, np.bool_(True), "1.0000000000000001", "1_0", "", "inf", "-1e-400"):
        bad = weights.astype({"weight": object})
        bad.loc[1, "weight"] = invalid
        bad.to_csv(path, index=False)
        for frame in (bad, read_table(path)):
            with pytest.raises(ValueError, match="Rule 7"):
                validate_inputs(decl, recs, frame, order)
    weights.assign(weight="1").to_csv(path, index=False)
    with pytest.warns(UserWarning, match="identical participant weights"):
        assert validate_inputs(decl, recs, read_table(path), order)["accepted_draws"] == 5


@pytest.mark.parametrize("field,token", [
    ("run_id", " 1"), ("split", "1 "), ("run_id", "01\t"), ("split", "\u00a01e0"),
    ("replicate", " 0"), ("replicate_id", "0 "), ("replicate", "0.0\n"), ("replicate_id", "\t00"),
])
def test_numeric_identifiers_reject_padding_before_normalization(tmp_path, field, token):
    decl, recs, weights, order, _ = make_fixture()
    run = field in ("run_id", "split")
    key = "split" if run else "replicate"
    table = (recs if run else weights).astype({key: str}).rename(columns={key: field})
    row = recs.index[recs.model == decl["model"]][0] if run else 0
    table.loc[row, field] = token
    path = tmp_path / "padded.csv"
    table.to_csv(path, index=False)
    loaded = read_table(path)
    assert loaded.loc[row, key] == token
    for panel in (table, loaded):
        if run:
            with pytest.raises(ValueError, match="run_id/split.*Rule 4"):
                validate_inputs(decl, panel, weights, order)
            with pytest.raises(ValueError, match="run_id/split.*Rule 4"):
                generate_shared_weights(panel, decl["direction"], draws=5)
        else:
            with pytest.raises(ValueError, match="replicate index.*Rule 7"):
                validate_inputs(decl, recs, panel, order)


def test_integral_run_tokens_and_padded_nonkeys(tmp_path):
    decl, recs, weights, order, _ = make_fixture()
    recs = recs.loc[recs.model == decl["model"]].reset_index(drop=True).astype(str)
    recs.loc[[0, 2, 4], "split"] = ["01", "1.0", "1e0"]
    recs.loc[0, ["outcome_ibd", "probability"]] = [" 1", "0.875 "]
    weights = weights.astype({"weight": str})
    weights.loc[0, "weight"] = " 2 "
    path = tmp_path / "runs.csv"
    recs.rename(columns={"split": "run_id"}).to_csv(path, index=False)
    for panel in (recs, read_table(path)):
        assert validate_inputs(decl, panel, weights, order)["accepted_draws"] == 5
        generate_shared_weights(panel, decl["direction"], draws=5)
        duplicate = pd.concat([panel, panel.iloc[:1].assign(split="1")])
        with pytest.raises(ValueError, match="Duplicate.*Rule 1"):
            validate_inputs(decl, duplicate, weights, order)


def test_replicate_canonicalization_precedes_draw_and_key_checks(tmp_path):
    decl, recs, weights, order, _ = make_fixture()
    mixed = weights.astype({"replicate": str, "weight": str})
    mixed.loc[[0, 1], "replicate"] = "00"
    mixed.loc[2, "replicate"] = "0.0"
    mixed.loc[3, "replicate"] = "0e0"
    mixed.loc[len(mixed)] = ["unrelated", "new", "other", "TRUE"]
    path = tmp_path / "mixed.csv"
    mixed.rename(columns={"replicate": "replicate_id"}).to_csv(path, index=False)
    for panel in (mixed, read_table(path)):
        summary = validate_inputs(decl, recs, panel, order)
        assert summary["expected_draws"] == summary["accepted_draws"] == 5
        with pytest.raises(ValueError, match="expected_draws"):
            validate_inputs(dict(decl, expected_draws=6), recs, panel, order)
        duplicate = pd.concat([panel, panel.iloc[:1].assign(replicate="0")])
        with pytest.raises(ValueError, match="duplicate"):
            validate_inputs(decl, recs, duplicate, order)
    for invalid in (True, np.bool_(False), "", "1e-400", "-1", "9223372036854775808", "NaN"):
        bad = mixed.copy()
        bad.loc[:5, "replicate"] = invalid
        with pytest.raises(ValueError, match="replicate index"):
            validate_inputs(decl, recs, bad, order)
    # Adjacent int64 identifiers above 2**53 must stay distinct.
    large = weights.assign(replicate=(weights.replicate + 2**53).astype(str))
    assert validate_inputs(decl, recs, large, order)["accepted_draws"] == 5


def test_generation_and_input_rejections_are_distinct():
    from estiscore import evaluate_window_contrasts
    from group_contrasts import group_contrasts

    decl, recs, weights, order, _ = make_fixture()
    decl["min_valid_draws"] = 4
    weights.loc[weights.replicate == 0, "weight"] = [2, 2, 2, 0, 0, 0]
    summary = validate_inputs(decl, recs, weights, order, n_rejected_generation_draws=3)
    assert summary["accepted_draws"] == 4
    assert summary["n_rejected_one_class_draws"] == 1
    assert summary["n_rejected_generation_draws"] == 3
    groups = group_contrasts(decl, recs, order, weights)
    assert groups.valid.eq(4).all() and groups.n_rejected_one_class_draws.eq(1).all()
    assert groups.n_rejected_generation_draws.isna().all()
    weights, meta = generate_shared_weights(recs, decl["direction"], draws=200, seed=20261212)
    decl.update(expected_draws=200, min_valid_draws=200)
    base = dict(decl, eligibility="earliest_retained", assessment_time="at_first_retained_collection")
    assert validate_inputs(decl, recs, weights, order, weights_manifest=meta)["n_rejected_generation_draws"] == 8
    for table in (*evaluate(decl, recs, weights, order, weights_manifest=meta),
                  evaluate_window_contrasts(decl, base, recs, weights, order, weights_manifest=meta)):
        assert table.n_rejected_generation_draws.eq(8).all()
        assert (table.accepted_draws + table.n_rejected_one_class_draws).eq(200).all()
    with pytest.raises(ValueError, match="Generation rejection count"):
        validate_inputs(decl, recs, weights, order, n_rejected_generation_draws=0, weights_manifest=meta)


def test_manifest_binds_normalized_draw_ids_and_counts():
    decl, recs, _, order, _ = make_fixture()
    weights, meta = generate_shared_weights(recs, decl["direction"], draws=5, seed=17)
    shuffled = weights.sample(frac=1, random_state=2)
    equivalent = shuffled.assign(replicate=shuffled.replicate.astype(str).str.zfill(3))
    validate_inputs(decl, recs, equivalent, order, weights_manifest=meta)
    alternative, _ = generate_shared_weights(recs, decl["direction"], draws=5, seed=18)
    for changed in (alternative, weights.assign(replicate=weights.replicate + 1)):
        with pytest.raises(ValueError, match="multiplicities_sha256"):
            evaluate(decl, recs, changed, order, weights_manifest=meta)
    without_digest = meta.copy()
    del without_digest["multiplicities_sha256"]
    validate_inputs(decl, recs, weights, order, weights_manifest=without_digest)


def test_headers_cannot_shift_or_duplicate_weight_fields(tmp_path):
    path = tmp_path / "bad_header.csv"
    for text in ("replicate,weight\n0,1,1", "replicate,weight, multiplicity \n0,1,1",
                 "replicate,replicate_id,weight\n0,0,1", "replicate, ,weight\n0,0,1"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="Rule 1"):
            read_table(path)


@pytest.mark.parametrize("field,invalid", [
    ("outcome_ibd", True), ("outcome_ibd", "1.0000000000000001"), ("outcome_ibd", "-1e-400"),
    ("split", True), ("split", "1.0000000000000001"),
    ("probability", "1.0000000000000001"), ("probability", "-1e-400"),
])
def test_selected_numeric_tokens_checked_before_rounding(tmp_path, field, invalid):
    decl, recs, weights, order, _ = make_fixture()
    recs = recs.astype({field: object})
    recs.loc[(recs.model == "M2") & (recs["split"] == 1) & (recs.sample_id == "u0_s1"), field] = invalid
    path = tmp_path / "registry.csv"
    recs.to_csv(path, index=False)
    for panel in (recs, read_table(path)):
        with pytest.raises(ValueError, match={"outcome_ibd": "Rule 2", "probability": "Rule 3", "split": "Rule 4"}[field]):
            validate_inputs(decl, panel, weights, order)
        if field == "outcome_ibd":
            with pytest.raises(ValueError, match="Rule 2"):
                generate_shared_weights(panel, decl["direction"], draws=5)


def test_visit_columns_cross_checked_before_window_selection():
    from estiscore import evaluate_window_contrasts, select_records_for_model

    decl, recs, weights, order, _ = make_fixture()
    first = dict(decl, eligibility="earliest_retained", assessment_time="at_first_retained_collection")
    day = dict(decl, eligibility="within_days_k", assessment_time="within_calendar_window_days",
               order_key="days_since_enrollment", calendar_window_days=0)
    def generate(d, roster):
        return generate_shared_weights(
            recs, d["direction"], draws=5, order=roster, eligibility=d["eligibility"],
            order_key=d["order_key"], calendar_window_days=d.get("calendar_window_days"),
        )
    reversed_order = order.copy()
    reversed_order.loc[:2, "retained_order"] = [3, 2, 1]
    with pytest.raises(ValueError, match="decreases"):
        evaluate_window_contrasts(day, first, recs, weights, reversed_order)
    invalid = [reversed_order]
    for col, value in (("days_since_enrollment", -1), ("days_since_enrollment", False),
                       ("days_since_enrollment", ""), ("retained_order", 1), ("retained_order", "3.0000000000000001")):
        bad = order.astype({col: object})
        bad.loc[2, col] = value
        invalid.append(bad)
    for d in [decl, dict(decl, order_key="days_since_enrollment"), first, day]:
        for bad in invalid + [order.drop(columns=d["order_key"])]:
            with pytest.raises(ValueError, match="Rule 5"):
                generate(d, bad)
            with pytest.raises(ValueError, match="Rule 5"):
                validate_inputs(d, recs, weights, bad)
        single = order[["target", "sample_id", d["order_key"]]]
        w, meta = generate(d, single)
        validate_inputs(d, recs, w, single, weights_manifest=meta)

    # Same-day collections follow supplied ranks, independent of CSV row order.
    tied = order.copy()
    tied.loc[1, "days_since_enrollment"] = 0
    tied = tied.iloc[::-1]
    for d, n in [(first, 6), (day, 7)]:
        w, meta = generate(d, tied)
        assert validate_inputs(d, recs, w, tied, weights_manifest=meta)["n_specimens"] == n
        kept = select_records_for_model(recs, tied, d, d["model"])
        assert "u0_s1" in set(kept.sample_id)
        assert ("u0_s2" in set(kept.sample_id)) == (d == day)


def test_out_of_window_grid_and_ownership_are_checked_before_filtering():
    decl, recs, weights, order, _ = make_fixture()
    decl.pop("model")
    decl.update(models=["M1", "M2"], eligibility="within_days_k", assessment_time="within_calendar_window_days",
                order_key="days_since_enrollment", calendar_window_days=14)
    only = recs.loc[recs.model.isin(decl["models"])].copy()
    mask = (only.model == "M2") & (only.sample_id == "u4_s2")
    incomplete = only.loc[~(mask & (only.split == 1))]
    generated, meta = generate_shared_weights(incomplete, decl["direction"], draws=5, order=order,
                                              eligibility="within_days_k", calendar_window_days=14)
    with pytest.raises(ValueError, match="Rule 4"):
        validate_inputs(decl, incomplete, generated, order, weights_manifest=meta)
    with pytest.raises(ValueError, match="omits"):
        validate_inputs(decl, only.loc[only.sample_id != "u4_s2"], weights, order)
    # Keep per-person ranks valid by swapping the two controls' late specimens.
    later = (only.model == "M2") & only.sample_id.isin(["u4_s2", "u5_s2"])
    only.loc[later, "bootstrap_cluster"] = only.loc[later, "bootstrap_cluster"].map({"u4": "u5", "u5": "u4"})
    with pytest.raises(ValueError, match="full specimen/participant"):
        validate_inputs(decl, only, weights, order)
    with pytest.raises(ValueError, match="ownership"):
        generate_shared_weights(only, decl["direction"], draws=5, order=order,
                                eligibility="within_days_k", calendar_window_days=14)


def test_identifiers_are_nonempty_unpadded_and_unambiguous():
    decl, recs, weights, order, _ = make_fixture()
    for field in ("direction", "target", "model", "endpoint", "positive_class", "order_basis"):
        with pytest.raises(ValueError, match="Rule 6"):
            validate_declaration(dict(decl, **{field: " \t"}))
    multi = {k: v for k, v in decl.items() if k != "model"}
    for bad in (" ", "M1 ", "M1\n"):
        with pytest.raises(ValueError, match="Rule 6"):
            validate_declaration(dict(multi, models=["M1", bad]))
    for field in ("direction", "model", "sample_id", "bootstrap_cluster"):
        bad = recs.assign(**{field: " "})
        with pytest.raises(ValueError, match="Rule 1"):
            generate_shared_weights(bad, " " if field == "direction" else decl["direction"], draws=5)
        with pytest.raises(ValueError, match="Rule 1"):
            validate_inputs(decl, bad, weights, order)
    for ids in ({"u0": "01", "u1": "01 "}, {"u0": 1, "u1": "1"}):
        with pytest.raises(ValueError, match="Rule 1"):
            validate_inputs(decl, recs.replace({"bootstrap_cluster": ids}), weights, order)


def test_decimal_calendar_boundary_both_windows(tmp_path, monkeypatch, capsys):
    from decimal import Decimal
    from estiscore import main, evaluate_window_contrasts
    from generate_cluster_weights import main as generate

    decl, recs, _, order, _ = make_fixture()
    early, late = "0.10000000000000001", "0.10000000000000002"
    order = order.astype({"days_since_enrollment": str})
    order.loc[order.sample_id.isin(["u2_s1", "u0_s2"]), "days_since_enrollment"] = early
    order.loc[order.sample_id == "u0_s3", "days_since_enrollment"] = late
    order.loc[order.sample_id == "u4_s2", "days_since_enrollment"] = "0.10000000000000003"
    decl.update(eligibility="within_days_k", assessment_time="within_calendar_window_days",
                order_key="days_since_enrollment", calendar_window_days="LIMIT")
    monkeypatch.chdir(tmp_path)
    recs.to_csv("pred.csv", index=False)
    order.to_csv("order.csv", index=False)
    for name, limit in [("early.json", early), ("late.json", late)]:
        Path(name).write_text(json.dumps(decl).replace('"LIMIT"', limit), encoding="utf8")
    inputs = ["--predictions", "pred.csv", "--order", "order.csv"]
    monkeypatch.setattr(sys, "argv", ["generate-cluster-weights", *inputs, "--draws", "5",
                        "--direction", decl["direction"], "--output", "weights.csv", "--manifest", "meta.json",
                        "--eligibility", "within_days_k", "--calendar-window-days", early])
    generate()
    meta = json.loads(capsys.readouterr().out, parse_float=Decimal)
    assert meta["calendar_window_days"] == Decimal(early) and meta["n_participants"] == 6
    monkeypatch.setattr(sys, "argv", ["estiscore", *inputs, "--weights", "weights.csv", "--weights-manifest",
                        "meta.json", "--declaration", "late.json", "--baseline-declaration", "early.json",
                        "--validate-only"])
    main()
    result = json.loads(capsys.readouterr().out, parse_float=Decimal)
    assert (result["baseline_n_specimens"], result["n_specimens"]) == (7, 8)
    assert (result["baseline_calendar_window_days"], result["calendar_window_days"]) == (Decimal(early), Decimal(late))
    cur, base = [dict(decl, calendar_window_days=Decimal(v)) for v in (late, early)]
    win = evaluate_window_contrasts(cur, base, recs, read_table(Path("weights.csv")), order, weights_manifest=meta)
    assert win.n_specimens_baseline.eq(7).all() and win.n_specimens_window.eq(8).all()
    for invalid in (True, Decimal("NaN"), Decimal("-1e-400")):
        with pytest.raises(ValueError, match="Rule 5"):
            validate_declaration(dict(decl, calendar_window_days=invalid))


def test_group_example_two_paths(tmp_path, monkeypatch):
    from group_contrasts import demo, group_contrasts, main

    out = tmp_path / "groups.csv"
    monkeypatch.setattr(sys, "argv", ["group_contrasts", "--demo", "--output", str(out)])
    main()
    results = pd.read_csv(out, keep_default_na=False)
    assert len(results) == 192 and (results.valid == 200).all()
    assert results.input_mode.eq("demo").all() and results.n_specimens.eq(11).all()
    assert results.n_rejected_generation_draws.eq(8).all() and results.n_rejected_one_class_draws.eq(0).all()
    assert results.calendar_window_days.eq("").all() and "rejected" not in results
    pair = results[results.minus_model == "Model_2"].set_index(["path", "term"])
    for path, expected in (("C", [1, -2, 3, -1]), ("D", [7, 0, 7, 7]), ("C_minus_D", [-6, -2, -4, -8])):
        names = ["mean_total", "median_total", "mean_minus_median", "absolute_reduction"]
        np.testing.assert_allclose(pair.loc[path].loc[names, "point_pp"], np.array(expected) * 100 / 18)
    np.testing.assert_allclose(pair.loc[("C_minus_D", "mean_minus_median"), ["lo_pp", "hi_pp"]].to_numpy(float),
                               [-62.60416666666667, 0.0])
    decl, data, order, weights, meta = demo()
    other = group_contrasts(decl, data.iloc[::-1], order.iloc[::-1], weights.iloc[::-1], meta)
    pd.testing.assert_frame_equal(results.assign(input_mode="python"), other.fillna(""))


def test_group_files_and_calendar_windows(tmp_path, monkeypatch):
    from group_contrasts import main

    base = ROOT / "examples"
    weights, _ = generate_shared_weights(read_table(base / "predictions.csv"), BASE_DECL["direction"],
                                         draws=200, seed=20261212)
    weights.to_csv(tmp_path / "w.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["group_contrasts", "--predictions", str(base / "predictions.csv"),
                        "--order", str(base / "order.csv"), "--weights", "w.csv",
                        "--declaration", "decl.json", "--output", "out.csv"])
    digests = set()
    for limit, count in [("", 10), ("14", 7), ("90", 10), ("14.00000000000000001", 7)]:
        decl = BASE_DECL
        if limit:
            decl = dict(decl, eligibility="within_days_k", assessment_time="within_calendar_window_days",
                        order_key="days_since_enrollment", calendar_window_days="LIMIT")
        Path("decl.json").write_text(json.dumps(decl).replace('"LIMIT"', limit), encoding="utf8")
        main()
        rows = pd.read_csv("out.csv", dtype={"calendar_window_days": str}, keep_default_na=False)
        assert len(rows) == 192 and rows.input_mode.eq("files").all()
        assert rows.eligibility.eq(decl["eligibility"]).all() and rows.assessment_time.eq(decl["assessment_time"]).all()
        assert rows.calendar_window_days.eq(limit).all() and rows.n_specimens.eq(count).all()
        assert rows.n_runs.eq(2).all() and rows.n_rejected_generation_draws.eq("").all()
        assert rows.declaration_sha256.nunique() == 1 and rows.declaration_sha256.str.fullmatch("[0-9a-f]{64}").all()
        digests.add(rows.declaration_sha256.iloc[0])
        if not limit:
            pair = rows[(rows.minus_model == "Model_2") & rows.term.isin(["mean_total", "median_total"])]
            np.testing.assert_allclose(pair.loc[pair.path == "C", "point_pp"], [-100 * 5 / 36] * 2)
            np.testing.assert_allclose(pair.loc[pair.path == "D", "point_pp"], [0, 0])
    assert len(digests) == 4


def test_group_example_roster_and_order():
    from group_contrasts import demo, group_contrasts

    decl, data, order, weights, meta = demo()
    short = dict(decl, eligibility="first_two_retained", assessment_time="after_up_to_two_retained_collections",
                 rules=[rule for rule in decl["rules"] if rule["object"] in ("C", "D")])
    out = group_contrasts(short, data, order, weights, meta)
    assert (out[out.term == "mean_minus_median"].point_pp == 0).all()
    with pytest.raises(ValueError, match="Rule 4"):
        group_contrasts(short, data.iloc[:-1], order, weights, meta)
    with pytest.raises(ValueError, match="retained_order"):
        group_contrasts(decl, data, order.drop(columns="retained_order"), weights, meta)
    with pytest.raises(ValueError, match="Rule 7"):
        group_contrasts(decl, data, order, weights.iloc[:-1], meta)
    with pytest.raises(ValueError, match="percentile_95"):
        group_contrasts(dict(decl, interval="bca_95"), data, order, weights, meta)
    for name in ("A", "C", "D"):
        rules = [rule for rule in decl["rules"] if rule["object"] == name]
        with pytest.raises(ValueError, match="both C and D"):
            group_contrasts(dict(decl, rules=rules), data, order, weights, meta)


def test_ranking_metric_priority():
    from group_contrasts import demo

    decl, data, order, weights, meta = demo()
    for metrics, want in [(["average_precision"], "average_precision"),
                          (["average_precision", "roc_auc"], "roc_auc")]:
        scores, _, ranks = evaluate_full(dict(decl, metrics=metrics), data, weights, order, weights_manifest=meta)
        assert set(scores.metric) == set(metrics)
        assert set(ranks.metric) == {want} and len(ranks) == 15
