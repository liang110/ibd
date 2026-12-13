"""Automated pytest suite for Schema 1.1 fail-closed validator, exact-rational fixture,
prevalence-invariant AP_std(0.5), multi-model turnover, R=1 collapse, weights generator, and CLI."""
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
from score_declaration_v1_1 import (
    evaluate,
    evaluate_full,
    score_vectorized_draws,
    validate_declaration,
    validate_inputs,
)

HERE = ROOT
BASE_DECL = json.loads((HERE / "example_declaration_v1_1.json").read_text(encoding="utf-8"))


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
    return {
        "roc_auc": float(auroc),
        "average_precision": float(ap),
        "ap_minus_prevalence": float(ap_adj),
        "ap_skill_normalized": float(ap_skill),
        "ap_std_05": float(ap_std_05),
        "brier": float(brier),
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


def test_exact_rational_all_six_objects_six_metrics():
    decl, recs, weights, order, specimens = make_fixture()
    scores, contrasts = evaluate(decl, recs, weights, order)
    assert set(scores["object"]) == {"A", "B", "C", "D", "E", "E_B"}
    assert set(scores["metric"]) == {
        "roc_auc",
        "average_precision",
        "ap_minus_prevalence",
        "ap_skill_normalized",
        "ap_std_05",
        "brier",
    }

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
    assert max_err <= 2.220446049250313e-16

    for m in exact["A"]:
        eb_b = contrasts.query("contrast == 'E_B_minus_B' and metric == @m")["point"].iloc[0]
        d_eb = contrasts.query("contrast == 'D_minus_E_B' and metric == @m")["point"].iloc[0]
        d_b = contrasts.query("contrast == 'D_minus_B' and metric == @m")["point"].iloc[0]
        assert abs((eb_b + d_eb) - d_b) <= 1e-15


def test_ap_std_05_is_strictly_prevalence_invariant():
    """Reweighting positive vs negative class masses changes pi, AP, and (AP-pi)/(1-pi),
    but leaves ap_std_05 strictly invariant for an unchanged ROC curve."""
    y = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    p = np.array([0.9, 0.7, 0.4, 0.8, 0.5, 0.2], dtype=np.float64)
    # Row 0: pi=0.50; Row 1: pi=0.80 (4x positive mass); Row 2: pi=0.20 (4x negative mass)
    W = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [4.0, 4.0, 4.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 4.0, 4.0, 4.0],
        ]
    )
    res = score_vectorized_draws(y, p, W)
    # (AP-pi)/(1-pi) strictly increases with pi here because TPR > FPR and FPR > 0
    assert res["ap_skill_normalized"][1] > res["ap_skill_normalized"][0] > res["ap_skill_normalized"][2]
    # ap_std_05 is invariant to pure class-prevalence scaling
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

    # R = 1 single-fit collapse: A=B, E=E_B, C=D
    decl_r1 = copy.deepcopy(decl)
    decl_r1["model"] = "M2"
    decl_r1["upstream_run_semantics"] = "single_fit"
    decl_r1["expected_runs"] = [1]
    recs_r1 = recs.loc[recs["split"] == 1].copy()
    sc_r1, co_r1 = evaluate(decl_r1, recs_r1, weights, order)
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
    scores, _ = evaluate(decl, recs, weights, order)
    assert int(scores["n_specimens"].iloc[0]) == 8

    # Multi-model declaration with leader turnover and within-object instability baseline
    decl_m = copy.deepcopy(decl)
    decl_m.pop("model")
    decl_m["models"] = ["M1", "M2"]
    decl_m["eligibility"] = "all_retained"
    decl_m["assessment_time"] = "after_collection_of_all_retained_specimens"
    decl_m["order_key"] = "retained_order"
    decl_m.pop("calendar_window_days")
    decl_m["interval"] = "percentile_95"
    sc_m, co_m, rk_m = evaluate_full(decl_m, recs, weights, order)
    assert set(sc_m["model"]) == {"M1", "M2"}
    assert "within_object_instability_baseline" in set(rk_m["analysis_type"])
    assert "cross_object_leader_turnover" in set(rk_m["analysis_type"])
    ca_row = rk_m.query("object_or_contrast == 'C_vs_A'").iloc[0]
    assert bool(ca_row["plugin_leader_flipped"]) is True


def test_all_fail_closed_rejection_rules_1_to_7b():
    decl, recs, weights, order, _ = make_fixture()

    # Rule 1: duplicate primary key (direction, model, run_id, sample_id)
    m2_row = recs.loc[recs["model"] == "M2"].iloc[[0]]
    recs_dup = pd.concat([recs, m2_row], ignore_index=True)
    with pytest.raises(ValueError, match="Rule 1"):
        evaluate(decl, recs_dup, weights, order)

    # Rule 2: conflicting labels within same participant
    recs_lbl = recs.copy()
    mask = (recs_lbl["model"] == "M2") & (recs_lbl["sample_id"] == "u0_s2")
    recs_lbl.loc[mask, "outcome_ibd"] = 0
    with pytest.raises(ValueError, match="Rule 2"):
        evaluate(decl, recs_lbl, weights, order)

    # Rule 3: out-of-range probability (no silent clipping)
    recs_oob = recs.copy()
    recs_oob.loc[recs_oob["model"] == "M2", "probability"] = 1.05
    with pytest.raises(ValueError, match="Rule 3"):
        evaluate(decl, recs_oob, weights, order)

    # Rule 4: incomplete run x specimen grid
    recs_inc = recs.loc[~((recs["model"] == "M2") & (recs["sample_id"] == "u0_s1") & (recs["split"] == 2))].copy()
    with pytest.raises(ValueError, match="Rule 4"):
        evaluate(decl, recs_inc, weights, order)

    # Rule 5: missing order table for restricted eligibility & contradictory assessment_time
    d5 = copy.deepcopy(decl)
    d5["eligibility"] = "first_two_retained"
    d5["assessment_time"] = "after_up_to_two_retained_collections"
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d5, recs, weights, order=None)
    d5_bad = copy.deepcopy(decl)
    d5_bad["eligibility"] = "earliest_retained"
    with pytest.raises(ValueError, match="Rule 5"):
        validate_declaration(d5_bad)

    # Rule 6: invalid / duplicated rule object or missing upstream_run_semantics
    d6 = copy.deepcopy(decl)
    d6["rules"].append(copy.deepcopy(d6["rules"][-1]))
    with pytest.raises(ValueError, match="Rule 6"):
        validate_declaration(d6)
    d6_sem = copy.deepcopy(decl)
    d6_sem.pop("upstream_run_semantics")
    with pytest.raises(ValueError, match="Rule 6"):
        validate_declaration(d6_sem)

    # Rule 7a: negative/mismatched weights participant IDs
    w_neg = weights.copy()
    w_neg.loc[0, "weight"] = -1
    with pytest.raises(ValueError, match="Rule 7a"):
        evaluate(decl, recs, w_neg, order)

    # Rule 7b: valid two-class draws below min_valid_draws (preserve sum == U = 6 for a true multinomial one-class draw)
    w_one = weights.copy()
    w_one.loc[(w_one["replicate"] == 0) & (w_one["bootstrap_cluster"].isin(["u0", "u1", "u2"])), "weight"] = 2
    w_one.loc[(w_one["replicate"] == 0) & (w_one["bootstrap_cluster"].isin(["u3", "u4", "u5"])), "weight"] = 0
    with pytest.raises(ValueError, match="Rule 7b"):
        evaluate(decl, recs, w_one, order)


def test_single_visit_cohort_exact_identity():
    """For a single-visit cohort (n_j = 1, e.g., PRISM or earliest_retained), A=E=C and B=E_B=D across all draws."""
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
    """Verify cross-table participant linkage, integer retained_order, multi-model alignment, and resample size sum==U."""
    decl, recs, weights, order, _ = make_fixture()

    # Order table participant_id mismatch (Rule 5)
    d_ord = copy.deepcopy(decl)
    d_ord["eligibility"] = "first_two_retained"
    d_ord["assessment_time"] = "after_up_to_two_retained_collections"
    ord_pid = order.copy()
    sid_to_pid = recs[["sample_id", "bootstrap_cluster"]].drop_duplicates().set_index("sample_id")["bootstrap_cluster"]
    ord_pid["bootstrap_cluster"] = ord_pid["sample_id"].map(sid_to_pid)
    ord_pid.loc[ord_pid["sample_id"] == "u0_s1", "bootstrap_cluster"] = "u1"
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d_ord, recs, weights, ord_pid)

    # Non-integer retained_order (Rule 5)
    ord_float = order.copy()
    ord_float["retained_order"] = ord_float["retained_order"].astype(float)
    ord_float.loc[0, "retained_order"] = 1.5
    with pytest.raises(ValueError, match="Rule 5"):
        evaluate(d_ord, recs, weights, ord_float)

    # Multi-model specimen->participant mismatch across models (Rule 7a)
    d_multi = copy.deepcopy(decl)
    d_multi.pop("model")
    d_multi["models"] = ["M1", "M2"]
    recs_bad_m = recs.copy()
    recs_bad_m.loc[(recs_bad_m["model"] == "M2") & (recs_bad_m["sample_id"] == "u0_s1"), "bootstrap_cluster"] = "u1"
    with pytest.raises(ValueError, match="Rule 7a"):
        evaluate_full(d_multi, recs_bad_m, weights, order)

    # Replicate multiplicity sum != U (Rule 7a)
    w_bad_sum = weights.copy()
    w_bad_sum.loc[(w_bad_sum["replicate"] == 0) & (w_bad_sum["bootstrap_cluster"] == "u0"), "weight"] = 5
    with pytest.raises(ValueError, match="Rule 7a"):
        evaluate(decl, recs, w_bad_sum, order)


def test_weights_generator_and_cli_validate_only(tmp_path: Path):
    decl, recs, _, order, _ = make_fixture()
    preds_p = tmp_path / "preds.csv"
    order_p = tmp_path / "order.csv"
    weights_p = tmp_path / "weights.csv"
    decl_p = tmp_path / "decl.json"
    out_p = tmp_path / "scores.csv"

    recs.to_csv(preds_p, index=False)
    order.to_csv(order_p, index=False)

    # 1) Generate weights via CLI
    cmd_w = [
        sys.executable,
        str(HERE / "generate_cluster_weights.py"),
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
    assert man["n_rejected_one_class_draws"] >= 0

    decl["expected_draws"] = 20
    decl["min_valid_draws"] = 20
    decl_p.write_text(json.dumps(decl, indent=2), encoding="utf-8")

    # 2) --validate-only via CLI
    cmd_v = [
        sys.executable,
        str(HERE / "score_declaration_v1_1.py"),
        "--validate-only",
        "--declaration",
        str(decl_p),
        "--predictions",
        str(preds_p),
        "--weights",
        str(weights_p),
        "--order",
        str(order_p),
    ]
    r_v = subprocess.run(cmd_v, check=True, capture_output=True, text=True)
    v_out = json.loads(r_v.stdout)
    assert v_out["status"] == "PASS"
    assert v_out["accepted_draws"] == 20

    # 3) Full scoring via CLI (also verify sparse weights omitting zero-weight rows)
    w_df = pd.read_csv(weights_p)
    w_sparse_p = tmp_path / "weights_sparse.csv"
    w_df.loc[w_df["weight"] > 0].to_csv(w_sparse_p, index=False)
    cmd_s = [
        sys.executable,
        str(HERE / "score_declaration_v1_1.py"),
        "--declaration",
        str(decl_p),
        "--predictions",
        str(preds_p),
        "--weights",
        str(w_sparse_p),
        "--order",
        str(order_p),
        "--output",
        str(out_p),
    ]
    subprocess.run(cmd_s, check=True, capture_output=True, text=True)
    assert out_p.exists()
    assert (tmp_path / "scores_contrasts.csv").exists()
