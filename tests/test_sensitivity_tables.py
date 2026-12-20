"""Checks using aggregate study outputs and the per-seed controls only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reproduce_sensitivity_tables as panel
from summarize_study_controls import audit_records


def table(tag):
    folder = ROOT / "supplementary_tables" if (ROOT / "supplementary_tables").is_dir() else ROOT
    filename, = folder.glob("Supplementary_Table_" + tag + "_*.csv")
    return pd.read_csv(filename, keep_default_na=False, na_values=[""])


def raw_controls():
    return [pd.read_csv(ROOT/"data"/"controls"/name, keep_default_na=False, float_precision="round_trip")
            for name in ("synthetic_control_metrics.csv", "repeated_leakage_metrics.csv")]


def test_control_rules_and_spread():
    synthetic, leakage = raw_controls()
    result = audit_records(synthetic, leakage)
    pd.testing.assert_frame_equal(result, table("S9").convert_dtypes(), check_dtype=False, rtol=0, atol=1e-14)
    assert result.n_passed.tolist() == [10, 10, 8, 7, 10, 10, 10, 10]
    assert result.loc[2:4, "n_failed_AUROC_only"].tolist() == [1, 2, 0]
    assert result.loc[2:4, "n_failed_both"].tolist() == [1, 1, 0]
    assert result.loc[:4, "AUROC_sample_SD"].round(3).tolist() == [0.035, 0.050, 0.076, 0.063, 0.034]
    assert result.loc[5:6, "mean_participants_in_both_splits"].tolist() == [43, 0]


def test_rule_uses_unrounded_auc_and_rejects_missing_seeds():
    synthetic, leakage = raw_controls()
    with pytest.raises(ValueError, match="Incomplete seeds"):
        audit_records(synthetic.iloc[1:], leakage)
    x = synthetic.target_roc_auc.lt(0.7) & synthetic.target_roc_auc.round(3).eq(0.7)
    assert x.sum() == 1
    synthetic.loc[x, "acceptance_pass"] = True
    with pytest.raises(ValueError, match="pass indicator"):
        audit_records(synthetic, leakage)


def test_site_omissions():
    rows = table("S10c")
    assert len(rows) == 24
    expected = {
        ("HMP2-matched", 4): (275, 64, 13, 2, 4, 1065, 1135, "shallow_mlp_es_off", "logistic_l2"),
        ("HMP2-matched", 3): (223, 52, 10, 4, 6, 888, 990, "xgboost", "xgboost"),
        ("HMP2-full", 4): (1142, 79, 14, 2, 5, 636, 716, "xgboost", "xgboost"),
        ("HMP2-full", 3): (927, 66, 11, 6, 6, 798, 962, "xgboost", "xgboost"),
    }
    for key, frame in rows.groupby(["target", "sites_retained"]):
        assert len(frame) == 6 and set(frame.model) == set(panel.MODELS)
        r = frame.iloc[0]
        assert (r.n_specimens, r.n_cases, r.n_controls, frame.E_minus_A_pp.lt(0).sum(),
                frame.C_minus_E_pp.gt(0).sum(), r.turnover_C_vs_A_draws, r.turnover_D_vs_A_draws,
                r.leader_A, r.leader_C) == expected[key]
        assert r.n_participants == r.n_cases + r.n_controls
        assert (frame.accepted_draws == 2000).all() and (frame.one_class_draws_rejected == 0).all()
        for obj in ("A", "C", "D"):
            scores = frame[obj+"_AUROC"]
            tied = sorted(frame.loc[scores.max()-scores <= 1e-12, "model"])
            assert frame["leader_"+obj].eq(" + ".join(tied)).all()
        if key == ("HMP2-matched", 4):
            assert r.leader_D == "logistic_l2 + random_forest"
        if key == ("HMP2-matched", 3):
            assert r.leader_D == "random_forest + xgboost"
        for obj in ["C", "D"]:
            np.testing.assert_allclose(frame[f"turnover_{obj}_vs_A_draws"] / 20,
                                       frame[f"turnover_{obj}_vs_A_pct"], rtol=0, atol=1e-12)
        for a, b in panel.PAIRS[:3]:
            np.testing.assert_allclose(100*(frame[a+"_AUROC"]-frame[b+"_AUROC"]),
                                       frame[a+"_minus_"+b+"_pp"], rtol=0, atol=1e-12)


def test_site_leader_turnover_uses_tied_sets():
    import estiscore
    # Identical first maximum in both columns. Only the first column has a near tie.
    values = np.array([[0.75, 0.75], [0.75 - 5e-13, 0.75 - 2e-12], [0.5, 0.5]])
    leaders = estiscore._canonical_leader_sets(values, ["A", "B", "C"])
    assert leaders == [frozenset({"A", "B"}), frozenset({"A"})]
    assert leaders[0] != leaders[1]


def test_table4_intervals():
    rows = table("S16d")
    assert len(rows) == 50 and not rows.duplicated(["model", "contrast", "metric"]).any()
    assert (rows.accepted_draws == 2000).all() and (rows.n_participants == 105).all()
    for model, size in [("shallow_mlp_es_off", 35), ("logistic_l2", 15)]:
        part = rows[rows.model.eq(model)]
        assert len(part) == size
        assert part.groupby("contrast").metric.apply(set).map(lambda x: x == set(panel.METRICS)).all()
    for kind in ["percentile", "mid_p_BCa"]:
        lo, hi = rows[kind+"_lo"], rows[kind+"_hi"]
        assert (lo <= hi).all()
        excludes = lo.gt(1e-12) | hi.lt(-1e-12)
        assert excludes.eq(rows[kind+"_excludes_zero"]).all()
        assert excludes.sum() == 12
    assert (rows.percentile_excludes_zero == rows.mid_p_BCa_excludes_zero).all()
    assert rows.same_zero_decision.all()


def test_source_comparison_scope():
    s = table("S18b")
    assert len(s) == 375 and set(s.model) == set(panel.MODELS[:-1])
    assert not s.duplicated(["direction", "scope", "model", "metric", "object"]).any()
    for label, ref in [("unweighted", "unweighted_full"), ("matched", "matched")]:
        np.testing.assert_allclose(s.invW_pt - s[ref+"_pt"], s["invW_minus_"+label+"_pt"],
                                   rtol=0, atol=1e-12)
    c = s.loc[s.metric.eq("roc_auc") & s.object.eq("C")]
    assert len(c) == 15
    assert c.loc[c.direction.str.endswith("PRISM")].invW_minus_unweighted_pt.gt(0).all()
    assert c.loc[c.scope.eq("ESP")].invW_minus_unweighted_pt.lt(0).all()


def test_sparse_counts_reject_missing_participant():
    frame = pd.DataFrame({"direction": "test", "replicate": range(2000),
                          "bootstrap_cluster": "case", "weight": 2})
    people = pd.DataFrame({"bootstrap_cluster": ["case", "control"], "outcome_ibd": [1, 0]})
    with pytest.raises(ValueError, match="Participant mismatch"):
        panel.archived_counts(frame, "test", people)
