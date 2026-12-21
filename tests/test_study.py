import numpy as np
import pandas as pd
import pytest

import reproduce_figure4 as fig
from aggregation import GRID, SOURCES, control_run, evaluate, paired_resampling, transform
from analysis import MODELS, aggregation_pairs, as_metrics, calendar_windows, inputs, kernels, repeat_sampling
from group_contrasts import demo, group_contrasts, group_run
from reproduce_figure4 import SCORES, contrasts
from estiscore import summarize_interval


def test_repeat_sampling_counts_specimens_on_common_roster():
    n = np.array([2, 4, 2, 2, 1])
    days = np.array([14, 91, 0, 14, 21, 21, 15, 70, 7, 90, 0])
    cases, controls, total = repeat_sampling(n, np.array([1, 1, 1, 0, 0]), days)
    assert (cases["people"], cases["people_none"], cases["people_two_plus"]) == (2, 1, 1)
    assert (controls["people_one"], controls["people_any"]) == (1, 1)
    assert (total["specimens_14d"], total["specimens_90d"], total["added_specimens"]) == (5, 8, 3)


def test_visit_and_group_decompositions():
    scores = np.array([0.5, 0.9, 0.5, 0.1, 0.9, 0.4])
    sizes, labels = np.array([2, 3, 1]), np.array([1, 0, 0])
    k, *_ = kernels(scores, sizes, labels)
    results = as_metrics(k)
    np.testing.assert_allclose(results["control_specimens"], [[0.5, 1]])
    np.testing.assert_allclose(results["first"], [[0.5, 1]])
    raw = pd.DataFrame({"P_" + key: results[key][0] for key in SCORES})
    checks = contrasts(raw, "P")
    for name, v in checks.items():
        np.testing.assert_allclose(v, results[name][0])
    np.testing.assert_allclose(checks["control_window"] + checks["control_averaging"], checks["control"])
    np.testing.assert_allclose(checks["joint"], checks["control"] + checks["case"] + checks["interaction"])
    groups = group_run(scores, sizes, labels)
    names = dict(control="mean_total", control_window="window", control_averaging="mean_step",
                 case="case_only", window="joint_window", averaging="joint_averaging")
    for key, values in checks.items():
        np.testing.assert_allclose(groups[names.get(key, key)][0], values)
    np.testing.assert_allclose(groups["case_only"], [[0.5, 0]])


def test_group_example_paired_decomposition():
    rows = group_contrasts(*demo())
    pair = rows[rows.minus_model == "Model_2"].set_index(["path", "term"])
    terms = ["mean_total", "case_window", "case_averaging", "case_only", "interaction", "joint"]
    for path, expected in (("C", [3, -1, 1, 0, -3, 0]), ("D", [21, 0, 0, 0, 0, 21]),
                           ("C_minus_D", [-18, -1, 1, 0, -3, -21])):
        np.testing.assert_allclose(pair.loc[path].loc[terms, "point_pp"], np.array(expected) * 100 / 54)
    bounds = pair.loc[("C_minus_D", "joint"), ["lo_pp", "hi_pp"]]
    np.testing.assert_allclose(bounds.to_numpy(float), [-80, 0])


def test_aggregation_can_reverse_rank():
    case = np.array([0.5])
    controls = [np.array([0.1, 0.9, 0.9]), np.array([0.1, 0.48, 0.48, 1.0])]
    c = control_run(case, controls, "all")
    np.testing.assert_allclose(c["control_mean"], [[0, 0]])
    np.testing.assert_allclose(c["control_median"], [[0, 1]])
    np.testing.assert_allclose(c["control_specimens"], [[1 / 3, 3 / 4]])
    np.testing.assert_allclose(control_run(case, controls, 1)["mean_total"], 0)
    for scale in GRID:
        x = transform(np.array([0., 0.3, 0.5, 0.7, 1.]), *scale)
        assert all(x[1:] > x[:-1])
        mapped = control_run(case, controls, "all", scale)
        np.testing.assert_array_equal(mapped["control_specimens"], c["control_specimens"])


def test_shared_draw_weights_and_single_class():
    run = {"term": np.array([[1., 0.], [0.5, 1.]])}
    a = np.array([[1, 1], [0, 2]])
    b = np.array([[1, 1], [2, 0]])
    np.testing.assert_allclose(evaluate([run], a, b)["term"], [0.625, 0.5, 0.625])
    with pytest.raises(ValueError, match="One-class"):
        evaluate([run], a * 0, b)


def test_absolute_gaps_use_paired_draws_and_global_ranks(monkeypatch):
    changes, scores = {}, []
    for source in SOURCES:
        for i, model in enumerate(MODELS):
            first = 0.35 + i / 20
            v = i * np.array([[.02, .04, -.01], [-.01, -.02, .03]])
            changes[source, model] = v
            scores.append([source, model, first, *(first + v[:, 0])])
    pairs = aggregation_pairs(changes)
    # Three sources tie for first. For each leader, the draw reductions are +10 and -10 pp.
    np.testing.assert_array_equal(pairs.mean_rank[:4], [1, 1, 1, 4])
    np.testing.assert_allclose(pairs.mean_max_share[:3], 1 / 3)
    np.testing.assert_allclose(pairs.median_max_share[3:], 0)
    assert pairs.order_reversed.sum() == 45
    np.testing.assert_allclose(pairs.loc[0, ["reduction_pp", "draw_q025_pp", "draw_q975_pp",
                                             "narrower_draws"]].to_numpy(float), [5, -9.5, 9.5, 1])
    np.testing.assert_allclose(pairs.loc[0, ["signed_q025_pp", "signed_q975_pp"]].to_numpy(float),
                               [-28.75, 18.75])
    columns = ["source", "model", "first_auc", "control_mean_auc", "control_median_auc"]
    tables = {"S19f": pd.DataFrame(scores, columns=columns), "S19g": pairs}
    monkeypatch.setattr(fig, "table", lambda book, name: book[name])
    assert fig.check_pairs(tables) == (45, 0)
    pairs.loc[0, "order_reversed"] = 0
    with pytest.raises(AssertionError):
        fig.check_pairs(tables)
    pairs.loc[0, "order_reversed"] = 1
    pairs.loc[0, "median_rank"] = 4
    with pytest.raises(AssertionError):
        fig.check_pairs(tables)
    pairs.iloc[0] = pairs.iloc[1]
    with pytest.raises(ValueError, match="45 distinct"):
        fig.check_pairs(tables)


def test_wrong_study_input_rejected(tmp_path):
    (tmp_path / "master_prediction_registry.csv.gz").write_bytes(b"wrong input")
    with pytest.raises(ValueError, match="digest"):
        inputs(tmp_path)


@pytest.fixture
def draws():
    columns = [f"{panel}_{key}" for panel in fig.PANELS for key in SCORES]
    frame = pd.DataFrame(0.5, index=range(2001), columns=columns)
    frame.insert(0, "joint_row", frame.index)
    frame["full_L2_first"] = 0.45
    frame["full_L2_control_mean"] = 0.7
    frame["full_MLP_control_mean"] = 0.6
    # Reversing the order for MLP makes subtraction of marginal limits fail.
    frame["full_L2_control_median"] = np.r_[0.7, np.tile([0.6, 0.8], 1000)]
    frame["full_MLP_control_median"] = np.r_[0.6, np.tile([0.65, 0.45], 1000)]
    frame[fig.D_COLUMNS] = 0.5
    frame[fig.D_COLUMNS[:3]] = frame[[k.replace("_D_", "_") for k in fig.D_COLUMNS[:3]]].to_numpy()
    return frame


def test_median_contrasts_are_paired(draws):
    spec = fig.estimates(draws).set_index(["panel", "field"])
    assert len(spec) == 69
    paired = spec.loc[fig.DIFFERENCE, ["estimate", "lower", "upper"]]
    np.testing.assert_allclose(paired.loc["median_total"], [15, 0, 40], atol=1e-12)
    np.testing.assert_allclose(paired.loc["median_step"], [10, -5, 35], atol=1e-12)
    np.testing.assert_allclose(paired.loc["mean_minus_median"], [0, -25, 15], atol=1e-12)
    assert spec.loc[("full_L2", "control_median"), "units"] == "AUROC x 100"
    assert spec.loc[(fig.DIFFERENCE, "control_median"), "units"] == "pp"
    with pytest.raises(ValueError, match="29 AUROCs"):
        fig.estimates(draws.iloc[:, :-1])


def test_reselection_changes_between_draws():
    changes = {(s, m): np.zeros((2, 4)) for s in SOURCES for m in MODELS}
    first, second, _ = SOURCES
    for s, v in ((first, [0., 1., 0., 1.]), (second, [0., 0., 1., 1.])):
        changes[s, MODELS[0]][0] = v
        changes[s, MODELS[-1]][0] = -np.array(v)
    top = {}
    pairs = aggregation_pairs(changes, top)
    assert top["mean"] == [f"{first}/L2/MLP", f"{second}/L2/MLP", f"{first}/L2/MLP|{second}/L2/MLP"]
    assert all(len(set(names.split("|"))) == 45 for names in top["median"])
    assert (top["top5_overlap"] >= 5).all()
    np.testing.assert_allclose(sorted(pairs.mean_max_share)[-2:], [0.5, 0.5])
    np.testing.assert_allclose(pairs.median_max_share, 1 / 45)
    assert not pairs.order_reversed.any()


def test_direct_stratified_pair_and_public_cohort_check(draws, monkeypatch):
    draws.loc[1:, "full_L2_control_median"] = np.tile([0.4, 0.9], 1000)
    draws.loc[1:, "full_MLP_control_median"] = np.tile([0.65, 0.45], 1000)
    matrices = np.array([[[0.15, 0.15]], [[-0.20, 0.5]]])
    cohort = np.array([[0.15] * 2001, [0.15, *np.tile([-0.2, 0.5], 1000)]])
    draws["full_L2_D_control_median"] = draws.full_L2_control_median
    draws["full_MLP_D_first"] = 0.5
    draws["full_MLP_D_control_mean"] = 0.75 - 0.5 * cohort[0]
    draws["full_MLP_D_control_median"] = draws.full_L2_control_median + 0.05 - 0.5 * cohort[1]
    paired = paired_resampling("Nielsen-full", np.stack([matrices, 0.5 * matrices]), cohort, 0.5 * cohort)
    strat = paired[(paired.design == "stratified") & (paired.path == "C")].set_index("term")
    np.testing.assert_allclose(strat.lo_pp, [15, -20, -35, -35])
    np.testing.assert_allclose(strat.hi_pp, [15, 50, 35, 0], atol=1e-12)
    pairs = pd.DataFrame([dict(source="Nielsen-full", model_a=MODELS[0], model_b=MODELS[-1],
                               reduction_pp=0, draw_q025_pp=-35, draw_q975_pp=-5, narrower_draws=0,
                               signed_q025_pp=-35, signed_q975_pp=35)])
    ensemble = pairs.copy()
    ensemble[ensemble.filter(like="_q").columns] *= 0.5
    tables = {"S10d": draws, "S19h": paired, "S19g": pairs, "S19i": ensemble}
    monkeypatch.setattr(fig, "table", lambda book, name: book[name])
    assert fig.check_resampling(tables) == 1000
    assert fig.check_resampling(tables, "D") == 1000
    fig.check_resampling(tables, "C_minus_D")
    mask = (paired.path == "C_minus_D") & (paired.design == "cohort")
    paired.loc[mask, "lo_pp"] += 1
    with pytest.raises(AssertionError, match="S19h"):
        fig.check_resampling(tables, "C_minus_D")
    ensemble.loc[0, "signed_q975_pp"] = ensemble.loc[0, "draw_q975_pp"]
    with pytest.raises(AssertionError, match="S19i"):
        fig.check_resampling(tables, "D")
    pairs.loc[0, "draw_q975_pp"] = 35
    with pytest.raises(AssertionError, match="S19g"):
        fig.check_resampling(tables)


def test_workbook_checks_metadata_and_median_source(draws, monkeypatch):
    spec = fig.estimates(draws)
    tables = {"S10d": draws, "S10e": spec}
    for name, rows in spec.groupby("source_table"):
        data = []
        for r in rows.itertuples():
            direction, model = fig.PANELS.get(r.panel, (None, "L2_minus_MLP"))
            data.append(dict(direction=direction, model=model, source="Nielsen-full", path="C",
                             term=r.source_term, point_pp=r.estimate, lo_pp=r.lower, hi_pp=r.upper))
        tables[name] = pd.DataFrame(data)
    monkeypatch.setattr(fig, "table", lambda book, name: book[name])
    s = tables["S12s"]
    s["case_reference"] = np.where(s.term.str.startswith("first_"), "first", "first_and_mean")
    tables["S12w"]["case_reference"] = "first"
    assert len(fig.check(tables)) == 69
    for name in ("S12s", "S12w"):
        original = tables[name].loc[0, "case_reference"]
        tables[name].loc[0, "case_reference"] = "mean"
        with pytest.raises(ValueError, match=f"{name} case_reference"):
            fig.check(tables)
        tables[name].loc[0, "case_reference"] = original
    for key, value in [("formula_within_panel", "first - control_mean"),
                       ("operation", "full_MLP minus full_L2"), ("units", "AUROC x 100")]:
        tables["S10e"] = spec.copy()
        tables["S10e"].loc[7, key] = value
        with pytest.raises(AssertionError, match="S10e"):
            fig.check(tables)
    tables["S10e"] = spec
    tables["S12w"].loc[11, "lo_pp"] += 0.01
    with pytest.raises(AssertionError, match="mean_minus_median vs S12w"):
        fig.check(tables)


def test_calendar_contrasts_share_the_early_roster():
    visits = np.array([2, 1, 2, 1])
    days = np.array([14, 90, 28, 0, 60, 0])
    labels = np.array([1, 1, 0, 0])
    x = np.array([[.8, .2, .9, .6, .2, .7]])
    draws = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [1, 0, 3, 0]])
    r = calendar_windows(x, visits, labels, days, draws)
    assert r["n_participants"] == 3 and r["draws"] == 3
    assert r["C_14d"] == 1 and r["C_90d"] == .5
    assert r["E_14d"] == 1 and r["E_90d"] == .5625
    assert r["window_pp"] == -43.75 and r["averaging_change_pp"] == -6.25
    with pytest.raises(ValueError, match="Missing class"):
        calendar_windows(x, visits, labels, days, np.array([[0, 2, 1, 1]]))


def test_calendar_workbook_matches_keys_and_paired_intervals():
    directions = ["NielsenESP_to_HMP2_full", "PRISM_to_HMP2_full", "NielsenHB_2014_to_HMP2_full"]
    keys = pd.DataFrame([(d, m) for d in directions for m in MODELS], columns=["direction", "model"])
    calendar = keys.assign(n_participants=118, draws=2000, C_14d=.5, E_14d=.45, C_90d=.55, E_90d=.47,
                           delta_90d_minus_14d_pp=5, ci_90d_14d_lo_pp=-10, ci_90d_14d_hi_pp=30,
                           excl_0_90d_14d=False, window_pp=2, window_lo_pp=-5, window_hi_pp=10,
                           averaging_change_pp=3, averaging_change_lo_pp=-5, averaging_change_hi_pp=20)
    joint = keys.assign(comparison="day90_vs_day14", term="joint", cases=91, controls=27, valid=2000,
                        point_pp=5, lo_pp=-10, hi_pp=30, negative=1000, zero=0, positive=1000)
    calendar.loc[1, "ci_90d_14d_hi_pp"] = joint.loc[1, "hi_pp"] = 25
    joint = joint.iloc[::-1].reset_index(drop=True)
    draws = pd.DataFrame([[.5, .45, .55, .47]] + [[.4, .4, .7, .5]] * 1000 + [[.6, .5, .5, .45]] * 1000,
                         columns=["C_14d", "E_14d", "C_90d", "E_90d"])
    draws.insert(0, "window_row", draws.index)
    fig.check_calendar(calendar, joint, draws)
    with pytest.raises(ValueError, match="18 direction/model"):
        fig.check_calendar(calendar, joint.iloc[1:], draws)
    with pytest.raises(AssertionError, match="S12k vs S12n"):
        fig.check_calendar(calendar, joint.assign(lo_pp=10), draws)
    with pytest.raises(AssertionError):
        fig.check_calendar(calendar.assign(excl_0_90d_14d=True), joint, draws)
    with pytest.raises(AssertionError, match="S12ab averaging"):
        fig.check_calendar(calendar.assign(averaging_change_lo_pp=5), joint, draws)
    # Preserve both marginal distributions but break the pairing within each draw.
    draws.loc[1:, "E_90d"] = draws.E_90d.iloc[:0:-1].to_numpy()
    with pytest.raises(AssertionError, match="S12ab window"):
        fig.check_calendar(calendar, joint, draws)


def test_joint_winner_ties_and_integrity(monkeypatch):
    pairs = pd.DataFrame({"source": ["PRISM"] * 2, "model_a": ["logistic_l2"] * 2,
                          "model_b": ["elastic_net", "linear_svm"],
                          "mean_rank": [1, 2], "median_rank": [2, 1],
                          "mean_max_share": [.75, .25], "median_max_share": [0., 1.]})
    a, b = "PRISM/L2/EN", "PRISM/L2/SVM"
    draws = pd.DataFrame({"joint_row": np.arange(1, 2001)})
    for path in ("C", "D"):
        draws[path + "_mean"] = [a, a + "|" + b] * 1000
        draws[path + "_median"] = b
    monkeypatch.setattr(fig, "table", lambda book, k: draws if k == "S19j" else pairs)
    events, _, ties = fig.winner_events(None)
    assert ties == [1000, 0, 1000, 0] and events["C_mean"][1] == {a, b}
    draws.loc[0, "D_mean"] = a + "|" + a
    with pytest.raises(ValueError, match="Invalid tie"):
        fig.winner_events(None)
    draws.loc[0, "D_mean"] = b
    with pytest.raises(AssertionError):
        fig.winner_events(None)


@pytest.mark.parametrize("columns", [("D_median",), ("D_mean", "D_median")])
def test_joint_draw_shifts_preserve_votes_but_break_pairing(columns):
    rows = ["abaa", "aaab", "abab", "abbb", "aaaa", "abcc", "abba"]
    events = {name: [{r[i]} for r in rows] for i, name in enumerate(("C_mean", "C_median", "D_mean", "D_median"))}
    fig.check_joint(events, (1, 1, 3, 2), (4, 3))
    for key in columns:
        events[key] = events[key][-1:] + events[key][:-1]
    with pytest.raises(AssertionError, match="S19j joint events"):
        fig.check_joint(events, (1, 1, 3, 2), (4, 3))


def test_workbook_flags():
    assert not fig.read_flag("False") and not fig.read_flag(False)
    assert fig.read_flag("True") and fig.read_flag(True)
    for value in (1, "0", "missing", None):
        with pytest.raises(ValueError):
            fig.read_flag(value)


def test_s10d_joint_order_and_ensemble_alignment(draws):
    draws["ESP_L2_first"] = np.linspace(.4, .6, len(draws))
    fig.estimates(draws)
    reordered = draws.copy()
    reordered.loc[[1, 2], "ESP_L2_first"] = reordered.loc[[2, 1], "ESP_L2_first"].to_numpy()
    with pytest.raises(ValueError, match="S10d draw order"):
        fig.estimates(reordered)
    draws.loc[1:, fig.D_COLUMNS] = np.roll(draws.loc[1:, fig.D_COLUMNS].to_numpy(), 1, axis=0)
    with pytest.raises(AssertionError, match="L2 must agree"):
        fig.estimates(draws)


def test_top5_respects_tied_maxima_and_frequencies():
    a, b = [{"x", "y"}, {"x"}], [{"x", "y"}, {"z"}]
    fig.check_top5(pd.Series([2, 0]), a, b, [1, 0, 1])
    with pytest.raises(ValueError, match="common maximum"):
        fig.check_top5(pd.Series([0, 2]), a, b, [1, 0, 1])
    with pytest.raises(AssertionError, match="frequencies"):
        fig.check_top5(pd.Series([2, 1]), a, b, [1, 0, 1])


def test_paired_digest_binds_all_columns_and_rows(draws):
    scores = draws.iloc[:3].copy()
    members = pd.DataFrame(dict(joint_row=[1, 2], C_mean=["a", "b"], C_median=["a", "b"],
                               D_mean=["a", "b"], D_median=["a", "b"],
                               C_top5_overlap=[1, 2], D_top5_overlap=[1, 2]))
    ref = fig.joint_digest(scores, members)
    for key in scores.columns[1:]:
        assert fig.joint_digest(scores.assign(**{key: .2}), members) != ref
    for key in members.columns[1:]:
        assert fig.joint_digest(scores, members.assign(**{key: members[key][::-1].values})) != ref
    members.iloc[:, 1:] = members.iloc[::-1, 1:].to_numpy()
    assert fig.joint_digest(scores, members) != ref
    with pytest.raises(AssertionError):
        fig.joint_digest(scores, members.iloc[::-1])


@pytest.mark.parametrize("jackknife", [None, np.array([])])
def test_bca_requires_jackknife(jackknife):
    with pytest.raises(ValueError, match="jackknife"):
        summarize_interval(np.array([.5, .4, .6]), "bca_95", jackknife)
