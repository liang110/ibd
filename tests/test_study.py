import numpy as np
import pandas as pd
import pytest

import reproduce_figure4 as fig
from aggregation import GRID, SOURCES, control_run, evaluate, transform
from analysis import MODELS, aggregation_pairs, as_metrics, inputs, kernels
from reproduce_figure4 import SCORES, contrasts


def test_visit_and_group_decompositions():
    scores = np.array([0.5, 0.9, 0.5, 0.1, 0.9, 0.4])
    k, *_ = kernels(scores, np.array([2, 3, 1]), np.array([1, 0, 0]))
    results = as_metrics(k)
    np.testing.assert_allclose(results["control_specimens"], [[0.5, 1]])
    np.testing.assert_allclose(results["first"], [[0.5, 1]])
    raw = pd.DataFrame({"P_" + key: results[key][0] for key in SCORES})
    checks = contrasts(raw, "P")
    for name, v in checks.items():
        np.testing.assert_allclose(v, results[name][0])
    np.testing.assert_allclose(checks["control_window"] + checks["control_averaging"], checks["control"])
    np.testing.assert_allclose(checks["joint"], checks["control"] + checks["case"] + checks["interaction"])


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
    np.testing.assert_allclose(pairs.loc[0, ["reduction_pp", "draw_q025_pp", "draw_q975_pp",
                                             "narrower_draws"]].to_numpy(float), [5, -9.5, 9.5, 1])
    columns = ["source", "model", "first_auc", "control_mean_auc", "control_median_auc"]
    tables = {"S19f": pd.DataFrame(scores, columns=columns), "S19g": pairs}
    monkeypatch.setattr(fig, "table", lambda book, name: book[name])
    assert fig.check_pairs(tables) == (45, 0)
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
    with pytest.raises(ValueError, match="23 AUROCs"):
        fig.estimates(draws.iloc[:, :-1])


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
    assert len(fig.check(tables)) == 69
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
