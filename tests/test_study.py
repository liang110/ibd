import numpy as np
import pandas as pd
import pytest

from aggregation import GRID, control_run, evaluate, transform
from analysis import as_metrics, inputs, kernels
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


def test_wrong_study_input_rejected(tmp_path):
    (tmp_path / "master_prediction_registry.csv.gz").write_bytes(b"wrong input")
    with pytest.raises(ValueError, match="digest"):
        inputs(tmp_path)
