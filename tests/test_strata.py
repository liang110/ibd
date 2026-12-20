"""Threshold, tie and aggregation checks for the cohort strata script."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_strata as strata


class StrataTests(unittest.TestCase):
    def test_thresholds_and_missing_marker(self):
        records = pd.DataFrame({
            "diagnosis": ["CD", "UC", "CD", "UC", "CD", "UC"],
            "hbi": [5, 0, 4, 5, np.nan, 5],
            "sccai": [0, 3, 3, 2, 3, np.nan],
            "fecalcal": [150, 149, np.nan, np.nan, 151, 3],
        })
        (_, f1, f0), (_, c1, c0) = strata.classify(records)
        self.assertEqual(f1.tolist(), [True, False, False, False, True, False])
        self.assertEqual(f0.tolist(), [False, True, False, False, False, True])
        self.assertEqual(c1.tolist(), [True, True, False, False, False, False])
        self.assertEqual(c0.tolist(), [False, False, True, True, False, False])

    def test_participant_pairs(self):
        frame = pd.DataFrame({
            "bootstrap_cluster": ["a", "a", "b", "c", "d", "d"],
            "outcome_ibd": [1, 1, 1, 0, 0, 0],
            "p": [.25, .75, .5, .5, .25, .5],
        })
        midpoint, means, _, _ = strata.auc_kernels(frame)
        np.testing.assert_allclose(midpoint, [[.5, .625], [.5, .75]])
        np.testing.assert_allclose(means, [[.5, 1.], [.5, 1.]])

    def test_distinct_runs_and_tied_scores(self):
        y = np.array([1, 0, 1, 0])
        p = np.array([[1., 0., 1., 0.], [.5, .5, .5, .5]])
        np.testing.assert_allclose(strata.score_A(y, p), [.75, .75, .125])

    def test_missing_prediction(self):
        base = pd.DataFrame({"sample_id": ["a", "b"], "bootstrap_cluster": ["1", "2"],
                             "outcome_ibd": [0, 1]})
        panel = pd.concat([base.assign(model="L2", split=i, probability=.5) for i in range(10)])
        with self.assertRaisesRegex(ValueError, "Incomplete grid"):
            strata.probabilities(panel.iloc[:-1], "L2", base)


if __name__ == "__main__":
    unittest.main()
