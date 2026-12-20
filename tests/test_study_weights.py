"""Synthetic checks of S10b expansion, S17 scope restriction, ties and AUROC."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_study_weights as audit


class StudyWeightsTests(unittest.TestCase):
    def setUp(self):
        self.people = pd.DataFrame({"bootstrap_cluster": ["01", "02", "03", "04"],
                                    "outcome_ibd": [1, 1, 0, 0]})
        self.matrix = pd.DataFrame([[1, 2, 0, 1], [2, 0, 1, 1], [0, 2, 2, 0]],
                                   columns=pd.Index(self.people.bootstrap_cluster),
                                   index=pd.RangeIndex(3, name="replicate"))
        self.dense = audit.long_weights("demo", self.matrix)
        self.sparse = self.dense.loc[self.dense.weight > 0].reset_index(drop=True)

    def test_sparse_expansion_and_cli(self):
        got = audit.expand_positive(self.sparse.iloc[::-1], self.matrix.columns, draws=3)
        pd.testing.assert_frame_equal(self.matrix, got)
        checked, accepted, rejected = audit.check_dense("demo", audit.long_weights("demo", got),
                                                        self.people, draws=3)
        self.assertEqual((accepted, rejected), (3, 0))
        np.testing.assert_array_equal(checked[1:], self.matrix)
        with self.assertRaisesRegex(ValueError, "Incomplete dense"):
            audit.check_dense("demo", self.sparse, self.people, draws=3)

    def test_sparse_corruption_prevents_imputation(self):
        cases = [
            (self.sparse.iloc[1:], "sum"),
            (pd.concat([self.sparse, self.sparse.iloc[:1]]), "Duplicate"),
            (self.sparse.replace({"bootstrap_cluster": {"01": "1"}}), "roster"),
            (self.sparse.replace({"replicate": {1: 9}}), "replicate IDs"),
            (self.sparse.replace({"weight": {2: 1.5}}), "positive integer"),
            (self.sparse.replace({"weight": {1: 0}}), "positive integer"),
        ]
        for rows, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                audit.expand_positive(rows, self.matrix.columns, draws=3)

    def test_subset_keeps_draw_ids_and_variable_mass(self):
        subset = self.people.iloc[[0, 2, 3]]
        weights, dropped, n1, n0 = audit.restrict_draws(self.matrix, subset)
        self.assertEqual(dropped, 1)
        np.testing.assert_array_equal(weights, [[1, 1, 1], [1, 0, 1], [2, 1, 1]])
        np.testing.assert_array_equal(n1, [1, 2])
        np.testing.assert_array_equal(n0, [1, 2])

    def test_crosswalk_rejects_label_or_id_changes(self):
        links = self.people.assign(sample_id=["001", "002", "003", "004"])
        cross = links.rename(columns={"bootstrap_cluster": "participant_id"})
        cross["subtype"] = ["CD", "UC", "Control", "Control"]
        self.assertEqual(audit.align_subtypes(links, cross)["002"], "UC")
        with self.assertRaisesRegex(ValueError, "participant or outcome"):
            audit.align_subtypes(links, cross.replace({"participant_id": {"01": "1"}}))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            audit.align_subtypes(links, cross.iloc[1:])

    def test_pairwise_d_auc_ties_and_distinct_run_means(self):
        samples = pd.DataFrame({"sample_id": ["a", "b", "c", "d", "e"],
                                "bootstrap_cluster": ["01", "01", "02", "03", "04"]})
        # Personal scores 0.5, 0.75, 0.5, 1.0. Draw 0 compares only with the last control.
        frame = pd.concat([samples.assign(probability=p) for p in
                           [[0, .5, 1, .25, 1], [.5, 1, .5, .75, 1]]])
        weights = np.vstack([np.ones(4), self.matrix])
        auc = audit.direct_d_auc(frame, samples, self.people, weights)
        np.testing.assert_array_equal(auc, [.375, 0., .25, 1.])

    def test_turnover_compares_entire_leader_set(self):
        scores = {model: {o: {"roc_auc": np.array([.8, .8, .8]) if i == 0 else np.array([.1, .1, .1])}
                          for o in ("A", "C", "D")} for i, model in enumerate(audit.MODELS)}
        scores[audit.MODELS[1]]["C"]["roc_auc"][1:] = [.8, .8 - 5e-13]
        scores[audit.MODELS[1]]["D"]["roc_auc"][1:] = [.8, .8 - 2e-12]
        c, d = audit.leader_rows(scores, {})
        self.assertEqual(c["turnover_rate"], 1)
        self.assertEqual(d["turnover_rate"], .5)
        self.assertEqual(c["within_right_instability"], 0)
        self.assertEqual(c["within_left_instability"], 1)
        self.assertEqual(next(audit.leader_rows(scores, {}, False))["turnover_rate"], 0)


if __name__ == "__main__":
    unittest.main()
