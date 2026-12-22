"""Pins every number the app shows about the superseded PPI dataset to DATASET_AUDIT.md.

Run:  pixi run python -m unittest app.compute.test_ppi_audit
The regeneration test reads the 20 MB table from the archived branch, so it takes a few seconds.
"""
import unittest
from app.compute import ppi_audit as A


class Artifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = A.load_rows()
        cls.s = A.summary(cls.rows)

    def test_label_counts(self):
        self.assertEqual(self.s[1]["n"], 1000)
        self.assertEqual(self.s[0]["n"], 3000)

    def test_membership_of_the_predicted_table(self):
        self.assertEqual(self.s[1]["n_in_predicted"], 1000)   # every positive
        self.assertEqual(self.s[0]["n_in_predicted"], 2141)   # 71% of the negatives

    def test_medians_and_floor(self):
        """The negatives' median is the higher of the two, and nothing scores below 0.99."""
        self.assertAlmostEqual(self.s[1]["median"], 0.9962, places=4)
        self.assertAlmostEqual(self.s[0]["median"], 0.9966, places=4)
        self.assertGreater(self.s[0]["median"], self.s[1]["median"])
        self.assertAlmostEqual(self.s["min_score"], 0.990, places=3)

    def test_negatives_above_the_positive_median(self):
        self.assertEqual(self.s["n_neg_above_pos_median"], 1153)

    def test_histogram_totals_the_scored_rows(self):
        h = A.histogram(self.rows)
        for label in (1, 0):
            self.assertEqual(sum(c for _, c in h[label]), self.s[label]["n_in_predicted"])
        self.assertEqual([lo for lo, _ in h[1]], [lo for lo, _ in h[0]])  # shared bins

    def test_sample_is_reproducible(self):
        a = A.sample_pairs(self.rows, 5, seed=7)
        self.assertEqual(a, A.sample_pairs(self.rows, 5, seed=7))
        self.assertNotEqual(a, A.sample_pairs(self.rows, 5, seed=8))
        self.assertEqual(len(a), 5)
        self.assertTrue(all(r in self.rows for r in a))

    def test_degree_baseline(self):
        """Human-protein degree alone, scored against the labels.

        DATASET_AUDIT.md publishes 0.378 / 0.622. Counting degree over all 4,000 labelled rows and
        averaging tied ranks -- the only reading that reproduces the published figure to two
        decimals -- gives 0.3793, so this pins the measured value and the 0.0013 gap is reported
        rather than tuned away. The direction and the conclusion are unaffected.
        """
        d = A.degree_baseline(self.rows)
        self.assertAlmostEqual(d["auc"], 0.379, places=3)
        self.assertAlmostEqual(d["auc"], 0.378, places=2)
        self.assertTrue(d["inverted"])
        self.assertEqual(d["separability"], max(d["auc"], 1 - d["auc"]))
        self.assertAlmostEqual(d["separability"], 1 - d["auc"], places=12)
        self.assertEqual(d["n_human"], 858)

    def test_degrees_counted_on_positive_edges_only(self):
        pos = A.human_degrees(self.rows, positives_only=True)
        self.assertEqual(sum(pos.values()), 1000)
        self.assertEqual(sum(A.human_degrees(self.rows).values()), 4000)


class Regeneration(unittest.TestCase):
    def test_committed_artifact_matches_a_fresh_build(self):
        """The data lines must equal what the archived branch produces today."""
        with open(A.ARTIFACT) as fh:
            committed = "".join(l for l in fh if not l.startswith("#"))
        self.assertEqual(committed, A.artifact_body(A.build_rows()))

    def test_positives_all_come_from_the_1000_row_shortlist(self):
        shortlist = {(r["human"], r["bacterial"]) for r in A._read_csv(A.SRC["shortlist"])}
        pos = {(r["human"], r["bacterial"]) for r in A.load_rows() if r["label"] == 1}
        self.assertEqual(len(shortlist), 1000)
        self.assertEqual(len(pos & shortlist), 1000)


if __name__ == "__main__":
    unittest.main()
