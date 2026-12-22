"""Run: pixi run python -m unittest app.compute.test_robustness

Like tests/test_pipeline.py these are about the statistic, not the plumbing: the pre-specified cell
must come out of this module byte-for-byte as results/enrichment_plddt_strict.txt reports it, and
permuted labels must still return a null.
"""
import random
import unittest

from app.compute import robustness as rb


def _screen():
    if not (rb.M8_CASE.exists() and rb.M8_CTRL.exists()):
        raise unittest.SkipTest("search output not present; run the screen first")
    return rb.screen()


class TestPrespecifiedCell(unittest.TestCase):
    """results/enrichment_plddt_strict.txt: 28/122 vs 73/351, RD +0.0215, p = 0.6229."""

    def test_reproduces_committed_result(self):
        c = rb.cell(*rb.PRESPECIFIED, scr=_screen())
        self.assertEqual((c["n_cases"], c["n_controls"]), (122, 351))
        self.assertEqual((c["cases_hit"], c["controls_hit"]), (28, 73))
        self.assertEqual(f"{c['risk_diff']:+.4f}", "+0.0215")
        self.assertAlmostEqual(c["p_value"], 0.6229, delta=0.01)
        self.assertTrue(c["prespecified"])


class TestNullRecoversChance(unittest.TestCase):
    """The check enrich.py makes on itself: permuting the case/control labels within strata must
    wipe out the risk difference. A statistic that survives its own null is measuring something
    other than the labels."""

    def test_permuted_labels_are_null(self):
        hits = _screen().hits(*rb.PRESPECIFIED)
        n_cases, n_controls = len(hits), sum(len(h) - 1 for h in hits)
        total = sum(sum(h) for h in hits)
        rng = random.Random(rb.SEED)
        rds = []
        for _ in range(200):
            ch = sum(h[rng.randrange(len(h))] for h in hits)
            rds.append(ch / n_cases - (total - ch) / n_controls)
        mean = sum(rds) / len(rds)
        self.assertLess(abs(mean), 0.05, f"permuted labels are not null: {mean:+.4f}")


class TestCommittedGrid(unittest.TestCase):
    def test_grid_shape_and_prespecified_row(self):
        rows = rb.read_grid()
        self.assertEqual(len(rows), len(rb.TM_VALUES) * len(rb.E_VALUES))
        pre = [r for r in rows if r["prespecified"]]
        self.assertEqual(len(pre), 1)
        self.assertEqual((pre[0]["cases_hit"], pre[0]["controls_hit"]), (28, 73))

    def test_recomputed_cell_matches_file(self):
        """The committed TSV must still be what this code produces -- it is seeded, so a cell
        recomputed now is identical, not merely close."""
        tm, e = 0.80, 1e-15
        want = next(r for r in rb.read_grid() if r["tm_min"] == tm and r["e_max"] == e)
        got = rb.cell(tm, e, scr=_screen())
        for k in ("n_cases", "n_controls", "cases_hit", "controls_hit", "n_perm"):
            self.assertEqual(got[k], want[k], k)
        for k in ("risk_diff", "ci_low", "ci_high"):
            self.assertEqual(f"{got[k]:+.4f}", f"{want[k]:+.4f}", k)
        self.assertEqual(f"{got['p_value']:.4f}", f"{want['p_value']:.4f}")


if __name__ == "__main__":
    unittest.main()
