"""Self-check: every data file the app reads exists and parses, and the index agrees with the raw
search output. Run:  python -m unittest app/test_data.py   (from the repo root, with app/ deps)."""
import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import data_io as D


class T(unittest.TestCase):
    def test_all_files_exist_and_nonempty(self):
        for k, p in D.FILES.items():
            self.assertTrue(p.is_file() and p.stat().st_size > 0, f"{k}: {p}")

    def test_parse(self):
        self.assertGreater(len(D.tsv("summary")), 500)
        self.assertGreater(len(D.tsv("top_hits")), 1000)
        for k in ("match_strict", "match_relaxed"):
            self.assertGreater(len(D.matches(k)), 300)
        for k in ("enrich_strict", "enrich_relaxed", "enrich_gut", "enrich_unselected"):
            self.assertGreater(D.enrichment(k)["n_cases"], 100)
        self.assertGreater(D.insulin()["n"], 0)
        with open(D.FILES["m8_cases"]) as fh:
            self.assertGreaterEqual(len(fh.readline().split("\t")), len(D.M8_COLS))

    def test_quoted_text_present(self):
        # app.py quotes RESULT.md at render time; importing every block here fails fast on drift
        t = D.result_text()
        for start in ("| Target domain", "| Control | Best bacterial hit", "| Genus | Reviewed"):
            self.assertTrue(D.block(start, t).count("|") > 8, start)

    def test_index_matches_raw(self):
        """Best bacterial TM and gate flag in the index must equal a fresh scan of the raw .m8."""
        summ = {r["query"]: r for r in D.tsv("summary")}
        want = {"P10155": "m8_cases", "P06733": "m8_cases"}
        ctrl = next(r["query"] for r in summ.values() if r["role"] == "control" and r["gate_hit"] == "1")
        want[ctrl] = "m8_controls"
        for q, key in want.items():
            best, gate = 0.0, 0
            with open(D.FILES[key]) as fh:
                for line in fh:
                    f = line.split("\t")
                    if f[0] == q and "_Bacteria" in f[10]:
                        tm, e = float(f[6]), float(f[4])
                        best = max(best, tm); gate |= tm > 0.60 and e < 1e-9
            self.assertAlmostEqual(float(summ[q]["best_bact_tm"]), best, places=6, msg=q)
            self.assertEqual(int(summ[q]["gate_hit"]), int(gate), q)

    def test_app_renders(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(D.APP / "app.py"), default_timeout=120).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])


if __name__ == "__main__":
    unittest.main()
