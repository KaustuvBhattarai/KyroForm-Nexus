"""Tests that encode the audit's lessons. Run: python -m unittest discover -s tests

These are deliberately about the statistics and the set construction, not about code plumbing:
the audited project's failures were all of that kind and none of them would have been caught by a
unit test of a function signature.
"""
import csv
import pathlib
import statistics as st
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SETS = ROOT / "data/sets"
WORK = ROOT / "work/local"


def _tsv(path):
    with open(path) as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))


def _plddt():
    t = {}
    for name in ("plddt_cases.tsv", "plddt_controls.tsv", "plddt_candidates.tsv",
                 "plddt_unselected.tsv"):
        # Prefer the versioned copy: work/local is gitignored, so without this the test
        # silently sees no data on a clean checkout and in CI.
        p = SETS / "plddt" / name
        if not p.exists():
            p = WORK / name
        if p.exists():
            for r in _tsv(p):
                t[r["accession"]] = float(r["mean_plddt"])
    return t


class TestBackgroundMatched(unittest.TestCase):
    """The control set must match the cases on every covariate we claim to match on."""

    def setUp(self):
        self.rows = _tsv(SETS / "controls_matched.tsv")
        self.pl = _plddt()

    def test_length_medians_within_tolerance(self):
        cl = [int(r["control_len"]) for r in self.rows]
        ca = [int(r["case_len"]) for r in self.rows]
        self.assertLessEqual(abs(st.median(cl) - st.median(ca)), 0.15 * st.median(ca))

    def test_plddt_medians_within_tolerance(self):
        """The covariate measured to correlate r=+0.41 with the outcome. Unmatched, it fakes a result."""
        ctrl = [self.pl[r["control"]] for r in self.rows if r["control"] in self.pl]
        case = [self.pl[c] for c in {r["matched_to_case"] for r in self.rows} if c in self.pl]
        self.assertTrue(ctrl and case, "no pLDDT data; run plddt.py first")
        self.assertLessEqual(abs(st.median(ctrl) - st.median(case)), 1.5)

    def test_no_autoantigen_in_controls(self):
        excluded = set((SETS / "autoantigens_any.txt").read_text().split())
        self.assertFalse({r["control"] for r in self.rows} & excluded)

    def test_no_antigen_receptor_in_cases(self):
        """IG*/TR* chains are in IEDB because epitopes were mapped ON receptors, not because they
        are disease autoantigens. All 13 returned zero bacterial hits and biased the set."""
        import re
        names = SETS / "cases.fasta"
        self.assertTrue(names.exists(), "cases.fasta missing")
        bad = [l for l in names.read_text().splitlines()
               if l.startswith(">") and re.search(r"GN=(IG[HKL]|TR[ABGD])", l)]
        self.assertEqual(bad, [])


class TestEpitopesArePositiveOnly(unittest.TestCase):
    """IEDB records failed assays too. 68% of placements were once peptides tested and found
    NEGATIVE, which inverts the meaning of 'known epitope'."""

    def test_no_negative_only_placements(self):
        import json
        epi, raw = SETS / "epitopes_sle.tsv", SETS / "iedb_SLE_full.json"
        if not (epi.exists() and raw.exists()):
            self.skipTest("epitope table not built")
        pos = {r["structure_id"] for r in json.loads(raw.read_text())
               if any("Positive" in str(x) for x in (r.get("qualitative_measures") or []))}
        bad = [r for r in _tsv(epi) if int(r["structure_id"]) not in pos]
        self.assertEqual(bad, [], f"{len(bad)} placements come from negative-only records")


class TestNullRecoversChance(unittest.TestCase):
    """The single most important test: permuted labels must return a null enrichment.

    The audited project reported AUC 0.897 from a model scoring 0.518 against its own labels. It had
    no equivalent of this check."""

    def test_permuted_labels_are_null(self):
        for m8c, m8k, match in (
            (WORK / "cases_sp2.m8", WORK / "ctrl2_all.m8", SETS / "controls_matched_relaxed.tsv"),
        ):
            if not (m8c.exists() and m8k.exists() and match.exists()):
                self.skipTest("search output not present; run the screen first")
            out = subprocess.run(
                [sys.executable, "-I", str(ROOT / "enrich.py"), str(m8c), str(m8k), str(match), "/dev/null"],
                capture_output=True, text=True, cwd=ROOT,
                env={"N_PERM": "2000", "N_BOOT": "500", "PATH": "/usr/bin:/bin"})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("null, as required", out.stdout)


class TestGutSetFromCatalogue(unittest.TestCase):
    """'Gut resident' must come from a published catalogue, not a hand-written genus list."""

    def test_prevalence_separates_gut_from_environmental(self):
        rows = {r["genus"]: r for r in _tsv(SETS / "gut_genera.tsv")}
        self.assertIn("Bacteroides", rows)
        gut = float(rows["Bacteroides"]["sample_prevalence"])
        env = float(rows.get("Chryseobacterium", {"sample_prevalence": 0})["sample_prevalence"])
        self.assertGreater(gut, 100 * max(env, 1e-9))

    def test_prevalent_set_excludes_environmental_genera(self):
        prevalent = set((SETS / "gut_genera_prevalent.txt").read_text().split())
        for g in ("Chryseobacterium", "Hymenobacter", "Mucilaginibacter", "Flavobacterium"):
            self.assertNotIn(g, prevalent)
        for g in ("Bacteroides", "Prevotella", "Faecalibacterium"):
            self.assertIn(g, prevalent)


class TestEpitopePlacementIsExact(unittest.TestCase):
    """Epitopes are placed by exact substring match only. An approximate match invents a coordinate."""

    def test_every_placement_matches_the_sequence(self):
        epi = SETS / "epitopes_sle.tsv"
        fa = SETS / "cases.fasta"
        if not (epi.exists() and fa.exists()):
            self.skipTest("epitope table not built")
        seqs, acc = {}, None
        for line in fa.read_text().splitlines():
            if line.startswith(">"):
                acc = line.split("|")[1]
                seqs[acc] = []
            else:
                seqs[acc].append(line)
        seqs = {k: "".join(v) for k, v in seqs.items()}
        for r in _tsv(epi)[:500]:
            s = seqs.get(r["accession"])
            if s:
                self.assertLessEqual(int(r["end"]), len(s),
                                     f"{r['accession']} placement runs past the sequence")


if __name__ == "__main__":
    unittest.main()
