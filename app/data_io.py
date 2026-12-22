"""Every file the app reads, and the loaders. No try/except anywhere: a missing or malformed input
raises, and Streamlit shows the traceback in the page. Nothing here computes a statistic."""
import csv, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = pathlib.Path(__file__).resolve().parent

FILES = {
    "result_md": ROOT / "RESULT.md",
    "summary": APP / "data/query_summary.tsv",          # derived from the two .m8 below by build_index.py
    "top_hits": APP / "data/top_hits.tsv",
    "m8_cases": ROOT / "work/local/cases_sp2.m8",        # raw Foldseek output, cases
    "m8_controls": ROOT / "work/local/ctrl2_all.m8",     # raw Foldseek output, controls
    "match_strict": ROOT / "data/sets/controls_matched.tsv",
    "match_relaxed": ROOT / "data/sets/controls_matched_relaxed.tsv",
    "enrich_strict": ROOT / "results/enrichment_plddt_strict.txt",
    "enrich_relaxed": ROOT / "results/enrichment_plddt_relaxed.txt",
    "enrich_gut": ROOT / "results/enrichment_gut.txt",
    "enrich_unselected": ROOT / "results/enrichment_unselected.txt",
    "insulin_m8": ROOT / "results/insulin_sp.m8",
    "gut_genera": ROOT / "data/sets/gut_genera_prevalent.txt",
}
M8_COLS = ["query", "target", "fident", "alnlen", "evalue", "bits", "tm", "qcov", "tcov", "taxid", "lineage"]


def tsv(key):
    with open(FILES[key], newline="") as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))


def matches(key):
    """control accession -> case accession, from a matching table."""
    return {r["control"]: r["matched_to_case"] for r in tsv(key)}


def enrichment(key):
    """Parse an enrich.py output file exactly as written."""
    t = FILES[key].read_text()
    n = re.search(r"cases with a gate-level bacterial hit:\s+(\d+)/(\d+)", t)
    k = re.search(r"controls with a gate-level bacterial hit:\s+(\d+)/(\d+)", t)
    p = re.search(r"PRIMARY\s+risk difference = ([+-][\d.]+)\s+95% CI \[([+-][\d.]+), ([+-][\d.]+)\]\s+p = ([\d.]+)", t)
    s = re.search(r"SECONDARY mean best-TM diff = ([+-][\d.]+)\s+95% CI \[([+-][\d.]+), ([+-][\d.]+)\]\s+p = ([\d.]+)", t)
    assert n and k and p and s, f"{FILES[key]} does not have the expected enrich.py layout"
    return dict(case_hits=int(n[1]), n_cases=int(n[2]), ctrl_hits=int(k[1]), n_ctrl=int(k[2]),
                rd=p[1], rd_lo=p[2], rd_hi=p[3], rd_p=p[4], tm=s[1], tm_lo=s[2], tm_hi=s[3], tm_p=s[4])


def insulin():
    """Bacterial hits of insulin P01308, read straight from the raw search output."""
    rows = []
    with open(FILES["insulin_m8"]) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if "_Bacteria" in f[10]:
                rows.append((float(f[4]), float(f[6]), f[1]))
    assert rows, "no bacterial hits in insulin_sp.m8"
    by_e = min(rows)
    return dict(n=len(rows), best_e=by_e[0], best_e_tm=by_e[1], max_tm=max(r[1] for r in rows),
                gate_hits=sum(1 for e, t, _ in rows if t > 0.60 and e < 1e-9))


def result_text():
    return FILES["result_md"].read_text()


def quote(s, text=None):
    """Return s only if it occurs verbatim in RESULT.md; otherwise fail loudly."""
    assert s in (text or result_text()), f"quoted text not found in RESULT.md: {s!r}"
    return s


def block(start, text=None):
    """Verbatim run of lines from the line beginning with `start` to the next blank line."""
    lines = (text or result_text()).split("\n")
    i = next(j for j, l in enumerate(lines) if l.startswith(start))
    out = []
    while i < len(lines) and lines[i].strip():
        out.append(lines[i]); i += 1
    return "\n".join(out)
