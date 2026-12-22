#!/usr/bin/env python3
"""Side check: does the 'no concentration at epitopes' null survive dropping peptides that only ever
tested NEGATIVE? epitopes_sle.tsv (the input to epitope_overlap.py) keeps them -- 71% of its records.
Runs the unmodified epitope_overlap.py on the full table (reproduction) and on a positive-only table.
"""
import csv, json, pathlib, statistics as st, subprocess, sys

R = pathlib.Path(__file__).resolve().parent
W, S, L = R / "work/disease", R / "data/sets", R / "work/local"
by_id = {r["structure_id"]: r for r in json.load(open(W / "iedb_SLE_ext.json"))}
pos = lambda sid: any(m.startswith("Positive") for m in (by_id[int(sid)].get("qualitative_measures") or []))
rows = list(csv.DictReader(open(S / "epitopes_sle.tsv"), delimiter="\t"))
keep = [r for r in rows if pos(r["structure_id"])]
with open(W / "epitopes_sle_positive.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(keep)
print(f"placements: {len(rows)} all -> {len(keep)} positive-only; antigens {len({r['accession'] for r in rows})} -> {len({r['accession'] for r in keep})}")
ln = {r["Entry"]: int(r["Length"]) for r in csv.DictReader(open(S / "sle_props.tsv"), delimiter="\t")}

for tag, epi in (("all (reproduction)", S / "epitopes_sle.tsv"), ("positive-only", W / "epitopes_sle_positive.tsv")):
    out = W / f"epitope_overlap_{'all' if tag.startswith('all') else 'positive'}.tsv"
    print(f"\n== {tag}")
    print(subprocess.run([sys.executable, "-I", str(R / "epitope_overlap.py"), str(L / "cases_sp2.m8"), str(epi),
                          str(L / "plddt_cases.tsv"), str(out)], capture_output=True, text=True, check=True).stdout.strip())
    t = list(csv.DictReader(open(out), delimiter="\t"))
    pw = [r for r in t if int(r["block"]) < 0.5 * ln[r["query"]]]
    for lab, sub in (("all pairs", t), ("powered pairs (block < 50% of protein)", pw)):
        if sub:
            print(f"  {lab:40s} n={len(sub):5d}  observed {st.mean(float(r['aln_epitope_frac']) for r in sub):.3f}"
                  f"  null {st.mean(float(r['null_mean']) for r in sub):.3f}  p<0.05: {sum(float(r['p']) < 0.05 for r in sub)}"
                  f" (expect {0.05 * len(sub):.1f})")
