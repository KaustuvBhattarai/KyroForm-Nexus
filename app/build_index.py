#!/usr/bin/env python3
"""Reduce the raw Foldseek .m8 tables to a small index the app can load instantly.

Pure filtering and sorting of existing rows: nothing is computed, scored or estimated. For every
query it keeps (a) summary counts and (b) its top bacterial hits by E-value. Run from anywhere:
    python app/build_index.py
Inputs are the same files RESULT.md's primary analysis used (cases_sp2.m8 + ctrl2_all.m8).
"""
import csv, heapq, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(__file__).resolve().parent / "data"
SRC = {"case": ROOT / "work/local/cases_sp2.m8", "control": ROOT / "work/local/ctrl2_all.m8"}
GUT = set((ROOT / "data/sets/gut_genera_prevalent.txt").read_text().split())
TOP = 15
TM_MIN, E_MAX = 0.60, 1e-9  # the pre-specified gate, as in enrich.py


def lin(lineage, prefix):
    for part in lineage.split(";"):
        if part.startswith(prefix):
            return part[len(prefix):]
    return ""


summ, top_all, top_gut = {}, {}, {}
for role, path in SRC.items():
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if "_Bacteria" not in f[10]:
                continue
            q, tm, e = f[0], float(f[6]), float(f[4])
            genus = lin(f[10], "g_")
            gut = genus in GUT
            row = (-e, tm, f[1], float(f[2]), float(f[7]), float(f[8]), lin(f[10], "s_") or f[10].split(";")[-1][2:], genus, gut)
            s = summ.setdefault(q, dict(role=role, n_bact=0, best_tm=0.0, gate=0, gate_gut=0, best_tm_gut=0.0))
            s["n_bact"] += 1
            s["best_tm"] = max(s["best_tm"], tm)
            gate = tm > TM_MIN and e < E_MAX
            s["gate"] |= gate
            if gut:
                s["gate_gut"] |= gate
                s["best_tm_gut"] = max(s["best_tm_gut"], tm)
                h = top_gut.setdefault(q, [])
                heapq.heappush(h, row)
                if len(h) > TOP:
                    heapq.heappop(h)
            h = top_all.setdefault(q, [])
            heapq.heappush(h, row)
            if len(h) > TOP:
                heapq.heappop(h)

# every query present in the m8 gets a summary row, even with zero bacterial hits
for role, path in SRC.items():
    with open(path) as fh:
        for q in {l.split("\t", 1)[0] for l in fh}:
            summ.setdefault(q, dict(role=role, n_bact=0, best_tm=0.0, gate=0, gate_gut=0, best_tm_gut=0.0))

gene = {}
with open(ROOT / "data/sets/human_reviewed.tsv") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        gene[r["Entry"]] = r["Gene Names (primary)"]

with open(OUT / "query_summary.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["query", "role", "gene", "n_bact_hits", "best_bact_tm", "gate_hit", "gut_gate_hit", "best_gut_tm"])
    for q in sorted(summ):
        s = summ[q]
        w.writerow([q, s["role"], gene.get(q, ""), s["n_bact"], s["best_tm"], int(s["gate"]), int(s["gate_gut"]), s["best_tm_gut"]])

with open(OUT / "top_hits.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["query", "target", "organism", "genus", "gut_genus", "tm", "evalue", "fident", "qcov", "tcov"])
    for q in sorted(top_all):
        seen = set()
        for ne, tm, tgt, fid, qc, tc, org, gen, gut in sorted(top_all[q] + top_gut.get(q, []), reverse=True):
            e = -ne
            acc = re.match(r"AF-(.+?)-F\d+-model", tgt).group(1)
            if (acc, e) in seen:
                continue
            seen.add((acc, e))
            w.writerow([q, acc, org, gen, int(gut), tm, e, fid, qc, tc])
print("queries:", len(summ), " with bacterial hits:", len(top_all))
