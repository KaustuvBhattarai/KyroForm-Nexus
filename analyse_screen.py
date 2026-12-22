#!/usr/bin/env python3
"""Summarise a Foldseek-server screen: per-query censoring and bacterial hits.

The server reports no TM-score, so effect size here is E-value + query coverage + foldseek prob.
Candidates must be re-scored locally with foldseek to get TM.
"""
import json, os, sys, csv

RESDIR, OUT = sys.argv[1], sys.argv[2]
SIG = 1e-3   # a worst-ranked hit better than this means the 1000-hit cap bound -> query censored


def bacterial_taxids(report):
    """Taxon ids in the clade below Bacteria (taxon_id 2) in a depth-ordered Kraken report."""
    ids, inside, d0 = set(), False, None
    for n in report or []:
        if inside and n["depth"] <= d0:
            inside = False
        if n["taxon_id"] == "2":
            inside, d0 = True, n["depth"]
        if inside:
            ids.add(n["taxon_id"])
    return ids


rows, cand = [], []
for fn in sorted(os.listdir(RESDIR)):
    if not fn.endswith(".json"):
        continue
    acc = fn[:-5]
    d = json.load(open(os.path.join(RESDIR, fn)))
    r = d["results"][0]
    alns = (r["alignments"] or [[]])[0] or []
    bt = bacterial_taxids((r.get("taxonomyreports") or [None])[0])
    bac = [a for a in alns if str(a.get("taxId")) in bt]
    worst = max((a["eval"] for a in alns), default=float("nan"))
    best_b = min(bac, key=lambda a: a["eval"], default=None)
    rows.append(dict(
        query=acc, n_hits=len(alns), n_bact=len(bac),
        best_eval=min((a["eval"] for a in alns), default=""),
        worst_eval=worst,
        censored=int(len(alns) >= 1000 and worst < SIG),
        best_bact_target=((best_b or {}).get("target", "").split() or [""])[0],
        best_bact_tax=(best_b or {}).get("taxName", ""),
        best_bact_eval=(best_b or {}).get("eval", ""),
        best_bact_qcov=round((best_b["qEndPos"] - best_b["qStartPos"] + 1) / best_b["qLen"], 3) if best_b else "",
        best_bact_fident=(best_b or {}).get("seqId", ""),
    ))
    for a in bac:
        cand.append(dict(
            query=acc, target=a["target"].split()[0], taxid=a.get("taxId"), tax=a.get("taxName"),
            eval=a["eval"], prob=a.get("prob"), seqid=a["seqId"],
            qcov=round((a["qEndPos"] - a["qStartPos"] + 1) / a["qLen"], 3),
            qstart=a["qStartPos"], qend=a["qEndPos"],
        ))

for name, data in ((OUT + "/per_query.tsv", rows), (OUT + "/bacterial_hits.tsv", cand)):
    if not data:
        continue
    with open(name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), delimiter="\t")
        w.writeheader(); w.writerows(data)

n = len(rows)
cens = sum(r["censored"] for r in rows)
withb = sum(1 for r in rows if r["n_bact"])
print(f"queries: {n}")
print(f"censored by the 1000-hit cap (worst hit still E<{SIG:g}): {cens}  ({cens/n:.0%})" if n else "")
print(f"queries with >=1 bacterial hit: {withb}  ({withb/n:.0%})" if n else "")
print(f"bacterial hit records: {len(cand)}")
if cand:
    strong = [c for c in cand if c["eval"] < 1e-9 and c["qcov"] > 0.6]
    print(f"bacterial hits at gate-level effect size (E<1e-9, qcov>0.6): {len(strong)}"
          f" across {len({c['query'] for c in strong})} queries")
