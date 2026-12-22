#!/usr/bin/env python3
"""Audit of the existing SLE case set against the H1-H5 evidence rules (read-only; changes nothing).

1. Why do some of the 155 screened accessions have no surviving positive human-host record?
2. What share of the placed 'epitopes' in epitopes_sle.tsv sit on records that only ever tested negative?
   (epitope_overlap.py computed epitope coverage from that table.)
"""
import collections, csv, json, pathlib

R = pathlib.Path(__file__).resolve().parent
S, W = R / "data/sets", R / "work/disease"
rows = json.load(open(W / "iedb_SLE_ext.json"))
by_id = {r["structure_id"]: r for r in rows}
pos = lambda r: any(m.startswith("Positive") for m in (r.get("qualitative_measures") or []))
human = lambda r: "NCBITaxon:9606" in (r.get("host_organism_iris") or [])
mim = lambda r: "mimotope" in (r.get("e_related_object_types") or [])

ant = {r["accession"] for r in csv.DictReader(open(W / "antigens_SLE.tsv"), delimiter="\t")}
cases = open(S / "autoantigens_sle_clean.txt").read().split()
recs = collections.defaultdict(list)
for r in rows:
    for p in (r.get("parent_source_antigen_iris") or []):
        recs[p.split(":", 1)[-1]].append(r)
print("The 155 screened accessions with NO surviving positive human-host SLE record:")
for c in cases:
    if c in ant:
        continue
    rs = recs.get(c, [])
    why = collections.Counter(("negative-only" if not pos(r) else "") + ("" if human(r) else " non-human-host") + (" mimotope" if mim(r) else "") for r in rs)
    print(f"  {c}: {len(rs)} SLE records -> {dict(why)}")

ep = list(csv.DictReader(open(S / "epitopes_sle.tsv"), delimiter="\t"))
sids = {int(r["structure_id"]) for r in ep}
neg = {s for s in sids if not pos(by_id[s])}
print(f"\nepitopes_sle.tsv: {len(ep)} placements over {len(sids)} distinct records; "
      f"{len(neg)} records ({len(neg)/len(sids):.0%}) carry only 'Negative' measures; "
      f"{sum(int(r['structure_id']) in neg for r in ep)} of {len(ep)} placements ({sum(int(r['structure_id']) in neg for r in ep)/len(ep):.0%})")
