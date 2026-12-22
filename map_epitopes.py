#!/usr/bin/env python3
"""Locate IEDB linear epitopes inside their UniProt source sequence.

IEDB gives the peptide, not its coordinates, so each sequence is matched against the parent
antigen. Exact substring only: an inexact match would invent a position, which is the kind of
quiet fabrication this project exists to avoid. Unmatched epitopes are counted and dropped.
"""
import csv, json, re, sys, collections

# IEDB's mhc_classes and mhc_allele_names arrays are NOT parallel (178 of 451 records disagree in
# length), and an allele list may hold "human"/"mouse" where mhc_allele_resolutions is "class",
# meaning species-and-class only. So class II restriction is read off the allele NAME, never off
# mhc_classes.
HLA_II = re.compile(r"^HLA-D[PQR]")

EPI, FASTA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

seqs, acc = {}, None
for line in open(FASTA):
    if line.startswith(">"):
        acc = line.split("|")[1] if "|" in line else line[1:].split()[0]
        seqs[acc] = []
    else:
        seqs[acc].append(line.strip())
seqs = {k: "".join(v) for k, v in seqs.items()}

rows = json.load(open(EPI))
out, stat = [], collections.Counter()
for r in rows:
    stat["records"] += 1
    if r.get("e_related_object_types") and "mimotope" in r["e_related_object_types"]:
        stat["dropped: mimotope"] += 1; continue
    if r.get("structure_type") != "Linear peptide" or not r.get("linear_sequence"):
        stat["dropped: not a linear peptide"] += 1; continue
    if not (r.get("host_organism_iris") and "NCBITaxon:9606" in r["host_organism_iris"]):
        stat["dropped: non-human host response"] += 1; continue
    # IEDB records failed assays too. 68% of placements were peptides TESTED AND FOUND NEGATIVE;
    # calling those "known epitopes" inverts their meaning.
    if not any("Positive" in str(x) for x in (r.get("qualitative_measures") or [])):
        stat["dropped: no positive assay measure"] += 1; continue
    parents = [p.split(":")[-1] for p in (r.get("parent_source_antigen_iris") or [])]
    if not parents:
        stat["dropped: no parent antigen"] += 1; continue
    pep = r["linear_sequence"].upper()
    placed = False
    for p in parents:
        s = seqs.get(p)
        if not s:
            continue
        for m in re.finditer("(?=" + re.escape(pep) + ")", s):
            out.append(dict(
                accession=p, structure_id=r["structure_id"], start=m.start() + 1,
                end=m.start() + len(pep), length=len(pep),
                hla_class_ii=";".join(sorted(a for a in (r.get("mhc_allele_names") or [])
                                             if HLA_II.match(a))),
                mhc_classes_raw=";".join(r.get("mhc_classes") or []),
                n_refs=len(set(r.get("reference_ids") or [])),
                pubmed=";".join(str(x) for x in (r.get("pubmed_ids") or [])),
            ))
            placed = True
    stat["placed" if placed else "dropped: peptide not found in parent sequence"] += 1

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader(); w.writerows(out)

for k, v in stat.most_common():
    print(f"{k:50s} {v}")
print(f"\nepitope placements written: {len(out)} over {len({o['accession'] for o in out})} antigens")
n2 = sum(1 for o in out if o["hla_class_ii"])
print(f"placements with an allele-level human HLA class II restriction: {n2}")
alleles = collections.Counter(a for o in out for a in o["hla_class_ii"].split(";") if a)
print("top class II alleles:", ", ".join(f"{a} ({n})" for a, n in alleles.most_common(8)))
assert any(o["accession"] == "P10155" for o in out), "no Ro60 epitopes placed -- mapping is broken"
