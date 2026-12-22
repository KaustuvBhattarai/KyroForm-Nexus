#!/usr/bin/env bash
# Third positive control, specified from Szymula et al. Clin Immunol 2014;152:1-9 (PMID 24576620):
# the hyb-9.5 core epitope Ro60 371-381 lies in the Ro60 vWFA domain, "amino acids 372-489"
# (paper's Discussion). The paper's bacterial mimics are vWFA/BatA domain proteins.
# Question: does a DOMAIN-ONLY structural query retrieve bacterial vWA domains that the
# full-length Ro60 query does not? Full-length Ro60 retrieves TROVE-domain orthologs; the vWFA
# channel is a separate mimicry axis and has never been tested here.
set -euo pipefail
cd "$(dirname "$0")"
FS=tools/foldseek/bin/foldseek
DB=db/afdb_swissprot
OUT=work/vwa
mkdir -p "$OUT/query" "$OUT/tmp"

# Carve residues 372-489 out of the AFDB Ro60 model, keeping original numbering.
python3 - <<'PY'
lo, hi = 372, 489
with open("data/struct/case_pdb/P10155.pdb") as f, open("work/vwa/query/P10155_vwa.pdb", "w") as o:
    n = 0
    for l in f:
        if l.startswith(("ATOM", "HETATM")):
            if lo <= int(l[22:26]) <= hi:
                o.write(l); n += 1
        elif l.startswith("TER"):
            o.write(l)
    o.write("END\n")
    assert n > 400, f"vWFA carve produced only {n} atoms"
    print(f"vWFA domain: {n} atoms, residues {lo}-{hi}")
PY

FMT="query,target,fident,alnlen,qstart,qend,tstart,tend,evalue,bits,alntmscore,qcov,tcov,taxname"
$FS easy-search "$OUT/query/P10155_vwa.pdb" "$DB" "$OUT/vwa_hits.m8" "$OUT/tmp" \
  --format-output "$FMT" -e 10 --max-seqs 2000 --threads 10 -v 1
echo "hits: $(wc -l < "$OUT/vwa_hits.m8")"
