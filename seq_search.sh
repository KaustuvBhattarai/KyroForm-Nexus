#!/usr/bin/env bash
# MMseqs2 sensitivity-7.5 search of SLE autoantigens + matched controls (+ insulin recall check)
# against the fetched bacterial/archaeal proteomes. One run, one database, so cases and controls
# are searched under identical conditions. Prerequisite: python3 -I seq_fetch_targets.py
set -euo pipefail
cd "$(dirname "$0")"
S=work/sequence
MM=tools/mmseqs/bin/mmseqs

# queries: cases (as shipped), controls (UniProt REST), insulin (recall check, excluded from stats)
cat data/sets/cases.fasta $S/controls.fasta $S/insulin.fasta > $S/queries.fasta
[ "$(grep -c '>' $S/queries.fasta)" = 584 ] || { echo "expected 584 queries"; exit 1; }

[ -f $S/targets/targetDB.dbtype ] || $MM createdb $S/targets/targets.fasta $S/targets/targetDB -v 1
# --split-memory-limit: the box had ~2 GB free when this was written; threads kept modest, shared machine
time $MM easy-search $S/queries.fasta $S/targets/targetDB $S/hits.m8 $S/tmp \
  -s 7.5 -e 10 --max-seqs 5000 --threads 6 --split-memory-limit 3G \
  --format-output "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,qlen,tlen,qcov,tcov" \
  2> $S/search_time.log
rm -rf $S/tmp
wc -l $S/hits.m8
