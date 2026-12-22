#!/usr/bin/env bash
# IEDB epitopes for one Disease Ontology term, fully paged.
# The API silently caps a request at 10,000 records, and `offset` 400s without `order`.
set -euo pipefail
DOID=${1:?doid}; OUT=${2:?out.json}
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
F=structure_id,linear_sequence,linear_sequence_length,structure_type,parent_source_antigen_iris,parent_source_antigen_names,host_organism_iris,mhc_classes,mhc_allele_names,mhc_allele_resolutions,pubmed_ids,reference_ids,e_related_object_types,assay_names,qualitative_measures
tmp=$(mktemp -d); off=0
while :; do
  curl -s -A "$UA" "https://query-api.iedb.org/epitope_search?disease_iris=cs.%7B${DOID}%7D&select=${F}&order=structure_id&limit=10000&offset=${off}" \
    -o "$tmp/p$off.json"
  n=$(python3 -I -c "import json;print(len(json.load(open('$tmp/p$off.json'))))")
  echo "  offset $off -> $n records"
  [ "$n" -lt 10000 ] && break
  off=$((off + 10000))
done
python3 -I -c "
import glob, json, sys
rows = []
for f in sorted(glob.glob('$tmp/p*.json')): rows += json.load(open(f))
seen = {r['structure_id']: r for r in rows}
json.dump(list(seen.values()), open('$OUT', 'w'))
print(f'{len(rows)} fetched, {len(seen)} unique -> $OUT')
"
rm -rf "$tmp"
