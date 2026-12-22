#!/usr/bin/env bash
# Positive-control gate for the pipeline as actually run. Exit 0 = pass.
#
#   human structure -> local Foldseek vs afdb_swissprot -> bacterial hit -> Pfam family
#                   -> bacterial UniProtKB members -> UHGG prevalent-genus filter -> gut candidate
#
# Passes only if human Ro60 recovers B. thetaiotaomicron Q8A6W0, the ortholog behind Greiling et al.
# 2018 (Sci Transl Med 10:eaan2306). Also asserts the hard negative control stays missed, so the
# gate fails if someone loosens thresholds until everything looks like a hit.
set -euo pipefail
cd "$(dirname "$0")"
FS=tools/foldseek/bin/foldseek
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
TM_MIN=0.60; E_MAX=1e-9
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

fail() { echo "GATE FAILED: $*" >&2; exit 1; }

[ -s db/afdb_swissprot.index ] || fail "no local database at db/afdb_swissprot"

# 1. Ro60 must find a bacterial structural match above threshold.
$FS easy-search data/struct/case_pdb/P10155.pdb db/afdb_swissprot "$W/ro60.m8" "$W/tmp" \
  --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qcov,tcov,taxid,taxlineage" \
  --max-seqs 10000 -e 10 --threads "$(nproc)" -v 1 >/dev/null
best=$(awk -F'\t' -v t="$TM_MIN" -v e="$E_MAX" '$11 ~ /_Bacteria/ && $7>t && $5<e {print $2"\t"$7"\t"$5}' \
        "$W/ro60.m8" | sort -t$'\t' -k3,3g | head -1)
[ -n "$best" ] || fail "Ro60 returned no bacterial hit at TM>$TM_MIN, E<$E_MAX"
acc=$(echo "$best" | cut -f1 | sed 's/^AF-//; s/-F1-model_v6$//')
echo "step 1  Ro60 -> $acc  TM=$(echo "$best" | cut -f2)  E=$(echo "$best" | cut -f3)"

# 2. That hit must carry a Pfam family.
fams=$(curl -sG -A "$UA" "https://rest.uniprot.org/uniprotkb/search" \
  --data-urlencode "query=accession:$acc" --data-urlencode "fields=xref_pfam" \
  --data-urlencode "format=tsv" | tail -n+2 | tr ';' '\n' | grep -o 'PF[0-9]*' | sort -u)
[ -n "$fams" ] || fail "$acc carries no Pfam family, so the expansion key does not exist"
echo "step 2  Pfam: $(echo "$fams" | tr '\n' ' ')"

# 3. Expanding those families to bacteria, filtered to prevalent gut genera, must yield Q8A6W0.
found=no
for f in $fams; do
  curl -sG -A "$UA" "https://rest.uniprot.org/uniprotkb/stream" \
    --data-urlencode "query=xref:pfam-$f AND taxonomy_id:2" \
    --data-urlencode "fields=accession,organism_name" --data-urlencode "format=tsv" \
    | tail -n+2 > "$W/$f.tsv"
  n=$(awk -F'\t' 'NR==FNR{g[$1];next} ($2 ~ /^[A-Z]/) && (split($2,a," ") && a[1] in g)' \
        data/sets/gut_genera_prevalent.txt "$W/$f.tsv" | tee "$W/$f.gut" | wc -l)
  echo "step 3  $f: $(wc -l < "$W/$f.tsv") bacterial members, $n in prevalent gut genera"
  grep -q '^Q8A6W0' "$W/$f.gut" && found=yes
done
[ "$found" = yes ] || fail "Q8A6W0 (B. theta Ro60) not recovered by Pfam expansion + gut filter"

# 4. The hard negative control must stay missed. If insulin starts passing, the gate is broken.
$FS easy-search data/struct/control_pdb/P01308.pdb db/afdb_swissprot "$W/ins.m8" "$W/tmp2" \
  --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qcov,tcov,taxid,taxlineage" \
  --max-seqs 10000 -e 100 --threads "$(nproc)" -v 1 >/dev/null
bad=$(awk -F'\t' -v t="$TM_MIN" -v e="$E_MAX" '$11 ~ /_Bacteria/ && $7>t && $5<e' "$W/ins.m8" | wc -l)
[ "$bad" -eq 0 ] || fail "insulin now has $bad bacterial hits above threshold; thresholds are too loose"
echo "step 4  insulin: 0 bacterial hits above threshold, as expected"

echo "GATE PASSED"
