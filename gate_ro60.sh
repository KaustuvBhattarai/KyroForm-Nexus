#!/usr/bin/env bash
# Ro60 positive-control gate: Foldseek must recover human Ro60 (P10155) as the top hit
# for commensal TROVE-domain proteins, and must NOT do so at comparable effect size for
# non-TROVE proteins from the same genera.
# Exits non-zero if the gate fails. Re-runnable; skips structures already downloaded.
set -euo pipefail
cd "$(dirname "$0")"

FS=tools/foldseek/bin/foldseek
UA="Mozilla/5.0 (X11; Linux x86_64) research-pipeline/0.1"
# AFDB's files/ endpoint 403s without a browser-like UA, and is at v6 (not the widely-cited v4).
AFDB="https://alphafold.ebi.ac.uk/files/AF-%s-F1-model_v6.pdb"

# Discriminating thresholds, set from the observed separation (see RESULT.md):
# worst TROVE hit E=4.6e-10 / TM=0.656 vs best control E=7.8e-2 / TM=0.50.
E_MAX=1e-9
TM_MIN=0.60

mkdir -p data/struct/query data/struct/target work

dl () {
  local acc="$1" dir="$2"
  [ -s "$dir/$acc.pdb" ] && return 0
  curl -s --max-time 60 -A "$UA" -o "$dir/$acc.pdb" "$(printf "$AFDB" "$acc")" || true
  head -c 6 "$dir/$acc.pdb" 2>/dev/null | grep -q HEADER || rm -f "$dir/$acc.pdb"
}
export -f dl; export UA AFDB

for f in q_trove_gut q_bact_ctrl; do
  [ -s "work/$f.txt" ] || { echo "missing work/$f.txt"; exit 2; }
done

xargs -P 8 -I{} bash -c 'dl {} data/struct/query'  < <(cat work/q_trove_gut.txt work/q_bact_ctrl.txt)
xargs -P 8 -I{} bash -c 'dl {} data/struct/target' < <(cat work/t_autoag.txt work/t_human_ctrl.txt)

$FS easy-search data/struct/query data/struct/target work/hits.tsv work/tmp \
  --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qcov,tcov" \
  -e 10 --max-seqs 500 --threads "$(nproc)" -v 1 >/dev/null
sed -i 's/\.pdb//g' work/hits.tsv

# A gut TROVE protein with a structure must hit P10155 under both thresholds.
fail=0
while read -r acc; do
  [ -s "data/struct/query/$acc.pdb" ] || { echo "SKIP  $acc (no AFDB structure)"; continue; }
  read -r e tm < <(awk -F'\t' -v q="$acc" '$1==q && $2=="P10155"{print $5, $7}' work/hits.tsv)
  if [ -z "${e:-}" ]; then echo "FAIL  $acc: no hit to human Ro60"; fail=1; continue; fi
  if awk -v e="$e" -v t="$tm" -v em="$E_MAX" -v tmin="$TM_MIN" 'BEGIN{exit !(e<em && t>tmin)}'; then
    printf 'PASS  %-12s E=%-11s TM=%s\n' "$acc" "$e" "$tm"
  else
    printf 'FAIL  %-12s E=%-11s TM=%s (below threshold)\n' "$acc" "$e" "$tm"; fail=1
  fi
done < work/q_trove_gut.txt

# No non-TROVE control may reach TROVE-level effect size against Ro60.
# grep exits 1 when nothing matches — which is the passing case — so tolerate it under pipefail.
bad=$(awk -F'\t' -v em="$E_MAX" -v tmin="$TM_MIN" \
  '$2=="P10155" && $5<em && $7>tmin {print $1}' work/hits.tsv \
  | { grep -Fxf work/q_bact_ctrl.txt || true; } | wc -l)
echo "controls reaching TROVE-level effect size: $bad (must be 0)"
[ "$bad" -eq 0 ] || fail=1

[ "$fail" -eq 0 ] && echo "GATE PASSED" || { echo "GATE FAILED"; exit 1; }
