#!/usr/bin/env bash
# Fetch AFDB v6 PDB files for the accessions on stdin. Resumable: skips what is already on disk.
set -uo pipefail
OUT=${1:?outdir}
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
mkdir -p "$OUT"
get() {
  acc=$1
  [ -s "$OUT/$acc.pdb" ] && return 0
  for attempt in 1 2 3 4; do
    code=$(curl -s -A "$UA" -o "$OUT/$acc.pdb" -w '%{http_code}' \
      "https://alphafold.ebi.ac.uk/files/AF-$acc-F1-model_v6.pdb")
    case "$code" in
      200) [ -s "$OUT/$acc.pdb" ] && return 0 ;;
      404) rm -f "$OUT/$acc.pdb"; echo "$acc" >> "$OUT/.missing"; return 0 ;;
      429) rm -f "$OUT/$acc.pdb"; sleep $((attempt * 30)) ;;
      *)   rm -f "$OUT/$acc.pdb"; sleep $((attempt * 5)) ;;
    esac
  done
  echo "$acc" >> "$OUT/.failed"
}
export -f get; export OUT UA
# shortcut: fixed 4-way parallelism with a 429 sleep, rather than adaptive rate control.
xargs -P 4 -I{} bash -c 'get {}'
echo "fetched: $(ls "$OUT" | grep -c '\.pdb$')  404s: $(wc -l < "$OUT/.missing" 2>/dev/null || echo 0)  failed: $(wc -l < "$OUT/.failed" 2>/dev/null || echo 0)"
