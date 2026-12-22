#!/usr/bin/env bash
# Fetch AFDB v6 structures for a list of UniProt accessions, politely.
# Usage: ./fetch_structures.sh <accession-list> <outdir> [parallel]
# Resumable: skips anything already on disk. Backs off on HTTP 429.
#
# shortcut: fixed 4-way parallelism with a 429 sleep, rather than adaptive rate control.
# EBI throttled a 16-way burst and stayed throttled >60 s with no Retry-After, so this stays
# well under that. Upgrade to adaptive pacing if a full panel fetch proves too slow.
set -uo pipefail
cd "$(dirname "$0")"

LIST="${1:?accession list required}"
OUT="${2:?output dir required}"
PAR="${3:-4}"
UA="Mozilla/5.0 (X11; Linux x86_64) research-pipeline/0.1"   # files/ endpoint 403s without this
mkdir -p "$OUT"
export UA OUT

get () {
  acc="$1"
  [ -s "$OUT/$acc.bcif" ] && return 0
  for attempt in 1 2 3 4 5; do
    code=$(curl -s --max-time 60 -A "$UA" -o "$OUT/$acc.bcif" -w '%{http_code}' \
      "https://alphafold.ebi.ac.uk/files/AF-$acc-F1-model_v6.bcif")
    case "$code" in
      200) [ -s "$OUT/$acc.bcif" ] && return 0 ;;
      404) rm -f "$OUT/$acc.bcif"; echo "$acc" >> "$OUT/.missing"; return 0 ;;   # ~2% have no v6 entry
      429) rm -f "$OUT/$acc.bcif"; sleep $((attempt * 30)) ;;
      *)   rm -f "$OUT/$acc.bcif"; sleep $((attempt * 5)) ;;
    esac
  done
  echo "$acc" >> "$OUT/.failed"
}
export -f get

grep -vE '^\s*$' "$LIST" | xargs -P "$PAR" -I{} bash -c 'get {}'

have=$(ls "$OUT" 2>/dev/null | grep -c '\.bcif$' || true)
want=$(grep -cvE '^\s*$' "$LIST")
echo "fetched $have / $want   missing(404)=$(cat "$OUT/.missing" 2>/dev/null | wc -l)  failed=$(cat "$OUT/.failed" 2>/dev/null | wc -l)"
