#!/usr/bin/env bash
# Foldseek web-server screen: one job per query structure against afdb50. Resumable, sequential.
# Submissions are rate-limited by the server; a 3-concurrent run lost 133/162 to rejected submits.
set -uo pipefail
PDB=${1:?pdbdir}; OUT=${2:?outdir}
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
API=https://search.foldseek.com/api
mkdir -p "$OUT"
jqs() { python3 -I -c "import json,sys
try: print(json.load(sys.stdin).get('$1',''))
except Exception: print('')"; }

for f in "$PDB"/*.pdb; do
  acc=$(basename "$f" .pdb)
  [ -s "$OUT/$acc.json" ] && continue
  id=""
  for attempt in 1 2 3 4 5; do
    body=$(curl -s -A "$UA" -X POST "$API/ticket" -F q=@"$f" -F 'mode=3diaa' -F 'database[]=afdb50')
    id=$(printf '%s' "$body" | jqs id)
    [ -n "$id" ] && break
    printf '%s submit-retry%d %s\n' "$acc" "$attempt" "${body:0:120}" >> "$OUT/.log"
    sleep $((attempt * 15))
  done
  if [ -z "$id" ]; then echo "$acc submit-failed" >> "$OUT/.failed"; continue; fi
  st=""
  for _ in $(seq 1 200); do
    st=$(curl -s -A "$UA" "$API/ticket/$id" | jqs status)
    [ "$st" = COMPLETE ] || [ "$st" = ERROR ] && break
    sleep 3
  done
  case "$st" in
    COMPLETE)
      curl -s -A "$UA" "$API/result/$id/0" -o "$OUT/$acc.json"
      if python3 -I -c "import json;json.load(open('$OUT/$acc.json'))" 2>/dev/null; then
        echo "$acc ok"
      else rm -f "$OUT/$acc.json"; echo "$acc bad-json" >> "$OUT/.failed"; fi ;;
    ERROR) echo "$acc server-error" >> "$OUT/.failed" ;;
    *)     echo "$acc timeout" >> "$OUT/.failed" ;;
  esac
  sleep 2
done
echo "done: $(ls "$OUT" | grep -c '\.json$') / $(ls "$PDB"/*.pdb | wc -l)  failed: $(wc -l < "$OUT/.failed" 2>/dev/null || echo 0)"
