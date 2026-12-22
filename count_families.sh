#!/usr/bin/env bash
# Count bacterial members per Pfam family, from the x-total-results header (no payload downloaded).
set -uo pipefail
IN=${1:?families.txt}; OUT=${2:?out.tsv}
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'
: > "$OUT"
while read -r f; do
  n=$(curl -sI -A "$UA" -G "https://rest.uniprot.org/uniprotkb/search" \
        --data-urlencode "query=xref:pfam-$f AND taxonomy_id:2" --data-urlencode "size=0" \
      | awk 'tolower($1)=="x-total-results:"{print $2}' | tr -d '\r')
  printf '%s\t%s\n' "$f" "${n:-NA}" >> "$OUT"
done < "$IN"
echo "counted $(wc -l < "$OUT") families"
