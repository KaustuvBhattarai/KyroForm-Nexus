#!/usr/bin/env python3
"""Fetch IEDB epitopes for one Disease Ontology term with the evidence fields the curation-depth
analysis needs. Same paging rules as fetch_epitopes.sh (10,000-record silent cap; `offset` 400s
without `order`), plus tcell_ids / bcell_ids / elution_ids / disease_iris / reference_types /
reference_dates, which fetch_epitopes.sh omits. Written new rather than edited so the existing
fetcher and the SLE pull it produced stay byte-identical.

    ./disease_fetch.py DOID:7148 work/disease/iedb_RA_ext.json
"""
import json, sys, time, urllib.request, urllib.error

DOID, OUT = sys.argv[1], sys.argv[2]
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
FIELDS = ("structure_id,linear_sequence,linear_sequence_length,structure_type,"
          "parent_source_antigen_iris,parent_source_antigen_names,host_organism_iris,"
          "mhc_classes,mhc_allele_names,mhc_allele_resolutions,pubmed_ids,reference_ids,"
          "e_related_object_types,assay_names,qualitative_measures,"
          "tcell_ids,bcell_ids,elution_ids,disease_iris,reference_types,reference_dates,"
          "source_organism_iris")


def get(off):
    url = (f"https://query-api.iedb.org/epitope_search?disease_iris=cs.%7B{DOID}%7D"
           f"&select={FIELDS}&order=structure_id&limit=10000&offset={off}")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                        timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise  # a 400 here means a bad field or a missing `order`; retrying will not help
            wait = 30 * (attempt + 1)
            print(f"  HTTP {e.code}, backing off {wait}s", flush=True)
            time.sleep(wait)
    sys.exit("IEDB kept refusing; stopping rather than hammering it")


rows, off = [], 0
while True:
    page = get(off)
    print(f"  offset {off} -> {len(page)} records", flush=True)
    rows += page
    if len(page) < 10000:
        break
    off += 10000
    time.sleep(2)
uniq = {r["structure_id"]: r for r in rows}
json.dump(list(uniq.values()), open(OUT, "w"))
print(f"{len(rows)} fetched, {len(uniq)} unique -> {OUT}")
