"""Fetch UniProt sequences for PPI accessions. Resumable; batched via /uniprotkb/accessions."""
import csv, json, os, re, sys, time, urllib.request, urllib.error, urllib.parse

ROOT = "/home/p01yph3mu5/Projects/commensal-mimicry"
IN = f"{ROOT}/ppi/data/experimental_ppis.tsv"
D = f"{ROOT}/embed/data"
FA, TSV, MISS = f"{D}/ppi_proteins.fasta", f"{D}/ppi_sequences.tsv", f"{D}/missing_accessions.txt"
URL = "https://rest.uniprot.org/uniprotkb/accessions"
BATCH, DELAY = 100, 0.4
OK = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBZUO]+$")

def check(acc, seq, n):
    assert seq and OK.match(seq), f"{acc}: bad sequence"
    assert n == len(seq), f"{acc}: length mismatch"

def get(batch):
    q = urllib.parse.urlencode({"accessions": ",".join(batch), "format": "json",
                                "fields": "accession,sequence"})
    for i in range(6):
        try:
            req = urllib.request.Request(f"{URL}?{q}", headers={"User-Agent": "seq-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["results"]
        except urllib.error.HTTPError as e:
            if e.code == 400: return None  # whole batch rejected (e.g. malformed accession)
            if e.code not in (429, 500, 502, 503, 504): raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** (i + 1))
    raise RuntimeError("retries exhausted")

def main():
    rows = list(csv.DictReader(open(IN), delimiter="\t"))
    accs = sorted({r[c].strip() for r in rows for c in ("human_acc", "microbe_acc") if r[c].strip()})
    print("unique accessions in input:", len(accs))
    done = set()
    if os.path.exists(TSV):
        done = {r["accession"] for r in csv.DictReader(open(TSV), delimiter="\t")}
    missing = {}
    if os.path.exists(MISS):
        for l in open(MISS):
            a, _, why = l.rstrip("\n").partition("\t"); missing[a] = why
    todo = [a for a in accs if a not in done and a not in missing]
    print(f"already have {len(done)}, known missing {len(missing)}, to fetch {len(todo)}")
    new = not os.path.exists(TSV)
    with open(TSV, "a") as t, open(FA, "a") as f:
        if new: t.write("accession\tlength\tsequence\n")
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            res = get(batch)
            if res is None:  # retry singly to isolate bad accessions
                res = []
                for a in batch:
                    time.sleep(DELAY); res += get([a]) or []
            found = {}
            for e in res:
                for a in [e["primaryAccession"]] + e.get("secondaryAccessions", []):
                    found.setdefault(a, e)
            for a in batch:
                e = found.get(a)
                if not e:
                    missing[a] = "no entry returned (obsolete/deleted/invalid)"; continue
                s = e["sequence"]["value"]; n = e["sequence"]["length"]
                check(a, s, n)
                p = e["primaryAccession"]
                if p != a: missing[a] = f"merged/secondary -> {p}; stored under requested accession"
                t.write(f"{a}\t{n}\t{s}\n")
                f.write(f">{a}{'' if p == a else ' primary=' + p}\n{s}\n")
            t.flush(); f.flush()
            print(f"{min(i + BATCH, len(todo))}/{len(todo)}", flush=True)
            time.sleep(DELAY)
    with open(MISS, "w") as m:
        for a, w in sorted(missing.items()): m.write(f"{a}\t{w}\n")
    # final self-check over the whole file
    got = list(csv.DictReader(open(TSV), delimiter="\t"))
    for r in got: check(r["accession"], r["sequence"], int(r["length"]))
    print(f"done: {len(got)} sequences, {len(missing)} missing/merged notes")

main()
