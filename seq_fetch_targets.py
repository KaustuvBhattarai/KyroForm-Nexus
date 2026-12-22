#!/usr/bin/env python3
"""Build the bacterial/archaeal sequence target set for the sequence channel.

Source: UniProt REST only (proteomes/stream + uniprotkb/stream, one proteome per request). No
structure database, no AlphaFold DB, no Foldseek/MMseqs database download.

Arms (one UniProt *reference* proteome per genus, so no genus is over-represented):
  gut     every genus on data/sets/gut_genera_prevalent.txt that has a UniProt reference proteome
          under that name (the UHGG list is GTDB-typed; ~half its genera are MAG-only names that
          UniProt does not carry -- recorded in the plan, not hidden). Proteome per genus = highest
          BUSCO completeness, ties -> lowest UPID. Two overrides, fixed BEFORE any search because
          they are positive-control organisms: Bacteroides -> B. thetaiotaomicron VPI-5482
          (UP000001414, the Ro60 ortholog source), Parabacteroides -> P. distasonis ATCC 8503
          (the insB:9-23 / hprt literature pair).
  nongut  10 bacterial genera absent from ALL 1,341 UHGG genera (not merely below threshold).
  archaea 10 archaeal genera absent from UHGG. Specificity control: if a case/control contrast is
          as large against archaea as against gut bacteria it is conservation, not gut mimicry.

The two control arms are small because of the ~200 MB budget; analyses equalise target counts
before comparing arms (the 90,798-vs-5,639 lesson), see seq_analyse.py.

Headers are rewritten to  >ACC|ARM|GENUS|UPID  so arm/genus travel with every hit.
"""
import csv, gzip, random, re, sys, time, urllib.parse, urllib.request, pathlib

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "work/sequence/targets"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
BUDGET = 195e6  # uncompressed FASTA bytes, hard stop
FORCE = {"Bacteroides": "UP000001414", "Parabacteroides": None}  # None -> resolved by organism name
random.seed(0)


def genus(org):
    return re.sub(r'[\[\]"\']', "", org.split()[0])


def busco(r):
    m = re.match(r"C:([\d.]+)%", r["BUSCO"])
    return float(m.group(1)) if m else -1.0


def best_per_genus(rows, allowed=None, lo=0, hi=10**9, min_busco=0.0):
    best = {}
    for r in rows:
        g, n = genus(r["Organism"]), int(r["Protein count"])
        if (allowed is not None and g not in allowed) or not lo <= n <= hi or busco(r) < min_busco:
            continue
        k = (-busco(r), r["Proteome Id"])
        if g not in best or k < best[g][0]:
            best[g] = (k, r)
    return {g: r for g, (k, r) in best.items()}


def read(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


def plan():
    bact, arch = read(ROOT / "work/sequence/proteomes_bacteria.tsv"), read(ROOT / "work/sequence/proteomes_archaea.tsv")
    gut = set((ROOT / "data/sets/gut_genera_prevalent.txt").read_text().split())
    uhgg_all = {r["genus"] for r in read(ROOT / "data/sets/gut_genera.tsv")}
    g_pick = best_per_genus(bact, allowed=gut)
    # Parabacteroides distasonis ATCC 8503 for the insulin recall check
    for r in bact:
        if r["Organism"].startswith("Parabacteroides distasonis (strain ATCC 8503"):
            g_pick["Parabacteroides"] = r
    for g, upid in FORCE.items():
        if upid:
            g_pick[g] = next(r for r in bact if r["Proteome Id"] == upid)
    n_pool = best_per_genus(bact, lo=2000, hi=4500, min_busco=90)
    n_pool = {g: r for g, r in n_pool.items() if g not in uhgg_all}
    a_pool = best_per_genus(arch, lo=1500, hi=3500, min_busco=80)
    a_pool = {g: r for g, r in a_pool.items() if g not in uhgg_all}
    n_pick = {g: n_pool[g] for g in random.sample(sorted(n_pool), 10)}
    a_pick = {g: a_pool[g] for g in random.sample(sorted(a_pool), 10)}
    rows = [(arm, g, r) for arm, d in (("gut", g_pick), ("nongut", n_pick), ("archaea", a_pick)) for g, r in sorted(d.items())]
    return rows, sorted(gut - set(g_pick))


def main():
    rows, unmatched = plan()
    est = sum(int(r["Protein count"]) for _, _, r in rows) * 460
    with open(ROOT / "work/sequence/target_plan.tsv", "w") as fh:
        fh.write("arm\tgenus\tupid\torganism\tprotein_count\tbusco\n")
        for arm, g, r in rows:
            fh.write(f"{arm}\t{g}\t{r['Proteome Id']}\t{r['Organism']}\t{r['Protein count']}\t{r['BUSCO']}\n")
    print(f"plan: {len(rows)} proteomes, estimated {est/1e6:.0f} MB; {len(unmatched)} UHGG genera have no UniProt reference proteome by that name")
    if "--plan" in sys.argv:
        return
    assert est < BUDGET, f"estimate {est/1e6:.0f} MB exceeds budget"
    OUT.mkdir(parents=True, exist_ok=True)
    wire = raw = 0
    with open(OUT / "targets.fasta", "w") as out, open(ROOT / "work/sequence/fetch_log.tsv", "w") as log:
        for arm, g, r in rows:
            upid = r["Proteome Id"]
            url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
                {"query": f"proteome:{upid}", "format": "fasta", "includeIsoform": "false", "compressed": "false"})
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        body = resp.read(); wire += len(body)
                    break
                except Exception as e:
                    print("retry", upid, e, file=sys.stderr); time.sleep(5 * (attempt + 1))
            else:
                sys.exit(f"failed {upid}")
            while body[:2] == b"\x1f\x8b":  # transport and/or file gzip
                body = gzip.decompress(body)
            text = body.decode()
            raw += len(text)
            assert raw < BUDGET, f"fetched {raw/1e6:.0f} MB, over budget"
            n = 0
            for rec in ("\n" + text).split("\n>")[1:]:  # not split(">"): headers may contain ">"
                head, *seq = rec.split("\n")
                acc = head.split("|")[1]
                out.write(f">{acc}|{arm}|{g}|{upid}\n{''.join(seq)}\n"); n += 1
            log.write(f"{arm}\t{g}\t{upid}\t{n}\t{r['Protein count']}\t{len(body)}\t{len(text)}\n"); log.flush()
            print(f"{arm:8s} {g:25s} {upid} {n:6d} seqs  (expected {r['Protein count']})  total {raw/1e6:.1f} MB raw / {wire/1e6:.1f} MB wire", flush=True)
            time.sleep(0.4)
    print(f"DONE raw {raw/1e6:.1f} MB, wire {wire/1e6:.1f} MB")


if __name__ == "__main__":
    main()
