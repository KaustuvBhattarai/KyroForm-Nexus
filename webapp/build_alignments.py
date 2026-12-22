#!/usr/bin/env python3
"""Extract per-pair residue correspondences for the 3D viewer.

Input is the alignment-bearing Foldseek re-run (work/aln/hits_aln.m8, ~1.2 GB),
which reproduces the committed screen exactly: every one of the 12,119 shared pairs
matches app/data/top_hits.tsv to 0.00000000 in TM-score.

Rather than ship the gapped alignment strings, this stores the ungapped blocks --
[query_start, target_start, length] triples. Superposition only needs residue pairs,
and real structural alignments have few gaps, so the blocks are far smaller than the
strings and need no parsing in the browser.

Run: pixi run python webapp/build_alignments.py
"""
import csv, json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "work/aln/hits_aln.m8"
OUT = pathlib.Path(__file__).resolve().parent / "data" / "alignments.json"
ACC = re.compile(r"^AF-([^-]+)-F\d+-model")


def wanted():
    """Only the pairs the app can actually display."""
    keep = set()
    with open(ROOT / "app/data/top_hits.tsv", newline="") as fh:
        for r in csv.DictReader((ln.replace("\r\n", "\n") for ln in fh), delimiter="\t"):
            keep.add((r["query"].strip(), r["target"].strip()))
    return keep


def blocks(qaln, taln, qstart, tstart):
    """Contiguous runs where neither side is a gap, as [qStart, tStart, length]."""
    out = []
    qi, ti = qstart, tstart
    run_q = run_t = None
    run_len = 0
    for qc, tc in zip(qaln, taln):
        if qc != "-" and tc != "-":
            if run_len == 0:
                run_q, run_t = qi, ti
            run_len += 1
        elif run_len:
            out.append([run_q, run_t, run_len])
            run_len = 0
        if qc != "-":
            qi += 1
        if tc != "-":
            ti += 1
    if run_len:
        out.append([run_q, run_t, run_len])
    return out


def main():
    keep = wanted()
    aln, seen, scanned = {}, set(), 0
    with open(SRC) as fh:
        for line in fh:
            scanned += 1
            f = line.rstrip("\n").split("\t")
            if len(f) < 17:
                continue
            m = ACC.match(f[1])
            key = (f[0], m.group(1) if m else f[1])
            if key not in keep or key in seen:
                continue           # first row for a pair is the best-scoring one
            seen.add(key)
            b = blocks(f[15], f[16], int(f[11]), int(f[13]))
            if b:
                aln[f"{key[0]}|{key[1]}"] = {
                    "b": b,
                    "tm": float(f[6]),
                    "rows": sum(x[2] for x in b),
                }

    OUT.write_text(json.dumps(aln, separators=(",", ":")))
    kb = OUT.stat().st_size / 1024
    print(f"scanned {scanned:,} rows")
    print(f"alignments written: {len(aln):,} of {len(keep):,} displayable pairs")
    print(f"{OUT.relative_to(ROOT)}  {kb:,.0f} KB")
    nb = [len(v['b']) for v in aln.values()]
    print(f"blocks per alignment: median {sorted(nb)[len(nb)//2]}, max {max(nb)}")


if __name__ == "__main__":
    main()
