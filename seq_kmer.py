#!/usr/bin/env python3
"""Exact shared k-mer scan: every query k-mer vs every target k-mer. Post-hoc complement to MMseqs2
(see work/sequence/PRESPEC.md addendum). Writes work/sequence/kmer_hits.tsv. Stdlib only.

Keeps the LOW-COMPLEXITY flag per k-mer (window entropy < 2.0 bits) rather than dropping them, so
the analysis can report with and without them.  shortcut: exact matches only (no substitution
tolerance), so a conservative 8-of-8 criterion; upgrade to a BLOSUM-scored ungapped scan if the
channel is ever needed for diverged mimics.
"""
import collections, math, pathlib, sys

ROOT = pathlib.Path(__file__).parent
S = ROOT / "work/sequence"
KS = (7, 8, 9)


def fasta(path):
    out = {}
    for rec in ("\n" + open(path).read()).split("\n>")[1:]:
        h, *s = rec.split("\n")
        out[h.split("|")[1]] = "".join(s)
    return out


Q = {**fasta(ROOT / "data/sets/cases.fasta"), **fasta(S / "controls.fasta"), **fasta(S / "insulin.fasta")}
Q["FLLAVDVSASM"] = "FLLAVDVSASM"  # Ro60 371-381 peptide as its own query, to find its exact occurrences
ent = lambda w: -sum(v / len(w) * math.log2(v / len(w)) for v in collections.Counter(w).values())
IDX = {k: collections.defaultdict(list) for k in KS}
for q, s in Q.items():
    for k in KS:
        for i in range(len(s) - k + 1):
            IDX[k][s[i:i + k]].append((q, i + 1))
print({k: len(v) for k, v in IDX.items()}, "distinct query k-mers", flush=True)
out = open(S / "kmer_hits.tsv", "w")
out.write("k\tquery\tqpos\ttarget\tarm\tgenus\tlowcomp\n")
n = 0
for rec in ("\n" + open(S / "targets/targets.fasta").read()).split("\n>")[1:]:
    head, seq = rec.split("\n")[:2]
    acc, arm, genus, _ = head.split("|")
    for k in KS:
        idx = IDX[k]
        for i in range(len(seq) - k + 1):
            w = seq[i:i + k]
            if w in idx:
                lc = int(ent(w) < 2.0)
                for q, p in idx[w]:
                    out.write(f"{k}\t{q}\t{p}\t{head}\t{arm}\t{genus}\t{lc}\n"); n += 1
print("k-mer hits written:", n)
