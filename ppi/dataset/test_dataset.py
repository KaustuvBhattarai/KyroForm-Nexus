"""python test_dataset.py  (or pytest). Builds in a temp dir; does not touch data/."""
import csv, os, sys, tempfile, hashlib
import numpy as np
import build_dataset as b

POS = b.load_positives()
TOL_Q = 1  # medians/quantiles of matched degree must agree within this many degree units (rel_tol 0.1 + leave-one-out)


def degrees(pairs):
    return (np.array([dh[h] for h, _ in pairs]), np.array([dm[m] for _, m in pairs]))


dh = {h: sum(1 for k in POS if k[0] == h) for h in {k[0] for k in POS}}
dm = {m: sum(1 for k in POS if k[1] == m) for m in {k[1] for k in POS}}


def check(org):
    negs, short, *_ = b.build(POS, seed=0, organism_aware=org)
    assert not (set(negs) & set(POS)), "negative pair present in positive set"
    assert len(negs) >= 0.97 * len(POS), (len(negs), short)
    # positives are matched on degree excluding themselves (leave-one-out), so compare that.
    ph = np.array([dh[h] - 1 for h, _ in POS]); pm = np.array([dm[m] - 1 for _, m in POS])
    nh, nm = degrees(list(negs))
    for name, p, n in (("human", ph, nh), ("microbe", pm, nm)):
        for q in (50, 75, 90):
            a, c = np.percentile(p, q), np.percentile(n, q)
            assert abs(a - c) <= TOL_Q, f"{name} p{q}: pos {a} vs neg {c}"
        print(f"org={org} {name}: pos(LOO) median {np.median(p)} p75 {np.percentile(p,75)} p90 {np.percentile(p,90)} | "
              f"neg median {np.median(n)} p75 {np.percentile(n,75)} p90 {np.percentile(n,90)}")
    return negs


POS_ORG = {}
for (h, m), o in POS.items():
    POS_ORG.setdefault(m, o)


def test_no_leak_and_degree_match():
    check(False); check(True)


def test_organism_restriction():
    negs, *_ = b.build(POS, seed=0, organism_aware=True)
    tested = {(h, o) for (h, m), o in POS.items()}
    assert all((h, POS_ORG[m]) in tested for h, m in negs), "negative human not tested in microbe's organism"


def test_reproducible():
    shas = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as d:
            os.system(f"{sys.executable} {b.HERE}/build_dataset.py --seed 7 --out-dir {d} >/dev/null")
            shas.append(hashlib.sha256(open(f"{d}/ppi_dataset.tsv", "rb").read()).hexdigest())
    assert shas[0] == shas[1]


if __name__ == "__main__":
    test_no_leak_and_degree_match(); test_organism_restriction(); test_reproducible(); print("ALL PASS")
