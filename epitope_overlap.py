#!/usr/bin/env python3
"""Do bacterial structural matches land on known epitopes more than chance allows?

For each case protein, 'epitope density' is the fraction of its residues covered by at least one
placed IEDB epitope. For each gate-level bacterial hit, 'alignment epitope fraction' is the
fraction of the aligned query block that is epitope-covered. The test asks whether the second
exceeds the first: a permutation null slides each alignment block to a random position in the same
protein, 10,000 times, preserving block length and protein length.

shortcut: the aligned block is taken as the contiguous qstart..qend range, ignoring internal gaps,
because the coordinate output does not carry the alignment strings. Gaps make this a slight
over-estimate of coverage for both the observed value and the null, so the comparison is fair even
though the absolute numbers are not exact.
"""
import collections, csv, random, sys, statistics as st

M8, EPI, PLDDT, OUT = sys.argv[1:5]
TM_MIN, E_MAX, N_PERM, SEED = 0.60, 1e-9, 10000, 0

cov = collections.defaultdict(set)
for r in csv.DictReader(open(EPI), delimiter="\t"):
    cov[r["accession"]].update(range(int(r["start"]), int(r["end"]) + 1))

def prefix(c, L):
    """ps[i] = number of epitope-covered residues in 1..i, so any window is an O(1) subtraction."""
    ps = [0] * (L + 1)
    for i in range(1, L + 1):
        ps[i] = ps[i - 1] + (i in c)
    return ps

qlen = {}
hits = []
for line in open(M8):
    f = line.rstrip("\n").split("\t")
    if "_Bacteria" not in f[10]:
        continue
    q = f[0]
    qlen[q] = int(f[15])
    if float(f[6]) > TM_MIN and float(f[4]) < E_MAX:
        hits.append((q, f[1], int(f[11]), int(f[12]), float(f[6]), float(f[4])))

rng = random.Random(SEED)
PS = {}
rows, obs_all, null_all = [], [], []
for q, t, qs, qe, tm, ev in hits:
    c, L = cov.get(q, set()), qlen[q]
    if not c:
        continue                      # no placed epitopes: nothing to test for this protein
    blk = min(qe - qs + 1, L)
    ps = PS.get(q) or PS.setdefault(q, prefix(c, L))
    win = lambda a: (ps[min(a + blk - 1, L)] - ps[a - 1]) / blk
    o = win(min(qs, L - blk + 1) if qs + blk - 1 > L else qs)
    dens = len(c) / L
    hi = max(1, L - blk + 1)
    nulls = [win(rng.randint(1, hi)) for _ in range(N_PERM)]
    p = (sum(1 for x in nulls if x >= o) + 1) / (N_PERM + 1)
    rows.append(dict(query=q, target=t, tm=f"{tm:.3f}", evalue=f"{ev:.3g}",
                     qstart=qs, qend=qe, block=blk, epitope_density=f"{dens:.3f}",
                     aln_epitope_frac=f"{o:.3f}", null_mean=f"{st.mean(nulls):.3f}", p=f"{p:.4f}"))
    obs_all.append(o); null_all.append(st.mean(nulls))

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader(); w.writerows(sorted(rows, key=lambda r: float(r["p"])))

print(f"gate-level bacterial hits on proteins with placed epitopes: {len(rows)}"
      f"  (over {len({r['query'] for r in rows})} proteins)")
print(f"mean alignment epitope fraction: observed {st.mean(obs_all):.3f}  null {st.mean(null_all):.3f}")
sig = [r for r in rows if float(r["p"]) < 0.05]
print(f"pairs with p < 0.05 before correction: {len(sig)} / {len(rows)}")
print(f"expected by chance at alpha=0.05: {0.05 * len(rows):.1f}")
