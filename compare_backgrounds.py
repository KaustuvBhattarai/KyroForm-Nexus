#!/usr/bin/env python3
"""Three-way conservation comparison: cases, exclusion-filtered controls, unselected controls.

The exclusion-filtered pool drops every IEDB autoantigen for SLE/RA/T1D/MS -- 11,632 of 20,429
reviewed human proteins. If well-studied conserved proteins are over-represented in IEDB, that
exclusion strips conservation out of the control pool and biases the case-control contrast on its
own. Toggling only the exclusion, with identical compartment/length/pLDDT matching, isolates it.

Prediction if ascertainment is the driver: cases > unselected > exclusion-filtered.
"""
import collections, csv, statistics as st, sys

CASES_M8 = sys.argv[1]
GROUPS = [(sys.argv[i], sys.argv[i + 1], sys.argv[i + 2]) for i in range(2, len(sys.argv), 3)]


def best_by_domain(path):
    d = collections.defaultdict(lambda: collections.defaultdict(float))
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        lin, q, tm = f[10], f[0], float(f[6])
        k = ("Bacteria" if "_Bacteria" in lin else
             "Archaea" if "_Archaea" in lin else
             "Eukaryota" if "_Eukaryota" in lin else None)
        if k is None or (k == "Eukaryota" and "Homo sapiens" in lin):
            continue
        d[q][k] = max(d[q][k], tm)
    return d


def members(match_tsv):
    s = collections.defaultdict(list)
    with open(match_tsv) as fh:
        for r in csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"):
            s[r["matched_to_case"]].append(r["control"])
    return s


C = best_by_domain(CASES_M8)
print(f"{'group':<26}{'n':>6}{'Bacteria':>11}{'Archaea':>10}{'Eukaryota':>11}")
case_means = {}
for dom in ("Bacteria", "Archaea", "Eukaryota"):
    case_means[dom] = None
rows = []
for label, m8, match in GROUPS:
    K = best_by_domain(m8)
    strata = members(match)
    S = [(c, [k for k in ks if k in K]) for c, ks in strata.items() if c in C and any(k in K for k in ks)]
    cv = {d: st.mean(C[c][d] for c, _ in S) for d in ("Bacteria", "Archaea", "Eukaryota")}
    kv = {d: st.mean(K[k][d] for _, ks in S for k in ks) for d in ("Bacteria", "Archaea", "Eukaryota")}
    n = sum(len(ks) for _, ks in S)
    rows.append((label, n, kv, cv, len(S)))
    print(f"{label:<26}{n:>6}{kv['Bacteria']:>11.3f}{kv['Archaea']:>10.3f}{kv['Eukaryota']:>11.3f}")
label0, _, _, cv0, nS = rows[0]
print(f"{'cases (same strata)':<26}{nS:>6}{cv0['Bacteria']:>11.3f}{cv0['Archaea']:>10.3f}{cv0['Eukaryota']:>11.3f}")
print()
for label, n, kv, cv, _ in rows:
    print(f"case minus {label:<22}"
          f"Bacteria {cv['Bacteria']-kv['Bacteria']:+.3f}   Archaea {cv['Archaea']-kv['Archaea']:+.3f}"
          f"   Eukaryota {cv['Eukaryota']-kv['Eukaryota']:+.3f}")
