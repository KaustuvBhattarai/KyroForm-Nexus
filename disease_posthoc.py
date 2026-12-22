#!/usr/bin/env python3
"""POST HOC diagnostics for (A). Nothing here was pre-registered, so nothing here can establish that a
comparison is valid -- it can only show how the pre-registered verdict responds to the choices it
fixed. Reads work/disease/antigens_<D>.tsv from disease_curation.py.
"""
import collections, csv, pathlib, statistics as st

W = pathlib.Path(__file__).resolve().parent / "work/disease"
DIS = ["SLE", "RA", "T1D", "MS"]
A = {d: {r["accession"]: dict(refs=set(r["refs"].split(";")), tcell=r["tcell"] == "1", pure=r["tcell_pure"] == "1")
         for r in csv.DictReader(open(W / f"antigens_{d}.tsv"), delimiter="\t")} for d in DIS}
ref_ant = collections.defaultdict(set)
for d in DIS:
    for a, e in A[d].items():
        for ref in e["refs"]:
            ref_ant[ref].add(a)


def row(label, keep):
    n = {d: sum(1 for e in A[d].values() if keep(e)) for d in DIS}
    print(f"  {label:44s}" + " ".join(f"{d}:{n[d]:>5}" for d in DIS)
          + f" | max/min {max(n.values()) / max(1, min(n.values())):5.1f}x")


print("antigens whose ONLY evidence is a single reference (n_ref == 1) / share:")
for d in DIS:
    k = sum(1 for e in A[d].values() if len(e["refs"]) == 1)
    print(f"  {d}: {k}/{len(A[d])} = {k / len(A[d]):.0%}")

print("\nL5 (n_ref>=2 after discarding screen-scale references) vs the screen-scale cut-off")
print("  100 was pre-registered; the others are sensitivity only. Lower cut-offs also discard focused studies.")
for m in (25, 50, 100, 200, 500):
    scr = {r for r, a in ref_ant.items() if len(a) >= m}
    row(f"screen cut-off >= {m:>3} antigens ({len(scr):>3} refs)", lambda e, scr=scr: len(e["refs"] - scr) >= 2)

scr = {r for r, a in ref_ant.items() if len(a) >= 100}
print("\nAlternative rungs (post hoc), screen cut-off 100")
row(">=1 non-screen reference (focused study)", lambda e: len(e["refs"] - scr) >= 1)
row("ONLY screen-scale references", lambda e: e["refs"] <= scr)
row("T-cell evidence (pre-registered L3)", lambda e: e["tcell"])
row("T-cell record with no B-cell assay", lambda e: e["pure"])
row("T-cell-no-B-cell AND >=1 non-screen ref", lambda e: e["pure"] and len(e["refs"] - scr) >= 1)

print("\nC1-C4 for the L5 definition at each screen cut-off (post hoc; 100 is the pre-registered one)")
for m in (25, 50, 100):
    scr = {r for r, a in ref_ant.items() if len(a) >= m}
    keep = {d: {a: e["refs"] - scr for a, e in A[d].items() if len(e["refs"] - scr) >= 2} for d in DIS}
    n = {d: len(keep[d]) for d in DIS}
    med = {d: st.median(len(v) for v in keep[d].values()) for d in DIS}
    top = {d: max(collections.Counter(r for v in keep[d].values() for r in v).values()) / n[d] for d in DIS}
    c1 = max(n.values()) / min(n.values()) <= 3
    c2 = n["SLE"] >= 50
    c3 = all(top[d] <= 0.25 for d in DIS)
    c4 = all(med["SLE"] / 2 <= med[d] <= 2 * med["SLE"] for d in ("RA", "T1D", "MS"))
    print(f"  cut-off {m:>3}: n=" + "/".join(str(n[d]) for d in DIS) + f"  median n_ref=" + "/".join(f"{med[d]:.0f}" for d in DIS)
          + "  top-ref share=" + "/".join(f"{top[d]:.2f}" for d in DIS) + f"   C1={int(c1)} C2={int(c2)} C3={int(c3)} C4={int(c4)}")
