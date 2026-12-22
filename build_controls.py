#!/usr/bin/env python3
"""Build a human control set matched to the SLE autoantigens on compartment, length and pLDDT.

Matching is 1:3 (three controls per case): exact primary-compartment match, length within +/-25%,
and mean pLDDT within +/-PLDDT_CALIPER. Anything annotated as an autoantigen for SLE, RA, T1D or MS
in IEDB is excluded from the pool, as are immunoglobulin and T-cell-receptor chains.

pLDDT matching needs structures for the candidate pool, not just the drawn controls, so this runs in
two passes:
    build_controls.py --candidates > accessions   # shortlist to fetch structures for
    build_controls.py                             # match, using the pLDDT tables

shortcut: still no fold-class matching. pLDDT was the covariate measured to correlate with the
outcome (r=+0.41); fold class is plausible but unmeasured here.
"""
import csv, re, random, sys, pathlib

# Antigen receptors are not disease autoantigens; they enter IEDB because epitopes were mapped on
# them. Excluded from both case and control sides.
RECEPTOR = re.compile(r"^(IG[HKL]|TR[ABGD])")

random.seed(0)  # reproducible draw; recorded in the output header
D = pathlib.Path(__file__).parent / "data/sets"
W = pathlib.Path(__file__).parent / "work/local"
PLDDT_CALIPER = 5.0      # mean-pLDDT band, in pLDDT units
N_CANDIDATES = 14        # per case, in --candidates mode; enough to fill 1:3 inside the caliper
CANDIDATES = "--candidates" in sys.argv
# 1:3 is the target. --relaxed accepts a stratum with as few as 1 in-caliper control, which keeps
# the long, oddly-folded cases that a strict 1:3 silently drops; the stratified permutation test
# handles unequal stratum sizes natively, so only coverage changes, not the statistic.
MIN_CONTROLS = 1 if "--relaxed" in sys.argv else 3
# --no-exclusion keeps IEDB autoantigens in the control pool. Only for the ascertainment test:
# if well-studied conserved proteins are over-represented in IEDB, excluding them strips
# conservation out of the controls, which would bias the case-control contrast by itself.
NO_EXCLUSION = "--no-exclusion" in sys.argv
# --relaxed used to write controls_matched.tsv too, silently overwriting the primary
# control set with the relaxed one.
OUT_NAME = ("controls_unselected.tsv" if NO_EXCLUSION else
            "controls_matched_relaxed.tsv" if MIN_CONTROLS == 1 else "controls_matched.tsv")

def primary_compartment(s: str) -> str:
    """First annotated compartment, coarsened. '' when unannotated."""
    if not s:
        return ""
    m = re.search(r"SUBCELLULAR LOCATION: ([A-Z][a-z][^.;{\[]*)", s)
    if not m:
        return ""
    loc = m.group(1).strip().lower()
    for key in ("nucleus", "membrane", "cytoplasm", "secreted", "mitochond",
                "endoplasmic", "golgi", "lysosom", "peroxisom", "chromosome", "cytoskel"):
        if key in loc:
            return key
    return loc.split(",")[0][:24]

def load(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))

keep = set(open(D / "autoantigens_sle_clean.txt").read().split())
cases = [r for r in load(D / "sle_props.tsv") if r["Entry"] in keep]
pool = load(D / "human_reviewed.tsv")
excluded = set() if NO_EXCLUSION else set(open(D / "autoantigens_any.txt").read().split())
sle_cases = set(open(D / "autoantigens_sle_clean.txt").read().split())

# Index the eligible pool by compartment.
by_comp = {}
for r in pool:
    acc = r["Entry"]
    if acc in excluded or acc in sle_cases or not r.get("Length", "").isdigit():
        continue
    if RECEPTOR.match(r.get("Gene Names (primary)", "")):
        continue
    by_comp.setdefault(primary_compartment(r.get("Subcellular location [CC]", "")), []).append(
        (int(r["Length"]), acc))
gene = {r["Entry"]: r.get("Gene Names (primary)", "") for r in pool}

def plddt_table():
    t = {}
    for name in ("plddt_cases.tsv", "plddt_controls.tsv", "plddt_candidates.tsv",
                 "plddt_unselected.tsv"):
        f = W / name
        if f.exists():
            for r in csv.DictReader(open(f), delimiter="\t"):
                t[r["accession"]] = float(r["mean_plddt"])
    return t

PL = plddt_table()
for v in by_comp.values():
    v.sort()

pool_genes = []
used, out, unmatched, no_plddt = set(), [], [], []
shortlist = []
for r in cases:
    if not r.get("Length", "").isdigit():
        continue
    acc, L = r["Entry"], int(r["Length"])
    if acc not in PL:                      # no structure for the case: it cannot be screened either
        no_plddt.append(acc)
        continue
    comp = primary_compartment(r.get("Subcellular location [CC]", ""))
    cands = [(abs(l - L), l, a) for l, a in by_comp.get(comp, [])
             if a not in used and 0.75 * L <= l <= 1.25 * L]
    cands.sort()
    if CANDIDATES:
        shortlist += [a for _, _, a in cands[:N_CANDIDATES]]
        continue
    inband = [c for c in cands if abs(PL.get(c[2], 1e9) - PL[acc]) <= PLDDT_CALIPER]
    if len(inband) < MIN_CONTROLS:
        unmatched.append(acc)
        continue
    for _, l, a in inband[:3]:
        used.add(a)
        out.append((a, l, comp, acc, L))
        pool_genes.append(gene.get(a, ""))

if CANDIDATES:
    for a in dict.fromkeys(shortlist):
        print(a)
    sys.exit(0)

with open(D / OUT_NAME, "w") as fh:
    fh.write(f"# matched 1:{3} (min {MIN_CONTROLS}) to data/sets/autoantigens_sle_clean.txt on compartment,"
             f" length (+/-25%) and mean pLDDT (+/-{PLDDT_CALIPER})\n")
    fh.write("# pool: reviewed human proteins, " + ("NO autoantigen exclusion (ascertainment test)"
             if NO_EXCLUSION else "excluding all IEDB autoantigens for SLE/RA/T1D/MS") + "\n")
    fh.write("# random.seed(0)\n")
    fh.write("control\tcontrol_len\tcompartment\tmatched_to_case\tcase_len\n")
    for row in out:
        fh.write("\t".join(map(str, row)) + "\n")

print(f"eligible control pool: {sum(len(v) for v in by_comp.values())} "
      f"(of {len(pool)} reviewed, {len(excluded)} excluded as autoantigens)")
n_matched = len({x[3] for x in out})
print(f"cases matched: {n_matched}/{len(cases)}   controls drawn: {len(out)}"
      f"   (1:{len(out)/n_matched:.2f} average)")
print(f"cases dropped for want of a structure: {len(no_plddt)}")
print(f"cases dropped for want of 3 controls inside the pLDDT caliper: {len(unmatched)}")
if unmatched:
    print(f"unmatched cases ({len(unmatched)}): {' '.join(unmatched[:12])}"
          + (" ..." if len(unmatched) > 12 else ""))

# Self-check: the drawn controls must actually match the cases on length distribution.
import statistics as st
matched_cases = sorted({x[3] for x in out})
cl = sorted(x[1] for x in out)
ca = sorted(x[4] for x in out)                       # case length, repeated per control
pk = [PL[a] for a in (x[0] for x in out) if a in PL]
pc = [PL[a] for a in matched_cases]
print(f"length median  cases={st.median(ca)}  controls={st.median(cl)}")
print(f"pLDDT  median  cases={st.median(pc):.1f}  controls={st.median(pk):.1f}"
      f"  (difference {st.median(pk) - st.median(pc):+.1f})")
assert not (set(x[0] for x in out) & excluded), "control set contains a known autoantigen"
assert not any(RECEPTOR.match(g) for g in pool_genes), "control set contains an antigen receptor"
assert abs(st.median(cl) - st.median(ca)) <= 0.15 * st.median(ca), "length medians diverge >15%"
assert len(pk) == len(out), "a drawn control has no pLDDT -- fetch its structure first"
assert abs(st.median(pk) - st.median(pc)) <= 1.5, \
    f"pLDDT medians diverge by {st.median(pk) - st.median(pc):+.1f}; the caliper is not doing its job"
print("self-check passed")
