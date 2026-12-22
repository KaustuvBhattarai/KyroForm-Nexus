#!/usr/bin/env python3
"""(A) Curation-depth matching across SLE / RA / T1D / MS, pre-registered in work/disease/PREREG.md.

Reads work/disease/iedb_{SLE,RA,T1D,MS}_ext.json (from disease_fetch.py). Applies the hygiene
filters H1-H5 identically to every disease, builds per-antigen evidence, evaluates the pre-stated
bar ladder L0-L5 and the validity criteria C1-C4. Writes antigens_<D>.tsv, funnel.tsv, ladder.tsv.

    python3 -I disease_curation.py            # add --single-parent for the multi-parent sensitivity
"""
import collections, csv, json, re, statistics as st, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
W = ROOT / "work/disease"
DIS = ["SLE", "RA", "T1D", "MS"]
RECEPTOR = re.compile(r"^(IG[HKL]|TR[ABGD])")
SCREEN_MIN = 100          # pre-registered: a reference supporting >= this many antigens is a screen
SINGLE = "--single-parent" in sys.argv
TAG = "_singleparent" if SINGLE else ""

gene = {}
for r in csv.DictReader(open(ROOT / "data/sets/human_reviewed.tsv"), delimiter="\t"):
    gene[r["Entry"]] = r.get("Gene Names (primary)", "")
REVIEWED = set(gene)
assert len(REVIEWED) == 20429, len(REVIEWED)   # the denominator RESULT.md quotes


def parents(r):
    return [p.split(":", 1)[1] for p in (r.get("parent_source_antigen_iris") or [])
            if p.startswith("UNIPROT:")]


def positive(r):
    return any(m.startswith("Positive") for m in (r.get("qualitative_measures") or []))


def cumulative(rows):
    """Antigen counts after each cumulative filter, plus the surviving (record, acc) pairs."""
    steps = collections.OrderedDict()
    antigens = lambda rs: {a for r in rs for a in parents(r)}
    steps["records (all, unfiltered)"] = (len(rows), len(antigens(rows)))
    rs = [r for r in rows if "mimotope" not in (r.get("e_related_object_types") or [])]
    steps["H1 minus mimotopes"] = (len(rs), len(antigens(rs)))
    rs = [r for r in rs if "NCBITaxon:9606" in (r.get("host_organism_iris") or [])]
    steps["H2 human host"] = (len(rs), len(antigens(rs)))
    rs = [dict(r, parent_source_antigen_iris=[f"UNIPROT:{a}" for a in parents(r) if a in REVIEWED])
          for r in rs]
    rs = [r for r in rs if parents(r)]
    steps["H3 parent in reviewed human proteome"] = (len(rs), len(antigens(rs)))
    rs = [dict(r, parent_source_antigen_iris=[f"UNIPROT:{a}" for a in parents(r)
                                              if not RECEPTOR.match(gene[a])]) for r in rs]
    rs = [r for r in rs if parents(r)]
    steps["H4 minus Ig/TCR chains"] = (len(rs), len(antigens(rs)))
    rs = [r for r in rs if positive(r)]
    steps["H5 positive records only"] = (len(rs), len(antigens(rs)))
    if SINGLE:
        rs = [r for r in rs if len(parents(r)) == 1]
        steps["single-parent records only"] = (len(rs), len(antigens(rs)))
    return steps, rs


surv, funnel = {}, {}
for d in DIS:
    funnel[d], surv[d] = cumulative(json.load(open(W / f"iedb_{d}_ext.json")))

# screen-scale references: pooled over the four diseases, each structure_id counted once
seen, ref_ant = set(), collections.defaultdict(set)
for d in DIS:
    for r in surv[d]:
        if r["structure_id"] in seen:
            continue
        seen.add(r["structure_id"])
        for ref in r.get("reference_ids") or []:
            ref_ant[ref].update(parents(r))
SCREEN = {ref for ref, a in ref_ant.items() if len(a) >= SCREEN_MIN}

# per-antigen evidence
ev = {d: {} for d in DIS}
ref_pm = {}
for d in DIS:
    for r in surv[d]:
        refs = set(r.get("reference_ids") or [])
        for ref in r.get("reference_ids") or []:
            # label only: IEDB's reference_ids and pubmed_ids are not parallel, so intersect the
            # PMIDs over every record that cites the reference; a unique survivor is the label
            pm = set(map(str, r.get("pubmed_ids") or []))
            ref_pm[ref] = ref_pm.get(ref, pm) & pm
        for a in parents(r):
            e = ev[d].setdefault(a, dict(refs=set(), tcell=False, tcell_pure=False, n_rec=0))
            e["refs"] |= refs
            e["tcell"] |= bool(r.get("tcell_ids"))
            e["tcell_pure"] |= bool(r.get("tcell_ids")) and not r.get("bcell_ids")  # post hoc, see disease_posthoc.py
            e["n_rec"] += 1

for d in DIS:
    with open(W / f"antigens_{d}{TAG}.tsv", "w") as fh:
        fh.write("accession\tgene\tn_ref\tn_ref_nonscreen\ttcell\tn_records\ttcell_pure\trefs\n")
        for a, e in sorted(ev[d].items()):
            fh.write(f"{a}\t{gene[a]}\t{len(e['refs'])}\t{len(e['refs'] - SCREEN)}\t{int(e['tcell'])}\t{e['n_rec']}\t{int(e['tcell_pure'])}\t{';'.join(map(str, sorted(e['refs'])))}\n")

ref_pmid = {k: (next(iter(v)) if len(v) == 1 else "?") for k, v in ref_pm.items()}

with open(W / f"funnel{TAG}.tsv", "w") as fh:
    fh.write("step\t" + "\t".join(f"{d}_records\t{d}_antigens" for d in DIS) + "\n")
    for step in funnel["SLE"]:
        fh.write(step + "\t" + "\t".join(f"{funnel[d][step][0]}\t{funnel[d][step][1]}" for d in DIS) + "\n")

LADDER = collections.OrderedDict([
    ("L0 >=1 positive record",           lambda e: True),
    ("L1 n_ref>=2 (PRIMARY)",             lambda e: len(e["refs"]) >= 2),
    ("L2 n_ref>=3",                       lambda e: len(e["refs"]) >= 3),
    ("L3 T-cell evidence",                lambda e: e["tcell"]),
    ("L4 n_ref>=2 AND T-cell",            lambda e: len(e["refs"]) >= 2 and e["tcell"]),
    ("L5 n_ref>=2, screens discarded",    lambda e: len(e["refs"] - SCREEN) >= 2),
])


def counted(rung, e):
    return e["refs"] - SCREEN if rung.startswith("L5") else e["refs"]


rows, retained = [], {}
for rung, ok in LADDER.items():
    n, med, top, tc = {}, {}, {}, {}
    for d in DIS:
        keep = {a: e for a, e in ev[d].items() if ok(e)}
        retained[(rung, d)] = set(keep)
        n[d] = len(keep)
        med[d] = st.median(len(counted(rung, e)) for e in keep.values()) if keep else float("nan")
        c = collections.Counter(ref for e in keep.values() for ref in counted(rung, e))
        top[d] = (max(c.values()) / len(keep)) if keep else float("nan")
        tc[d] = sum(e["tcell"] for e in keep.values()) / len(keep) if keep else float("nan")
    ratio = max(n.values()) / max(1, min(n.values()))
    c1 = ratio <= 3.0
    c2 = n["SLE"] >= 50
    c3 = all(top[d] <= 0.25 for d in DIS if n[d])
    c4 = all(med[d] <= 2 * med["SLE"] and med[d] >= med["SLE"] / 2 for d in ("RA", "T1D", "MS")) if n["SLE"] else False
    rows.append((rung, n, ratio, med, top, tc, c1, c2, c3, c4))

with open(W / f"ladder{TAG}.tsv", "w") as fh:
    fh.write("rung\t" + "\t".join(f"n_{d}" for d in DIS) + "\tmax_over_min\t"
             + "\t".join(f"medref_{d}" for d in DIS) + "\t" + "\t".join(f"topref_share_{d}" for d in DIS)
             + "\t" + "\t".join(f"tcell_share_{d}" for d in DIS) + "\tC1_size\tC2_power\tC3_screen\tC4_depth\tALL\n")
    for rung, n, ratio, med, top, tc, c1, c2, c3, c4 in rows:
        fh.write(rung + "\t" + "\t".join(str(n[d]) for d in DIS) + f"\t{ratio:.1f}\t"
                 + "\t".join(f"{med[d]:.1f}" for d in DIS) + "\t" + "\t".join(f"{top[d]:.2f}" for d in DIS)
                 + "\t" + "\t".join(f"{tc[d]:.2f}" for d in DIS)
                 + f"\t{int(c1)}\t{int(c2)}\t{int(c3)}\t{int(c4)}\t{int(c1 and c2 and c3 and c4)}\n")

print(f"== {'SINGLE-PARENT sensitivity' if SINGLE else 'main'} ==  screen-scale references (>= {SCREEN_MIN} antigens): {len(SCREEN)}")
print("\nFUNNEL (records / unique antigens, cumulative)")
for step in funnel["SLE"]:
    print(f"  {step:40s}" + "".join(f"{d}: {funnel[d][step][0]:>6}/{funnel[d][step][1]:<5}" for d in DIS))
print("\nLADDER  n antigens | max/min | median n_ref | top-reference share | T-cell share | C1 C2 C3 C4")
for rung, n, ratio, med, top, tc, c1, c2, c3, c4 in rows:
    print(f"  {rung:34s}" + " ".join(f"{d}:{n[d]:>5}" for d in DIS) + f" | {ratio:5.1f}x | "
          + "/".join(f"{med[d]:.0f}" for d in DIS) + " | " + "/".join(f"{top[d]:.2f}" for d in DIS)
          + " | " + "/".join(f"{tc[d]:.2f}" for d in DIS) + f" | {int(c1)} {int(c2)} {int(c3)} {int(c4)}"
          + ("  <-- ALL PASS" if c1 and c2 and c3 and c4 else ""))

if not SINGLE:
    print("\nDIAGNOSTIC (not a criterion): n_ref bar a disease would need to shrink to SLE's L1 size")
    target = len(retained[("L1 n_ref>=2 (PRIMARY)", "SLE")])
    for d in ("RA", "T1D", "MS"):
        for k in range(1, 400):
            if sum(len(e["refs"]) >= k for e in ev[d].values()) <= target:
                print(f"  {d}: n_ref >= {k} gives {sum(len(e['refs']) >= k for e in ev[d].values())} antigens (SLE L1 = {target})")
                break
    print("\nTOP REFERENCES per disease at L0 (reference_id [pubmed]: antigens supported / share of disease antigens)")
    for d in DIS:
        c = collections.Counter(ref for e in ev[d].values() for ref in e["refs"])
        tot = len(ev[d])
        print(f"  {d} ({tot} antigens): " + "; ".join(
            f"{ref}[{ref_pmid.get(ref, '?')}] {k} ({k/tot:.0%}){'*' if ref in SCREEN else ''}" for ref, k in c.most_common(4)))
    print("  (* = screen-scale reference)")
    print("\nOVERLAP at L1 (antigen sets)")
    S = {d: retained[("L1 n_ref>=2 (PRIMARY)", d)] for d in DIS}
    for i, a in enumerate(DIS):
        for b in DIS[i + 1:]:
            print(f"  {a} & {b}: {len(S[a] & S[b])}")
    print(f"  union of four: {len(set().union(*S.values()))}")

# self-checks: the ladder must nest, and no retained antigen may be a receptor chain or outside the reviewed set
for d in DIS:
    assert retained[("L2 n_ref>=3", d)] <= retained[("L1 n_ref>=2 (PRIMARY)", d)] <= retained[("L0 >=1 positive record", d)]
    assert retained[("L4 n_ref>=2 AND T-cell", d)] <= retained[("L3 T-cell evidence", d)]
    assert retained[("L5 n_ref>=2, screens discarded", d)] <= retained[("L1 n_ref>=2 (PRIMARY)", d)]
    assert all(a in REVIEWED and not RECEPTOR.match(gene[a]) for a in ev[d])
