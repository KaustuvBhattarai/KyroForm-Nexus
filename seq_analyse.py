#!/usr/bin/env python3
"""Sequence-channel analysis: case-vs-control contrast, low-confidence subgroup, epitope placement.

Pre-specification: work/sequence/PRESPEC.md (written before any search was run). Stdlib only.
Run after seq_search.sh:  python3 -I seq_analyse.py | tee work/sequence/results.txt
"""
import csv, collections, math, os, random, re, statistics as st, sys, pathlib

ROOT = pathlib.Path(__file__).parent
S = ROOT / "work/sequence"
D = ROOT / "data/sets"
N_PERM = int(os.environ.get("N_PERM", 10000))
N_BOOT = int(os.environ.get("N_BOOT", 10000))
N_PERM_ARM = int(os.environ.get("N_PERM_ARM", 2000))
E_PRIMARY, TIERS = 1e-5, (1e-10, 1e-5, 1e-3, 1e-1)
E_STORE = 0.1  # hits above this are discarded on load; the 1e-1 tier is the loosest reported


def tsv(path):
    with open(path) as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))


def fasta(path):
    out = {}
    for rec in ("\n" + open(path).read()).split("\n>")[1:]:
        h, *s = rec.split("\n")
        out[h.split("|")[1]] = "".join(s)
    return out


CASES, CTRLS = fasta(D / "cases.fasta"), fasta(S / "controls.fasta")
QLEN = {q: len(s) for q, s in {**CASES, **CTRLS}.items()}
STRATA = collections.defaultdict(list)
for r in tsv(D / "controls_unselected.tsv"):
    STRATA[r["matched_to_case"]].append(r["control"])
PL = {r["accession"]: r for f in ("plddt_cases.tsv", "plddt_unselected.tsv") for r in tsv(ROOT / "work/local" / f)}


def lowconf(case):
    r = PL.get(case)
    return None if r is None else (float(r["mean_plddt"]) < 75 or float(r["frac_below70"]) > 0.30)


# ---------------------------------------------------------------- hits
HIT = collections.defaultdict(list)  # query -> (target, arm, genus, qstart, qend, evalue, qcov, fident)
with open(S / "hits.m8") as fh:
    for line in fh:
        f = line.rstrip("\n").split("\t")
        e = float(f[10])
        if e <= E_STORE:
            q = f[0]  # mmseqs reports the bare UniProt accession for sp|ACC|NAME headers
            t, arm, genus = f[1], f[1].split("|")[1], f[1].split("|")[2]
            HIT[q].append((t, arm, genus, int(f[6]), int(f[7]), e, float(f[14]), float(f[2])))
TARGETS = collections.defaultdict(list)  # arm -> [(target id, genus)]
for line in open(S / "targets/targets.fasta"):
    if line[0] == ">":
        t = line[1:].strip()
        TARGETS[t.split("|")[1]].append((t, t.split("|")[2]))
print("targets per arm:", {a: len(v) for a, v in TARGETS.items()}, "genera:", {a: len({g for _, g in v}) for a, v in TARGETS.items()})


def per_query(qs, e_max=E_PRIMARY, arms=("gut",), keep=None, qcov=None):
    """qs -> (hit flag, score). qcov: None | 'global' (>=0.5) | 'local' (<0.5). score = best -log10(E) among stored hits."""
    hit, score = {}, {}
    for q in qs:
        hit[q], score[q] = False, 0.0
        for t, arm, g, qs_, qe, e, qc, fi in HIT.get(q, ()):
            if arm not in arms or (keep is not None and t not in keep):
                continue
            if qcov and (qc >= 0.5) != (qcov == "global"):
                continue
            score[q] = max(score[q], -math.log10(max(e, 1e-300)))
            if e <= e_max:
                hit[q] = True
    return hit, score


# ---------------------------------------------------------------- stratified contrast (same design as enrich.py)
def contrast(case_list, hit, score, n_perm=N_PERM, n_boot=N_BOOT, seed=0):
    Sx = []
    for c in case_list:
        ks = STRATA[c]
        if ks:
            m = [c] + ks
            h, s = [float(hit[x]) for x in m], [score[x] for x in m]
            Sx.append((h, s, sum(h), sum(s)))

    def stat(S, picks):
        ch = ck = sh = sk = 0.0
        nk = 0
        for (h, s, th, ts), p in zip(S, picks):
            ch += h[p]; ck += th - h[p]; sh += s[p]; sk += ts - s[p]; nk += len(h) - 1
        return ch / len(S) - ck / nk, sh / len(S) - sk / nk, ch, ck, nk

    obs = stat(Sx, [0] * len(Sx))
    rng = random.Random(seed)
    perm = [stat(Sx, [rng.randrange(len(h)) for h, *_ in Sx]) for _ in range(n_perm)]
    res = dict(n=len(Sx), nk=obs[4], ch=int(obs[2]), ck=int(obs[3]), rd=obs[0], dscore=obs[1],
               p_rd=(sum(abs(x[0]) >= abs(obs[0]) - 1e-12 for x in perm) + 1) / (n_perm + 1),
               p_sc=(sum(abs(x[1]) >= abs(obs[1]) - 1e-12 for x in perm) + 1) / (n_perm + 1))
    assert abs(st.mean(x[0] for x in perm)) < 0.05, "permuted labels do not give a null"
    if n_boot:
        b = [stat([Sx[rng.randrange(len(Sx))] for _ in Sx], [0] * len(Sx))[0] for _ in range(n_boot)]
        b.sort()
        res.update(lo=b[int(0.025 * n_boot)], hi=b[int(0.975 * n_boot)], se=st.pstdev(b))
    return res


def fmt(r):
    s = (f"strata {r['n']:3d} | cases {r['ch']:3d}/{r['n']} ({r['ch']/r['n']:.1%}) | controls {r['ck']:3d}/{r['nk']} ({r['ck']/r['nk']:.1%}) "
         f"| RD {r['rd']:+.4f}")
    if "lo" in r:
        s += f" [{r['lo']:+.4f}, {r['hi']:+.4f}]"
    return s + f" p={r['p_rd']:.4f} | mean(-log10 E) diff {r['dscore']:+.2f} p={r['p_sc']:.4f}"


def diff_in_diff(A, B, hit, score, n_perm=N_PERM, seed=1):
    """Interaction: RD in subgroup A minus RD in subgroup B, labels permuted within stratum."""
    def mk(L):
        out = []
        for c in L:
            if STRATA[c]:
                h = [float(hit[x]) for x in [c] + STRATA[c]]
                out.append((h, sum(h)))
        return out
    SA, SB = mk(A), mk(B)

    def rd(Sx, picks):
        ch = ck = nk = 0
        for (h, th), p in zip(Sx, picks):
            ch += h[p]; ck += th - h[p]; nk += len(h) - 1
        return ch / len(Sx) - ck / nk

    obs = rd(SA, [0] * len(SA)) - rd(SB, [0] * len(SB))
    rng = random.Random(seed)
    perm = [rd(SA, [rng.randrange(len(h)) for h, _ in SA]) - rd(SB, [rng.randrange(len(h)) for h, _ in SB]) for _ in range(n_perm)]
    return obs, (sum(abs(x) >= abs(obs) - 1e-12 for x in perm) + 1) / (n_perm + 1)


def fisher2(a, b, c, d):
    """Two-sided Fisher exact for [[a,b],[c,d]] (sum of probabilities <= observed)."""
    n, r1, c1 = a + b + c + d, a + b, a + c
    pr = lambda x: math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)
    p0 = pr(a)
    return sum(pr(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if pr(x) <= p0 * (1 + 1e-9))


# ---------------------------------------------------------------- 0. sets
case_list = [c for c in CASES if STRATA.get(c)]
lc = {c: lowconf(c) for c in CASES}
low = [c for c in case_list if lc[c] is True]
high = [c for c in case_list if lc[c] is False]
nopl = [c for c in case_list if lc[c] is None]
all_q = list(CASES) + list(CTRLS)
print(f"\n== SETS\ncases {len(CASES)}, with a matched stratum {len(case_list)}; controls {len(CTRLS)}")
print(f"cases in strata: low-confidence {len(low)}, higher-confidence {len(high)}, no pLDDT row {len(nopl)}")
print(f"all 155 cases: low-confidence {sum(v is True for v in lc.values())}, high {sum(v is False for v in lc.values())}, none {sum(v is None for v in lc.values())}")
ctl_low = [k for c in low for k in STRATA[c]]
print(f"controls inside low-confidence strata: {len(ctl_low)}; of those meeting the low-confidence criterion themselves: "
      f"{sum(lowconf(k) is True for k in ctl_low)}")
for name, L in (("low-conf cases", low), ("their controls", ctl_low)):
    print(f"  {name}: median length {st.median(QLEN[x] for x in L):.0f}, median mean-pLDDT {st.median(float(PL[x]['mean_plddt']) for x in L if x in PL):.1f}")

# ---------------------------------------------------------------- 1. primary
print("\n== 1. PRIMARY  gut-arm match at E <= 1e-5 (any local alignment)")
hit, score = per_query(all_q)
R = {}
R["all"] = contrast(case_list, hit, score)
print("ALL strata       ", fmt(R["all"]))
R["low"] = contrast(low, hit, score)
print("LOW-CONF strata  ", fmt(R["low"]))
R["high"] = contrast(high, hit, score)
print("HIGHER-CONF      ", fmt(R["high"]))
if nopl:
    print("NO-pLDDT strata  ", fmt(contrast(nopl, hit, score, n_boot=0)))
d, p = diff_in_diff(low, high, hit, score)
print(f"interaction (RD low-conf minus RD higher-conf) = {d:+.4f}, permutation p = {p:.4f}")
for k in ("all", "low", "high"):
    print(f"  bootstrap SE {k}: {R[k]['se']:.4f} -> minimum detectable risk difference at 80% power ~ {2.8*R[k]['se']:.3f}")
lo_cases, lo_ctl = [c for c in low], ctl_low
a, b = sum(hit[c] for c in lo_cases), sum(hit[k] for k in lo_ctl)
print(f"unstratified check, low-conf strata: cases {a}/{len(lo_cases)} vs controls {b}/{len(lo_ctl)}: Fisher p = {fisher2(a, len(lo_cases)-a, b, len(lo_ctl)-b):.4f}")
qlow_c = [c for c in CASES if lc[c] is True]
qlow_k = [k for k in CTRLS if lowconf(k) is True]
a, b = sum(hit[c] for c in qlow_c), sum(hit[k] for k in qlow_k)
print(f"per-query classification (ignores matching), all low-conf queries: cases {a}/{len(qlow_c)} vs controls {b}/{len(qlow_k)}: Fisher p = {fisher2(a, len(qlow_c)-a, b, len(qlow_k)-b):.4f}")

# ---------------------------------------------------------------- 2. grid
print("\n== 2. SENSITIVITY GRID (every cell reported; none promoted). RD [p]  all | low-conf")
for qc in (None, "global", "local"):
    for e in TIERS:
        h2, s2 = per_query(all_q, e_max=e, qcov=qc)
        ra, rl = contrast(case_list, h2, s2, n_perm=2000, n_boot=0), contrast(low, h2, s2, n_perm=2000, n_boot=0)
        print(f"  qcov={str(qc):6s} E<={e:g}:  all {ra['rd']:+.4f} [{ra['p_rd']:.3f}] ({ra['ch']}/{ra['n']} vs {ra['ck']}/{ra['nk']})   low {rl['rd']:+.4f} [{rl['p_rd']:.3f}] ({rl['ch']}/{rl['n']} vs {rl['ck']}/{rl['nk']})")

# ---------------------------------------------------------------- 3. target-count equalisation across arms
print("\n== 3. SPECIFICITY with EQUALISED target counts (same target subset for cases and controls)")
M = min(len(TARGETS["nongut"]), len(TARGETS["archaea"]))
print(f"equalised arm size M = {M} targets (raw: " + ", ".join(f"{a} {len(v)}" for a, v in TARGETS.items()) + ")")
for a_ in ("gut", "nongut", "archaea"):
    h_, _ = per_query(all_q, arms=(a_,))
    print(f"  RAW (unequalised) {a_:8s} {len(TARGETS[a_]):7d} targets: query hit rate cases {sum(h_[c] for c in case_list)/len(case_list):.1%}, controls {sum(h_[k] for c in case_list for k in STRATA[c])/sum(len(STRATA[c]) for c in case_list):.1%}  <- hit rate follows target count")
rng = random.Random(0)


def arm_keep(arm, d=None):
    if arm != "gut":
        return set(t for t, _ in rng.sample(TARGETS[arm], M))
    genera = sorted({g for _, g in TARGETS["gut"]})
    order = random.Random(100 + d).sample(genera, len(genera))
    pool, ng = [], 0
    for g in order:
        pool += [t for t, gg in TARGETS["gut"] if gg == g]; ng += 1
        if len(pool) >= M:
            break
    keep = set(random.Random(200 + d).sample(pool, M))
    return keep


def arm_row(label, arm, keep):
    h2, s2 = per_query(all_q, arms=(arm,), keep=keep)
    assert len(keep) == M
    ra = contrast(case_list, h2, s2, n_perm=N_PERM_ARM, n_boot=0)
    rl = contrast(low, h2, s2, n_perm=N_PERM_ARM, n_boot=0)
    print(f"  {label:10s} all: {ra['ch']}/{ra['n']} vs {ra['ck']}/{ra['nk']} RD {ra['rd']:+.4f} p={ra['p_rd']:.3f} | low: {rl['ch']}/{rl['n']} vs {rl['ck']}/{rl['nk']} RD {rl['rd']:+.4f} p={rl['p_rd']:.3f}")
    return ra["rd"], rl["rd"], ra["ch"] / ra["n"], ra["ck"] / ra["nk"]


KEEP_SETS = {"nongut": arm_keep("nongut"), "archaea": arm_keep("archaea"), **{f"gut{d:02d}": arm_keep("gut", d) for d in range(20)}}
rows = {a: arm_row(a, a, KEEP_SETS[a]) for a in ("nongut", "archaea")}
gd = [arm_row(f"gut draw{d:02d}", "gut", KEEP_SETS[f"gut{d:02d}"]) for d in range(20)]
print(f"  gut x20 draws (equalised to M): all-strata RD mean {st.mean(x[0] for x in gd):+.4f} (range {min(x[0] for x in gd):+.4f}..{max(x[0] for x in gd):+.4f}); "
      f"low-conf RD mean {st.mean(x[1] for x in gd):+.4f} (range {min(x[1] for x in gd):+.4f}..{max(x[1] for x in gd):+.4f}); "
      f"case hit rate {st.mean(x[2] for x in gd):.3f}, control hit rate {st.mean(x[3] for x in gd):.3f}")

# ---------------------------------------------------------------- 4. composition: genus spread, taxonomic restriction, length, low complexity
print("\n== 4. COMPOSITION CHECKS")
gen_n = collections.Counter(g for _, g in TARGETS["gut"])
print("gut arm: top genera by target count:", ", ".join(f"{g} {n}" for g, n in gen_n.most_common(5)), f"| share of top 5 = {sum(n for _, n in gen_n.most_common(5))/len(TARGETS['gut']):.1%}")
breadth = {}
for q in all_q:
    gs = {g for t, arm, g, qs_, qe, e, qc, fi in HIT.get(q, ()) if arm == "gut" and e <= E_PRIMARY}
    breadth[q] = len(gs)
n_gen_gut = len(gen_n)
for name, L in (("cases", case_list), ("controls", [k for c in case_list for k in STRATA[c]])):
    b = [breadth[q] for q in L if breadth[q]]
    print(f"  {name}: queries with a match {len(b)}/{len(L)}; of those, median genera hit {st.median(b):.0f}/{n_gen_gut}, "
          f"hit <=10% of gut genera (taxonomically restricted) {sum(x <= 0.1*n_gen_gut for x in b)}, >=90% (universal) {sum(x >= 0.9*n_gen_gut for x in b)}")
restr = {q: (0 < breadth[q] <= 0.1 * n_gen_gut) for q in all_q}
print("  taxonomically-restricted match (1 to 11 genera), stratified contrast, all strata :", fmt(contrast(case_list, restr, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))
print("  taxonomically-restricted match, low-conf strata                          :", fmt(contrast(low, restr, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))
top_g = collections.Counter(g for c in case_list for t, arm, g, qs_, qe, e, qc, fi in HIT.get(c, ()) if arm == "gut" and e <= E_PRIMARY)
print("  genera receiving most case hits (E<=1e-5):", ", ".join(f"{g} {n}" for g, n in top_g.most_common(6)))


def lc_frac(seq, w=12, thr=2.2):
    flag = [False] * len(seq)
    for i in range(max(1, len(seq) - w + 1)):
        win = seq[i:i + w]
        c = collections.Counter(win)
        ent = -sum(v / len(win) * math.log2(v / len(win)) for v in c.values())
        if ent < thr:
            for j in range(i, i + len(win)):
                flag[j] = True
    return sum(flag) / len(seq), flag


LCF = {q: lc_frac(s)[0] for q, s in {**CASES, **CTRLS}.items()}
zero = {q: False for q in all_q}
r = contrast(case_list, zero, LCF, n_perm=N_PERM, n_boot=0)
print(f"  low-complexity fraction (12-mer entropy < 2.2 bits), cases minus matched controls: {r['dscore']:+.4f}, p={r['p_sc']:.4f}")
r = contrast(low, zero, LCF, n_perm=N_PERM, n_boot=0)
print(f"    same, low-conf strata only: {r['dscore']:+.4f}, p={r['p_sc']:.4f}")
for name, L in (("cases", case_list), ("controls", [k for c in case_list for k in STRATA[c]]), ("low-conf cases", low), ("their controls", ctl_low)):
    print(f"  median query length {name}: {st.median(QLEN[x] for x in L):.0f}; mean low-complexity fraction {st.mean(LCF[x] for x in L):.3f}")

# ---------------------------------------------------------------- 5. epitopes
print("\n== 5. EPITOPE PLACEMENT (cases only; epitopes exist only for cases)")
EPI = collections.defaultdict(set)
for r in tsv(D / "epitopes_sle.tsv"):
    if r["accession"] in CASES:
        assert 1 <= int(r["start"]) <= int(r["end"]) <= QLEN[r["accession"]]
        EPI[r["accession"]].add((int(r["start"]), int(r["end"])))
def bits(intervals):
    m = 0
    for a, b in intervals:
        m |= ((1 << (b - a + 1)) - 1) << (a - 1)
    return m


def rot(m, k, L):
    return ((m << k) | (m >> (L - k))) & ((1 << L) - 1)


def epitope_test(cs, e_max, qcov=None, n_perm=N_PERM, seed=2, quiet=False, getter=None):
    prot = []
    for c in cs:
        if c not in EPI:
            continue
        iv = getter(c) if getter else [(qs_, qe) for t, arm, g, qs_, qe, e, qc, fi in HIT.get(c, ()) if arm == "gut" and e <= e_max and (not qcov or (qc >= 0.5) == (qcov == "global"))]
        if iv:
            H, E, L = bits(iv), bits(EPI[c]), QLEN[c]
            prot.append((c, H, E, L, H.bit_count() / L))
    out = {}
    for label, sub in (("all", prot), ("powered (hits cover <50% of chain)", [p for p in prot if p[4] < 0.5]), ("unpowered (>=50%)", [p for p in prot if p[4] >= 0.5])):
        if not sub:
            out[label] = None
            continue
        obs = sum((H & E).bit_count() for _, H, E, _, _ in sub) / sum(E.bit_count() for _, _, E, _, _ in sub)
        rg = random.Random(seed)
        null = []
        for _ in range(n_perm):
            null.append(sum((rot(H, rg.randrange(L), L) & E).bit_count() for _, H, E, L, _ in sub) / sum(E.bit_count() for _, _, E, _, _ in sub))
        mu = st.mean(null)
        out[label] = (len(sub), obs, mu, (sum(x >= obs - 1e-12 for x in null) + 1) / (n_perm + 1), (sum(x <= obs + 1e-12 for x in null) + 1) / (n_perm + 1))
        if not quiet:
            print(f"    {label:38s} proteins {len(sub):3d}: epitope residues covered by a match {obs:.3f} vs shifted-null {mu:.3f}; p(greater)={out[label][3]:.4f} p(less)={out[label][4]:.4f}")
    return out, prot


# self-check: if the hit mask IS the epitope mask the test must scream; a rotated copy must not
_L = 300; _E = bits([(100, 110), (200, 215)])
_obs = (_E & _E).bit_count() / _E.bit_count()
_null = [(rot(_E, random.Random(i).randrange(_L), _L) & _E).bit_count() / _E.bit_count() for i in range(2000)]
assert _obs == 1.0 and sum(x >= _obs for x in _null) / 2000 < 0.01, "epitope test cannot detect planted overlap"
print(f"  placed epitopes: {sum(len(v) for v in EPI.values())} unique spans over {len(EPI)} case antigens (self-check passed: planted overlap detected)")
for e_max, qc in ((1e-5, None), (1e-3, None), (1e-5, "local"), (1e-3, "local")):
    print(f"  gut-arm hits E<={e_max:g}, qcov={qc}: ALL cases")
    epitope_test(list(CASES), e_max, qc)
    print(f"  gut-arm hits E<={e_max:g}, qcov={qc}: LOW-CONFIDENCE cases (all 155-case flag)")
    epitope_test([c for c in CASES if lc[c] is True], e_max, qc)

# epitope-overlapping local hits table
with open(S / "epitope_hits.tsv", "w") as fh:
    fh.write("case\tlowconf\tqlen\tqstart\tqend\tqcov\tevalue\tfident\tarm\tgenus\ttarget\tepitope_residues_in_block\tn_epitopes_overlapped\n")
    n = 0
    for c in CASES:
        for t, arm, g, qs_, qe, e, qc, fi in HIT.get(c, ()):
            if arm == "gut" and e <= 1e-3 and c in EPI:
                ov = [(a, b) for a, b in EPI[c] if a <= qe and b >= qs_]
                if ov:
                    n += 1
                    fh.write(f"{c}\t{lc[c]}\t{QLEN[c]}\t{qs_}\t{qe}\t{qc:.2f}\t{e:.2g}\t{fi:.3f}\t{arm}\t{g}\t{t}\t{(bits([(qs_, qe)]) & bits(EPI[c])).bit_count()}\t{len(ov)}\n")
print(f"  epitope-overlapping gut-arm alignments at E<=1e-3: {n} (listed in epitope_hits.tsv)")

# ---------------------------------------------------------------- 6. relation to the structural channel
print("\n== 6. RELATION TO THE STRUCTURAL CHANNEL (gate: bacterial hit, TM>0.6, E<1e-9, from work/local/*.m8)")


GUT_GENERA = set((D / "gut_genera_prevalent.txt").read_text().split())


def struct_gate(path, gut_only=False):
    g = set()
    with open(path) as fh:
        for line in fh:
            f = line.split("\t")
            if "_Bacteria" in f[10] and float(f[6]) > 0.6 and float(f[4]) < 1e-9:
                if not gut_only or any(x.startswith("g_") and x[2:] in GUT_GENERA for x in f[10].split(";")):
                    g.add(f[0])
    return g


SG = struct_gate(ROOT / "work/local/cases_sp2.m8") | struct_gate(ROOT / "work/local/unsel_sp.m8")
SGG = struct_gate(ROOT / "work/local/cases_sp2.m8", True) | struct_gate(ROOT / "work/local/unsel_sp.m8", True)
sgg = {q: (q in SGG) for q in all_q}
print(f"  GUT-ONLY structural gate (what enrich.py GUT_ONLY=1 scores): cases {sum(sgg[c] for c in case_list)}/{len(case_list)}, "
      f"controls {sum(sgg[k] for c in case_list for k in STRATA[c])}/{sum(len(STRATA[c]) for c in case_list)}; "
      f"low-conf cases {sum(sgg[c] for c in low)}/{len(low)}; sequence-only vs gut-only structure in low-conf: "
      f"{sum(hit[c] and not sgg[c] for c in low)} cases have a sequence match and no gut-only structural hit")
print("  STRUCTURAL gut-only, all strata :", fmt(contrast(case_list, sgg, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))
print("  STRUCTURAL gut-only, low-conf   :", fmt(contrast(low, sgg, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))
have_struct = {c for c in CASES if c in PL} | {k for k in CTRLS if k in PL}
sg = {q: (q in SG) for q in all_q}
print(f"  structural-gate hits reproduced: cases {sum(sg[c] for c in case_list)}/{len(case_list)} strata (enrichment_unselected.txt reports 32/144 on its 144 strata)")
for name, L in (("low-conf cases", low), ("higher-conf cases", high)):
    ctl = [k for c in L for k in STRATA[c]]
    print(f"  {name} (n={len(L)}): structural gate {sum(sg[c] for c in L)}/{len(L)} | sequence match {sum(hit[c] for c in L)}/{len(L)} | "
          f"both {sum(sg[c] and hit[c] for c in L)} | sequence only {sum(hit[c] and not sg[c] for c in L)} | structure only {sum(sg[c] and not hit[c] for c in L)} | "
          f"controls: structural {sum(sg[k] for k in ctl)}/{len(ctl)}, sequence {sum(hit[k] for k in ctl)}/{len(ctl)}")
r = contrast(low, sg, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)
print("  STRUCTURAL channel in the low-confidence strata:", fmt(r))
union = {q: sg[q] or hit[q] for q in all_q}
print("  UNION of channels, all strata :", fmt(contrast(case_list, union, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))
print("  UNION of channels, low-conf   :", fmt(contrast(low, union, {q: 0.0 for q in all_q}, n_perm=N_PERM, n_boot=N_BOOT)))

# ---------------------------------------------------------------- 7. named antigens + recall checks
print("\n== 7. NAMED ANTIGENS AND RECALL CHECKS")
for q, name in (("P14678", "SmB/B'"), ("P05455", "La/SSB"), ("P10155", "Ro60"), ("P01308", "insulin (recall check; not in any statistic)")):
    hs = sorted(HIT.get(q, ()), key=lambda x: x[5])
    n5 = sum(1 for x in hs if x[1] == "gut" and x[5] <= E_PRIMARY)
    print(f"  {name} {q} (len {QLEN.get(q, 110)}): gut-arm hits E<=1e-5: {n5}; best 3 overall:",
          "; ".join(f"{x[2]} {x[1]} E={x[5]:.2g} q{x[3]}-{x[4]} id{x[7]:.2f}" for x in hs[:3]) or "none <= 0.1")

# ---------------------------------------------------------------- 7b. named antigens (sequence + structure) and the cases with no pLDDT row
print("\n== 7b. CASES WITH NO pLDDT ROW (outside every stratum; structural channel had no structure for them)")
for c in CASES:
    if lc[c] is None:
        gs = {g for t, arm, g, qs_, qe, e, qc, fi in HIT.get(c, ()) if arm == "gut" and e <= E_PRIMARY}
        print(f"  {c} len {QLEN[c]}: gut-arm match at E<=1e-5: {hit[c]} (genera {len(gs)}); has placed epitopes: {c in EPI}")
print("  SLE serology antigens in the case set (sequence channel; E from MMseqs -s 7.5, gut arm unless stated):")
for q, name in (("P14678", "SmB/B'"), ("P62314", "SmD1"), ("P62316", "SmD2"), ("P62318", "SmD3"), ("P62304", "SmE"), ("P62306", "SmF"), ("P62308", "SmG"),
                ("P05455", "La/SSB"), ("P10155", "Ro60"), ("P19474", "Ro52/TRIM21"), ("P08621", "U1-70K"), ("P09012", "U1A"), ("P09234", "U1C")):
    if q not in CASES:
        print(f"    {name} {q}: not in the case set"); continue
    best = min((x for x in HIT.get(q, ()) if x[1] == "gut"), key=lambda x: x[5], default=None)
    anyb = min((x for x in HIT.get(q, ())), key=lambda x: x[5], default=None)
    pl = PL.get(q, {})
    print(f"    {name:12s} {q} len {QLEN[q]:4d} pLDDT {pl.get('mean_plddt', 'NA'):>6s} <70: {pl.get('frac_below70', 'NA'):>6s} lowconf={lc[q]} epitope spans {len(EPI.get(q, ()))}: "
          f"gut best E {best[5]:.2g} ({best[2]})" if best else
          f"    {name:12s} {q} len {QLEN[q]:4d} pLDDT {pl.get('mean_plddt', 'NA'):>6s} <70: {pl.get('frac_below70', 'NA'):>6s} lowconf={lc[q]} epitope spans {len(EPI.get(q, ()))}: no gut hit at E<=0.1"
          , f"| any-arm best {anyb[5]:.2g} ({anyb[1]} {anyb[2]})" if anyb else "| no hit in any arm at E<=0.1")

# ---------------------------------------------------------------- 8. exact shared k-mers (post-hoc complement, see PRESPEC addendum)
print("\n== 8. EXACT SHARED k-mers vs gut-arm targets (POST-HOC; primary k=8, low-complexity k-mers excluded)")
KH = {k: collections.defaultdict(list) for k in (7, 8, 9)}
with open(S / "kmer_hits.tsv") as fh:
    next(fh)
    for line in fh:
        k, q, pos, t, arm, g, l = line.rstrip("\n").split("\t")
        KH[int(k)][q].append((int(pos), t, arm, g, int(l)))
Z = {q: 0.0 for q in all_q}


def kmer_pq(k, arms=("gut",), keep=None, lc_ok=False):
    return {q: any(a in arms and (keep is None or t in keep) and (lc_ok or not l) for _, t, a, _, l in KH[k].get(q, ())) for q in all_q}


kh = kmer_pq(8)
print("  PRIMARY k=8 all strata   ", fmt(contrast(case_list, kh, Z)))
print("  PRIMARY k=8 low-conf     ", fmt(contrast(low, kh, Z)))
print("  PRIMARY k=8 higher-conf  ", fmt(contrast(high, kh, Z)))
d, p = diff_in_diff(low, high, kh, Z)
print(f"  interaction (RD low minus RD higher-conf) = {d:+.4f}, p = {p:.4f}")
print("  grid (RD [p]; all strata | low-conf):")
for k in (7, 8, 9):
    for lc_ok in (False, True):
        h2 = kmer_pq(k, lc_ok=lc_ok)
        ra, rl = contrast(case_list, h2, Z, n_perm=2000, n_boot=0), contrast(low, h2, Z, n_perm=2000, n_boot=0)
        print(f"    k={k} low-complexity {'admitted' if lc_ok else 'excluded'}: all {ra['rd']:+.4f} [{ra['p_rd']:.3f}] ({ra['ch']}/{ra['n']} vs {ra['ck']}/{ra['nk']})   low {rl['rd']:+.4f} [{rl['p_rd']:.3f}] ({rl['ch']}/{rl['n']} vs {rl['ck']}/{rl['nk']})")
def kmer_arm_report(k, lc_ok):
    print(f"  equalised to M={M} targets, k={k}, low-complexity {'admitted' if lc_ok else 'excluded'} (RD [p]; all | low-conf):")
    for a_ in ("nongut", "archaea"):
        h2 = kmer_pq(k, arms=(a_,), keep=KEEP_SETS[a_], lc_ok=lc_ok)
        ra, rl = contrast(case_list, h2, Z, n_perm=N_PERM_ARM, n_boot=0), contrast(low, h2, Z, n_perm=N_PERM_ARM, n_boot=0)
        print(f"    {a_:8s} all {ra['ch']}/{ra['n']} vs {ra['ck']}/{ra['nk']} RD {ra['rd']:+.4f} [{ra['p_rd']:.3f}] | low {rl['ch']}/{rl['n']} vs {rl['ck']}/{rl['nk']} RD {rl['rd']:+.4f} [{rl['p_rd']:.3f}]")
    gk = []
    for d_ in range(20):
        h2 = kmer_pq(k, keep=KEEP_SETS[f"gut{d_:02d}"], lc_ok=lc_ok)
        ra, rl = contrast(case_list, h2, Z, n_perm=N_PERM_ARM, n_boot=0), contrast(low, h2, Z, n_perm=N_PERM_ARM, n_boot=0)
        gk.append((ra["rd"], rl["rd"], ra["ch"] / ra["n"], ra["ck"] / ra["nk"], ra["p_rd"], rl["p_rd"]))
    print(f"    gut x20 draws: all RD mean {st.mean(x[0] for x in gk):+.4f} ({min(x[0] for x in gk):+.4f}..{max(x[0] for x in gk):+.4f}, nominal p<0.05 in {sum(x[4] < .05 for x in gk)}/20); "
          f"low-conf RD mean {st.mean(x[1] for x in gk):+.4f} ({min(x[1] for x in gk):+.4f}..{max(x[1] for x in gk):+.4f}, nominal p<0.05 in {sum(x[5] < .05 for x in gk)}/20); "
          f"case rate {st.mean(x[2] for x in gk):.3f} control rate {st.mean(x[3] for x in gk):.3f}")


for k_, lc_ in ((8, False), (9, False), (9, True)):
    kmer_arm_report(k_, lc_)

print("  CEILING: k=7 matches every query and k=8 matches ~94%, so the pre-specified k=8 binary statistic has no room to move. Continuous coverage")
print("  (fraction of query residues inside a shared k-mer, mean difference case minus matched control; added post hoc to get round the ceiling):")
for k_, lc_ in ((8, False), (8, True), (9, False), (9, True)):
    cv = {q: bits([(pos, pos + k_ - 1) for pos, t, a, g, l in KH[k_].get(q, ()) if a == "gut" and (lc_ or not l)]).bit_count() / QLEN[q] for q in all_q}
    ra, rl = contrast(case_list, {q: False for q in all_q}, cv, n_perm=5000, n_boot=0), contrast(low, {q: False for q in all_q}, cv, n_perm=5000, n_boot=0)
    print(f"    k={k_} LC {'admitted' if lc_ else 'excluded'}: all {ra['dscore']:+.4f} [p={ra['p_sc']:.3f}] | low-conf {rl['dscore']:+.4f} [p={rl['p_sc']:.3f}]")


def lc_bin(x):
    return 0 if x < 0.05 else 1 if x < 0.15 else 2 if x < 0.30 else 3


def lc_adjusted(cs, hd, n_perm=N_PERM, seed=3):
    """Risk difference standardised over low-complexity-fraction bins; labels permuted within bin (matching on LC instead of the original strata)."""
    bins = collections.defaultdict(list)
    for c in cs:
        if STRATA[c]:
            bins[lc_bin(LCF[c])].append((c, 1))
            for k_ in STRATA[c]:
                bins[lc_bin(LCF[k_])].append((k_, 0))
    bins = {b: v for b, v in bins.items() if any(x[1] for x in v) and any(not x[1] for x in v)}
    ncase = sum(sum(x[1] for x in v) for v in bins.values())

    def stat(lab):
        tot = 0.0
        for b, v in bins.items():
            hc = [hd[q] for (q, _), l in zip(v, lab[b]) if l]
            hk = [hd[q] for (q, _), l in zip(v, lab[b]) if not l]
            tot += len(hc) / ncase * (sum(hc) / len(hc) - sum(hk) / len(hk))
        return tot
    obs = stat({b: [x[1] for x in v] for b, v in bins.items()})
    rg, null = random.Random(seed), []
    for _ in range(n_perm):
        lab = {}
        for b, v in bins.items():
            l = [x[1] for x in v]; rg.shuffle(l); lab[b] = l
        null.append(stat(lab))
    return obs, (sum(abs(x) >= abs(obs) - 1e-12 for x in null) + 1) / (n_perm + 1), {b: len(v) for b, v in bins.items()}


print("  (continuous coverage, LC-bin-standardised mean difference; within-bin permutation):")
for k_, lc_ in ((8, True), (9, True), (8, False), (9, False)):
    cv = {q: bits([(pos, pos + k_ - 1) for pos, t, a, g, l in KH[k_].get(q, ()) if a == "gut" and (lc_ or not l)]).bit_count() / QLEN[q] for q in all_q}
    ra, rl = lc_adjusted(case_list, cv, n_perm=5000), lc_adjusted(low, cv, n_perm=5000)
    print(f"    k={k_} LC {'admitted' if lc_ else 'excluded'}: all {ra[0]:+.4f} [p={ra[1]:.3f}] | low-conf {rl[0]:+.4f} [p={rl[1]:.3f}]")
print("  ARTEFACT TEST for the one nominal result (k=9, low-complexity admitted): is it composition?")
h9 = kmer_pq(9, lc_ok=True)
print("   cases carry more low-complexity sequence than their matched controls (section 4). Hit rate by low-complexity-fraction bin, k=9 LC admitted:")
for b in range(4):
    cq = [c for c in case_list if lc_bin(LCF[c]) == b]; kq = [k_ for c in case_list for k_ in STRATA[c] if lc_bin(LCF[k_]) == b]
    print(f"    LC bin {b} ({('<0.05', '0.05-0.15', '0.15-0.30', '>=0.30')[b]}): cases {sum(h9[q] for q in cq)}/{len(cq)} ({sum(h9[q] for q in cq)/max(1,len(cq)):.0%}), controls {sum(h9[q] for q in kq)}/{len(kq)} ({sum(h9[q] for q in kq)/max(1,len(kq)):.0%})")
for name, cs in (("all strata", case_list), ("low-conf strata", low)):
    o, pv, nb = lc_adjusted(cs, h9)
    print(f"   LC-bin-standardised RD, k=9 LC admitted, {name}: {o:+.4f}, within-bin permutation p = {pv:.4f} (bin sizes {nb})")
    o, pv, nb = lc_adjusted(cs, kmer_pq(9))
    print(f"   LC-bin-standardised RD, k=9 LC excluded, {name}: {o:+.4f}, within-bin permutation p = {pv:.4f}")
bl = [len({pos for pos, t, a, g, l in KH[8].get(k_, ()) if a == "gut" and not l}) / (QLEN[k_] - 7) for k_ in CTRLS]
print(f"  baseline for a single protein: fraction of 8-mer start positions with a non-LC gut-arm exact match, controls mean {st.mean(bl):.3f} (median {st.median(bl):.3f}, 90th pct {sorted(bl)[int(.9*len(bl))]:.3f})")
for q, name in (("P14678", "SmB/B'"), ("P05455", "La/SSB"), ("P10155", "Ro60")):
    print(f"    {name}: {len({pos for pos, t, a, g, l in KH[8].get(q, ()) if a == 'gut' and not l}) / (QLEN[q] - 7):.3f}")
print("  k-mer coverage of PLACED EPITOPE residues vs rotated null (cases only):")
for k, lc_ok in ((8, False), (8, True), (7, False), (9, False)):
    gt = lambda c, k=k, lc_ok=lc_ok: [(pos, pos + k - 1) for pos, t, a, g, l in KH[k].get(c, ()) if a == "gut" and (lc_ok or not l)]
    print(f"   k={k} low-complexity {'admitted' if lc_ok else 'excluded'}: ALL cases")
    epitope_test(list(CASES), None, getter=gt)
    print(f"   k={k} low-complexity {'admitted' if lc_ok else 'excluded'}: LOW-CONFIDENCE cases")
    epitope_test([c for c in CASES if lc[c] is True], None, getter=gt)
for q, name in (("P14678", "SmB/B'"), ("P05455", "La/SSB"), ("P10155", "Ro60")):
    nl = {pos for pos, t, a, g, l in KH[8].get(q, ()) if a == "gut" and not l}
    ya = {pos for pos, t, a, g, l in KH[8].get(q, ()) if a == "gut"}
    epi_res = bits(EPI.get(q, ()))
    print(f"  {name} {q}: query 8-mer start positions with a gut-arm exact match: {len(nl)} (non-LC), {len(ya)} (incl. LC); of non-LC, starting inside a placed epitope: "
          f"{sum(bool(epi_res >> (x - 1) & 1) for x in nl)}")

# ---------------------------------------------------------------- 9. recall checks on literature pairs
print("\n== 9. RECALL CHECKS ON LITERATURE PAIRS")
ident = lambda a, b: sum(x == y for x, y in zip(a, b))
pep = "FLLAVDVSASM"  # Ro60 371-381 (vWA), Szymula 2014 (T-cell epitope, murine); RESULT.md says B. fragilis BatA contains it exactly
assert CASES["P10155"][370:381] == pep
occ = []
seqs_t = {}
for rec in ("\n" + (S / "targets/targets.fasta").read_text()).split("\n>")[1:]:
    h, sq = rec.split("\n")[:2]
    if h.split("|")[3] in ("UP000000566", "UP000001414"):
        seqs_t[h.split("|")[0]] = sq
    if pep in sq:
        occ.append(h)
print(f"  Ro60 371-381 {pep}: exact 11-mer present in {len(occ)} targets of {sum(len(v) for v in TARGETS.values())}: " + (", ".join(f"{h.split('|')[0]} ({h.split('|')[1]} {h.split('|')[2]})" for h in occ[:8]) or "none"))
for k in (7, 8, 9):
    ts = {(t.split("|")[1], t.split("|")[2]) for pos, t, a, g, l in KH[k].get("P10155", ()) if 371 <= pos and pos + k - 1 <= 381 and a == "gut"}
    print(f"  Ro60 k={k}-mers fully inside 371-381 matched in gut-arm genera: {len(ts)} ({', '.join(sorted(g for _, g in ts)[:8])})")
bat = fasta(S / "batA.fasta")
for acc_, sq in bat.items():
    w = sorted(((ident(pep, sq[i:i + 11]), i) for i in range(len(sq) - 10)), reverse=True)[0]
    print(f"  B. fragilis BatA {acc_}: contains {pep} exactly: {pep in sq}; best 11-mer window residues {w[1] + 1}-{w[1] + 11} {sq[w[1]:w[1] + 11]} shares {w[0]}/11 positions with it")
full_res = sum(len(l.strip()) for l in open(S / "targets/targets.fasta") if l[0] != ">")
mini_res = sum(len(v) for v in bat.values())
for line in open(S / "recall_batA.m8"):
    f = line.split("\t")
    if f[1] == "Q5LCG4":
        print(f"  MMseqs2 -s 7.5 {f[0]} vs BatA: id {float(f[2]):.2f} over {f[3]} aa, bits {f[9]}, E {float(f[8]):.3g} in a {mini_res}-residue database = ~{float(f[8]) * full_res / mini_res:.3g} scaled to the {full_res/1e6:.0f}M-residue target set")

ins = fasta(S / "insulin.fasta")["P01308"]
bpep = ins[32:47]
assert bpep == "SHLVEALYLVCGERG", bpep
h_ = seqs_t["A6LD70"]
print(f"  insulin B:9-23 {bpep} vs P. distasonis ATCC 8503 hypoxanthine PRT A6LD70 residues 4-18 {h_[3:18]}: {ident(bpep, h_[3:18])}/15 identical")


def best_window(sq):
    return max((ident(bpep, sq[i:i + 15]) for i in range(len(sq) - 14)), default=0)


bwP = {a: best_window(sq) for a, sq in seqs_t.items()}
vals = sorted(bwP.values(), reverse=True)
print(f"  best ungapped 15-mer identity to insB:9-23 over {len(vals)} proteins (P. distasonis + B. theta): max {vals[0]}/15, "
      f"A6LD70 best window {bwP['A6LD70']}/15 (rank {1 + sum(v > bwP['A6LD70'] for v in vals)} of {len(vals)}); proteins with >= {bwP['A6LD70']}/15: {sum(v >= bwP['A6LD70'] for v in vals)}")
mm_hit = [x for x in HIT.get("P01308", ()) if x[0].split("|")[0] == "A6LD70"]
print(f"  MMseqs2 -s 7.5, E<=0.1: insulin vs A6LD70 alignments: {len(mm_hit)}; any insulin gut-arm hit at E<=0.1: {sum(1 for x in HIT.get('P01308', ()) if x[1] == 'gut')}")

# ---------------------------------------------------------------- per-query table
with open(S / "per_query.tsv", "w") as fh:
    fh.write("query\tset\tstratum_case\tmean_plddt\tfrac_below70\tlowconf_case\tqlen\tlc_frac\thit_E1e-10\thit_E1e-5\thit_E1e-3\tbest_score\tn_gut_genera_E1e-5\tstructural_gate\n")
    h10, _ = per_query(all_q, 1e-10); h3, _ = per_query(all_q, 1e-3)
    for q in all_q:
        strat = q if q in CASES else next((c for c, ks in STRATA.items() if q in ks), "")
        p = PL.get(q, {})
        fh.write(f"{q}\t{'case' if q in CASES else 'control'}\t{strat}\t{p.get('mean_plddt', '')}\t{p.get('frac_below70', '')}\t{lc.get(strat, '')}\t{QLEN[q]}\t{LCF[q]:.3f}\t{int(h10[q])}\t{int(hit[q])}\t{int(h3[q])}\t{score[q]:.1f}\t{breadth[q]}\t{int(sg[q])}\n")
print("\nwrote per_query.tsv, epitope_hits.tsv")
