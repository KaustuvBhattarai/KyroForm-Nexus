#!/usr/bin/env python3
"""Case-vs-control enrichment of bacterial structural similarity. Stratified permutation test.

Pre-specified and committed 21 Dec 2026, BEFORE any control search had been run, so the test could
not be chosen to suit the answer.

Design. Controls are matched 1:3 to cases on primary subcellular compartment and length, so the
unit of analysis is the matched stratum (one case + up to three controls), and labels are permuted
*within* strata. Permuting globally would discard the matching and inflate significance.

Statistics, in order of precedence:
  primary    risk difference in P(query has a bacterial hit with TM > TM_MIN and E < E_MAX)
  secondary  mean difference in best bacterial TM-score (0 when a query has no bacterial hit)
Both get a two-sided stratified permutation p-value and a bootstrap CI resampling whole strata.

shortcut: thresholds TM>0.60 / E<1e-9 are inherited from the Ro60 gate and are not themselves
validated; the secondary statistic is threshold-free, so report both and say when they disagree.
"""
import csv, random, statistics as st, sys, collections

M8_CASE, M8_CTRL, MATCH, OUT = sys.argv[1:5]
import os
TM_MIN = float(os.environ.get("TM_MIN", 0.60))
E_MAX = float(os.environ.get("E_MAX", 1e-9))
N_PERM = int(os.environ.get("N_PERM", 10000))
N_BOOT, SEED = int(os.environ.get("N_BOOT", 10000)), 0
# DOMAIN lets the identical test run against archaea or eukaryotes. If a "mimicry" enrichment is
# the same size against archaea, it is conservation, not commensal mimicry.
DOMAIN = os.environ.get("DOMAIN", "Bacteria")
# The database holds 90,798 bacterial targets against 5,639 archaeal, so a bacterial search gets 16x
# more chances to clear any threshold. TARGET_SUBSAMPLE equalises that before comparing domains:
# it restricts scoring to a fixed random subset of targets, the same subset for cases and controls.
SUBSAMPLE = int(os.environ.get("TARGET_SUBSAMPLE", 0))
# GUT_ONLY restricts hits to genera the UHGG human-gut catalogue says are prevalent. Without it the
# statistic answers "does this protein have ANY bacterial lookalike", which is a different question
# from the one the study asks -- and 81% of counted hits are non-gut lab strains and pathogens.
GUT_ONLY = os.environ.get("GUT_ONLY", "") == "1"
GUT = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data/sets/gut_genera_prevalent.txt")).read().split()) if GUT_ONLY else None


def in_gut(lineage):
    for part in lineage.split(";"):
        if part.startswith("g_") and part[2:] in GUT:
            return True
    return False


def domain_targets(paths):
    t = set()
    for path in paths:
        for line in open(path):
            f = line.rstrip("\n").split("\t")
            if "_" + DOMAIN in f[10] and not (DOMAIN == "Eukaryota" and "Homo sapiens" in f[10]):
                t.add(f[1])
    return t


def per_query(path):
    """query -> (has gate-level bacterial hit, best bacterial TM at any E)."""
    hit, tm = collections.defaultdict(bool), collections.defaultdict(float)
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if "_" + DOMAIN not in f[10]:
                continue
            if DOMAIN == "Eukaryota" and "Homo sapiens" in f[10]:
                continue
            if GUT_ONLY and not in_gut(f[10]):
                continue
            if KEEP is not None and f[1] not in KEEP:
                continue
            q, e, t = f[0], float(f[4]), float(f[6])
            tm[q] = max(tm[q], t)
            if t > TM_MIN and e < E_MAX:
                hit[q] = True
    return hit, tm


KEEP = None
if SUBSAMPLE:
    allt = sorted(domain_targets([M8_CASE, M8_CTRL]))
    KEEP = set(random.Random(SEED).sample(allt, min(SUBSAMPLE, len(allt))))
    print(f"target subsample: {len(KEEP)} of {len(allt)} {DOMAIN} targets (seed {SEED})")

hit_c, tm_c = per_query(M8_CASE)
hit_k, tm_k = per_query(M8_CTRL)

# Rebuild the strata from the matching table; keep only strata with the case and >=1 control present.
strata = collections.defaultdict(list)
with open(MATCH) as fh:
    for row in csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"):
        strata[row["matched_to_case"]].append(row["control"])

present_case = set(tm_c) | set(hit_c)
present_ctrl = set(tm_k) | set(hit_k)
S = []
for case, ctrls in strata.items():
    ks = [k for k in ctrls if k in present_ctrl]
    if case in present_case and ks:
        S.append((case, ks))

if not S:
    sys.exit("no usable strata -- are the .m8 files from the right query sets?")


def stat(labels):
    """labels[i] = index within stratum i that plays the 'case' role."""
    ch = ck = th = tk = 0.0
    nc = nk = 0
    for (case, ks), pick in zip(S, labels):
        members = [case] + ks
        c = members[pick]
        for m in members:
            h = hit_c.get(m, False) or hit_k.get(m, False)
            t = max(tm_c.get(m, 0.0), tm_k.get(m, 0.0))
            if m == c:
                ch += h; th += t; nc += 1
            else:
                ck += h; tk += t; nk += 1
    return (ch / nc - ck / nk, th / nc - tk / nk)


obs = stat([0] * len(S))
rng = random.Random(SEED)
perm = [stat([rng.randrange(len(ks) + 1) for _, ks in S]) for _ in range(N_PERM)]
p_rd = (sum(1 for x in perm if abs(x[0]) >= abs(obs[0])) + 1) / (N_PERM + 1)
p_tm = (sum(1 for x in perm if abs(x[1]) >= abs(obs[1])) + 1) / (N_PERM + 1)

boot = []
S_all = S
for _ in range(N_BOOT):
    S = [S_all[rng.randrange(len(S_all))] for _ in S_all]
    boot.append(stat([0] * len(S)))
S = S_all
ci = lambda i: (st.quantiles([b[i] for b in boot], n=40)[0], st.quantiles([b[i] for b in boot], n=40)[-1])

n_case = len(S)
n_ctrl = sum(len(k) for _, k in S)
lines = [
    f"strata: {n_case}   cases: {n_case}   controls: {n_ctrl}",
    f"gate: {'GUT-RESIDENT ' if GUT_ONLY else ''}{DOMAIN} hit with TM > {TM_MIN} and E < {E_MAX:g}",
    f"cases with a gate-level bacterial hit:    {sum(hit_c.get(c, False) or hit_k.get(c, False) for c, _ in S)}/{n_case}",
    f"controls with a gate-level bacterial hit: {sum(hit_c.get(k, False) or hit_k.get(k, False) for _, ks in S for k in ks)}/{n_ctrl}",
    "",
    f"PRIMARY   risk difference = {obs[0]:+.4f}   95% CI [{ci(0)[0]:+.4f}, {ci(0)[1]:+.4f}]   p = {p_rd:.4f}  ({N_PERM} stratified permutations)",
    f"SECONDARY mean best-TM diff = {obs[1]:+.4f}   95% CI [{ci(1)[0]:+.4f}, {ci(1)[1]:+.4f}]   p = {p_tm:.4f}",
]
print("\n".join(lines))
open(OUT, "w").write("\n".join(lines) + "\n")

# Self-check: label-permuted input must return a null. This is the test the old project never had.
null = [stat([rng.randrange(len(ks) + 1) for _, ks in S]) for _ in range(200)]
m_rd = st.mean(x[0] for x in null)
assert abs(m_rd) < 0.05, f"permuted labels do not return a null risk difference: {m_rd:+.4f}"
print(f"\nself-check: mean risk difference under 200 permuted labellings = {m_rd:+.4f} (null, as required)")
