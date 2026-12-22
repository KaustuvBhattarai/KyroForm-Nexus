#!/usr/bin/env python3
"""(B) Severity-tiered SLE, pre-registered in work/disease/PREREG.md.

Do bacterial structural lookalikes differ between well-attested SLE autoantigens (>= 2 independent
references) and single-report ones? The tier effect is read as a difference in the *matched-control*
risk difference, because a raw difference is expected from "well-studied = conserved" alone.

Hit definition and strata follow enrich.py exactly (Bacteria, TM > 0.60, E < 1e-9; a stratum needs the
case and >= 1 control to have any bacterial hit line), and the script first reproduces enrich.py's
published counts as a self-check before it is allowed to say anything about tiers.

    python3 -I disease_tiers.py
"""
import collections, csv, pathlib, random, statistics as st

R = pathlib.Path(__file__).resolve().parent
W, L, S = R / "work/disease", R / "work/local", R / "data/sets"
TM_MIN, E_MAX, N_PERM, N_BOOT = 0.60, 1e-9, 10000, 10000
GUT = set((S / "gut_genera_prevalent.txt").read_text().split())


def in_gut(lin):
    return any(p.startswith("g_") and p[2:] in GUT for p in lin.split(";"))


def per_query(path):
    """-> {variant: (hit set, best-TM dict)} for variant in all-bacteria / gut-resident bacteria."""
    out = {v: (set(), collections.defaultdict(float)) for v in ("all", "gut")}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if "_Bacteria" not in f[10]:
            continue
        q, e, t = f[0], float(f[4]), float(f[6])
        for v in (("all", "gut") if in_gut(f[10]) else ("all",)):
            hit, tm = out[v]
            tm[q] = max(tm[q], t)
            if t > TM_MIN and e < E_MAX:
                hit.add(q)
    return out


def strata(match_tsv):
    d = collections.defaultdict(list)
    for r in csv.DictReader((l for l in open(match_tsv) if not l.startswith("#")), delimiter="\t"):
        d[r["matched_to_case"]].append(r["control"])
    return d


def build(case_q, ctrl_q, match, variant):
    hc, tc = case_q[variant]
    hk, tk = ctrl_q[variant]
    pc, pk = set(tc) | hc, set(tk) | hk
    S_ = []
    for case, ks in strata(match).items():
        ks = [k for k in ks if k in pk]
        if case in pc and ks:
            S_.append(dict(case=case, h=float(case in hc), t=tc.get(case, 0.0),
                           kh=[float(k in hk) for k in ks], kt=[tk.get(k, 0.0) for k in ks]))
    return S_


def dd(s, key):  # case minus mean of its controls, within one stratum
    return (s["h"] - st.mean(s["kh"])) if key == "h" else (s["t"] - st.mean(s["kt"]))


print("loading searches ...", flush=True)
CASE = per_query(L / "cases_sp2.m8")
CTRL = {"unselected": per_query(L / "unsel_sp.m8"), "relaxed": per_query(L / "ctrl2_all.m8")}
MATCH = {"unselected": S / "controls_unselected.tsv", "relaxed": S / "controls_matched_relaxed.tsv"}

# --- self-check: reproduce enrich.py's published numbers before touching tiers -------------------
for name, (nS, ch, nk, kh) in {"unselected": (144, 32, 407, 71), "relaxed": (128, 29, 359, 75)}.items():
    s = build(CASE, CTRL[name], MATCH[name], "all")
    got = (len(s), int(sum(x["h"] for x in s)), sum(len(x["kh"]) for x in s), int(sum(sum(x["kh"]) for x in s)))
    assert got == (nS, ch, nk, kh), f"{name}: reproduced {got}, enrich output says {(nS, ch, nk, kh)}"
    print(f"reproduced enrich.py counts for {name}: {nS} strata, cases {ch}, controls {kh}/{nk}  OK")

# --- tiers ------------------------------------------------------------------------------------
ant = {r["accession"]: r for r in csv.DictReader(open(W / "antigens_SLE.tsv"), delimiter="\t")}
cases = open(S / "autoantigens_sle_clean.txt").read().split()
TIERS = {
    "PRIMARY  well-attested (n_ref>=2) vs single-report (n_ref==1)":
        lambda a: None if a not in ant else ("well" if int(ant[a]["n_ref"]) >= 2 else "single"),
    "SECOND.  T-cell evidence vs none":
        lambda a: None if a not in ant else ("tcell" if ant[a]["tcell"] == "1" else "no_tcell"),
    "SECOND.  n_ref>=2 on non-screen refs vs rest":
        lambda a: None if a not in ant else ("well" if int(ant[a]["n_ref_nonscreen"]) >= 2 else "rest"),
}
pl = {r["accession"]: float(r["mean_plddt"]) for r in csv.DictReader(open(L / "plddt_cases.tsv"), delimiter="\t")}
ln = {r["Entry"]: int(r["Length"]) for r in csv.DictReader(open(S / "sle_props.tsv"), delimiter="\t")}
hc_all, tc_all = CASE["all"]


def ci(xs):
    q = st.quantiles(xs, n=40)
    return q[0], q[-1]


def contrast(S_, tier, a, b, key, rng):
    A = [dd(s, key) for s in S_ if tier(s["case"]) == a]
    B = [dd(s, key) for s in S_ if tier(s["case"]) == b]
    if len(A) < 2 or len(B) < 2:
        return None
    obs = st.mean(A) - st.mean(B)
    pool, nA = A + B, len(A)
    perm = []
    for _ in range(N_PERM):
        rng.shuffle(pool)
        perm.append(st.mean(pool[:nA]) - st.mean(pool[nA:]))
    p = (sum(abs(x) >= abs(obs) for x in perm) + 1) / (N_PERM + 1)
    boot = [st.mean(rng.choices(A, k=len(A))) - st.mean(rng.choices(B, k=len(B))) for _ in range(N_BOOT)]
    # self-check: label-permuted data must return a null
    assert abs(st.mean(perm)) < 0.01, f"permuted tier labels do not give a null: {st.mean(perm):+.4f}"
    return obs, ci(boot), p, (st.mean(A), ci([st.mean(rng.choices(A, k=len(A))) for _ in range(2000)])), \
        (st.mean(B), ci([st.mean(rng.choices(B, k=len(B))) for _ in range(2000)])), len(A), len(B)


def report(title, tier, a, b, ctrl, variant):
    rng = random.Random(0)
    S_ = build(CASE, CTRL[ctrl], MATCH[ctrl], variant)
    print(f"\n  [{ctrl} controls, {'gut-resident' if variant == 'gut' else 'any'} bacteria]  strata={len(S_)}")
    for key, lab in (("h", "gate-hit risk difference vs matched controls"), ("t", "best-TM difference vs matched controls")):
        r = contrast(S_, tier, a, b, key, rng)
        if r is None:
            print("    too few strata"); continue
        obs, c, p, ra, rb, na, nb = r
        print(f"    {lab}")
        print(f"      {a:8s} n={na:3d}  RD {ra[0]:+.3f}  CI [{ra[1][0]:+.3f},{ra[1][1]:+.3f}]")
        print(f"      {b:8s} n={nb:3d}  RD {rb[0]:+.3f}  CI [{rb[1][0]:+.3f},{rb[1][1]:+.3f}]")
        print(f"      DIFFERENCE {a}-{b} {obs:+.3f}  95% CI [{c[0]:+.3f},{c[1]:+.3f}]  p={p:.3f}")


for title, tier in TIERS.items():
    a, b = {"PRIMARY": ("well", "single"), "SECOND.  T": ("tcell", "no_tcell")}.get(title[:10] if title.startswith("SECOND.  T") else title[:7], ("well", "rest"))
    print("\n" + "=" * 100 + f"\n{title}")
    byt = collections.defaultdict(list)
    for c in cases:
        byt[tier(c)].append(c)
    print("  tier membership of the 155 screened accessions: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(byt.items(), key=lambda kv: str(kv[0]))
                                                                  ) + "   (None = no surviving positive human-host record)")
    print("  RAW, unmatched, descriptive only (does NOT count as a finding):")
    for k in (a, b, None):
        m = [c for c in byt.get(k, []) if c in pl]
        if not m: continue
        print(f"    {str(k):9s} n={len(m):3d}  gate hit {sum(c in hc_all for c in m) / len(m):.2f}  median best-TM {st.median(tc_all.get(c, 0.0) for c in m):.2f}"
              f"  median pLDDT {st.median(pl[c] for c in m):.1f}  median length {st.median(ln[c] for c in m if c in ln):.0f}")
    report(title, tier, a, b, "unselected", "all")
    report(title, tier, a, b, "relaxed", "all")
    if title.startswith("PRIMARY"):
        report(title, tier, a, b, "unselected", "gut")
