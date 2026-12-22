#!/usr/bin/env python3
"""Threshold-robustness surface for the primary enrichment statistic.

Same design, same statistic and the same RNG draw order as ../../enrich.py -- this module only
sweeps (TM_MIN, E_MAX) instead of reading them from the environment, so the pre-specified cell
(TM > 0.60, E < 1e-9) reproduces results/enrichment_plddt_strict.txt exactly. Nothing here is a
second implementation of the science: if the two ever disagree, enrich.py is right.

Only the PRIMARY statistic (risk difference in P(query has a gate-level bacterial hit)) is swept.
The secondary best-TM statistic is threshold-free, so a surface over thresholds says nothing new
about it.

Stratum membership does NOT depend on the thresholds: enrich.py keeps a query if it has ANY
bacterial hit at any E (`present_case`/`present_ctrl` come from the threshold-free best-TM table),
so n cases and n controls are constant across the whole grid.
"""
from __future__ import annotations

import csv
import pathlib
import random
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
M8_CASE = ROOT / "work/local/cases_sp2.m8"
M8_CTRL = ROOT / "work/local/ctrl2_all.m8"
MATCH = ROOT / "data/sets/controls_matched.tsv"
GRID_TSV = pathlib.Path(__file__).resolve().parent / "data/robustness_grid.tsv"

SEED = 0
N_PERM = 10000
N_BOOT = 10000
DOMAIN = "Bacteria"

TM_VALUES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
E_VALUES = [1e-3, 1e-5, 1e-9, 1e-15, 1e-20, 1e-30]
PRESPECIFIED = (0.60, 1e-9)

FIELDS = ["tm_min", "e_max", "n_cases", "n_controls", "cases_hit", "controls_hit",
          "risk_diff", "ci_low", "ci_high", "p_value", "n_perm", "prespecified"]


def _best_tm_by_e(paths, e_values):
    """accession -> [best bacterial TM among hits with E < e for each e in e_values].

    -1.0 where the query has no bacterial hit under that E cut, so `best > tm_min` is false for
    every TM threshold. A key exists iff the query has at least one bacterial hit at any E, which
    is exactly enrich.py's `present` test.
    """
    order = sorted(range(len(e_values)), key=lambda i: -e_values[i])  # loosest E first
    cuts = [(i, e_values[i]) for i in order]
    best = {}
    for path in paths:
        with open(path) as fh:
            for line in fh:
                f = line.split("\t")
                if "_" + DOMAIN not in f[10]:
                    continue
                row = best.get(f[0])
                if row is None:
                    row = best[f[0]] = [-1.0] * len(e_values)
                e, t = float(f[4]), float(f[6])
                for i, cut in cuts:
                    if e >= cut:
                        break  # cuts run loosest first, so no tighter cut can keep this hit
                    if t > row[i]:
                        row[i] = t
    return best


def _strata(best, match=MATCH):
    """[(case, [controls])] for strata with the case and >=1 control present in the search output."""
    groups = {}
    with open(match) as fh:
        for row in csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"):
            groups.setdefault(row["matched_to_case"], []).append(row["control"])
    out = []
    for case, ctrls in groups.items():
        ks = [k for k in ctrls if k in best]
        if case in best and ks:
            out.append((case, ks))
    if not out:
        raise RuntimeError("no usable strata -- are the .m8 files from the right query sets?")
    return out


class Screen:
    """The .m8 files parsed once. Reuse across grid cells; parsing is ~540 MB of text."""

    def __init__(self, e_values=tuple(E_VALUES), m8=(M8_CASE, M8_CTRL), match=MATCH):
        self.e_values = list(e_values)
        best = _best_tm_by_e(m8, self.e_values)
        self.strata = _strata(best, match)
        # Per stratum, the best-TM row of each member: case first, then its controls.
        self.rows = [[best[m] for m in [case] + ks] for case, ks in self.strata]

    def hits(self, tm_min, e_max):
        """Per stratum, a tuple of 0/1 gate-level-hit flags, case first."""
        j = self.e_values.index(e_max)
        return [tuple(1 if m[j] > tm_min else 0 for m in members) for members in self.rows]


_SCREEN = None


def screen(**kw):
    """Module-level cache so a grid sweep or a test run parses the .m8 files once."""
    global _SCREEN
    if _SCREEN is None or kw:
        s = Screen(**kw)
        if not kw:
            _SCREEN = s
        return s
    return _SCREEN


def cell(tm_min, e_max, scr=None, n_perm=N_PERM, n_boot=N_BOOT, seed=SEED):
    """The full result for one (TM, E) cell, as a dict with the keys in FIELDS."""
    scr = scr or screen()
    hits = scr.hits(tm_min, e_max)
    n_cases = len(hits)
    n_controls = sum(len(h) - 1 for h in hits)
    totals = [sum(h) for h in hits]
    cases_hit = sum(h[0] for h in hits)
    controls_hit = sum(totals) - cases_hit
    obs = cases_hit / n_cases - controls_hit / n_controls

    # Draw order must match enrich.py: all permutations first, then the bootstrap, one shared RNG.
    rng = random.Random(seed)
    n_ge = 0
    for _ in range(n_perm):
        ch = 0
        for h in hits:
            ch += h[rng.randrange(len(h))]
        rd = ch / n_cases - (sum(totals) - ch) / n_controls
        n_ge += abs(rd) >= abs(obs)
    p = (n_ge + 1) / (n_perm + 1)

    boot = []
    n = len(hits)
    for _ in range(n_boot):
        ch = ck = nk = 0
        for _ in range(n):
            h = hits[rng.randrange(n)]
            ch += h[0]
            ck += sum(h) - h[0]
            nk += len(h) - 1
        boot.append(ch / n - ck / nk)
    q = st.quantiles(boot, n=40)

    return dict(tm_min=tm_min, e_max=e_max, n_cases=n_cases, n_controls=n_controls,
                cases_hit=cases_hit, controls_hit=controls_hit, risk_diff=obs,
                ci_low=q[0], ci_high=q[-1], p_value=p, n_perm=n_perm,
                prespecified=(tm_min, e_max) == PRESPECIFIED)


def grid(tm_values=TM_VALUES, e_values=E_VALUES, **kw):
    """Every cell of the TM x E grid, row-major in (tm, e)."""
    scr = screen(e_values=tuple(e_values))
    return [cell(tm, e, scr=scr, **kw) for tm in tm_values for e in e_values]


def read_grid(path=GRID_TSV):
    """The committed grid, typed. Comment lines are provenance, not data."""
    with open(path) as fh:
        rows = list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))
    cast = dict(tm_min=float, e_max=float, n_cases=int, n_controls=int, cases_hit=int,
                controls_hit=int, risk_diff=float, ci_low=float, ci_high=float,
                p_value=float, n_perm=int, prespecified=lambda v: v == "True")
    return [{k: cast[k](v) for k, v in r.items()} for r in rows]


def write_grid(cells, path=GRID_TSV, note=""):
    import datetime
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        fh.write(f"# generated {datetime.date.today().isoformat()} by app/compute/robustness.py\n")
        fh.write(f"# sources: {M8_CASE.relative_to(ROOT)}, {M8_CTRL.relative_to(ROOT)},"
                 f" {MATCH.relative_to(ROOT)}\n")
        fh.write(f"# seed {SEED}; {N_PERM} stratified permutations and {N_BOOT} stratum bootstrap"
                 f" resamples per cell\n")
        fh.write("# statistic: risk difference in P(bacterial hit with TM > tm_min and E < e_max),"
                 " permuting case/control labels within matched strata\n")
        fh.write("# prespecified cell (TM 0.60, E 1e-9) reproduces"
                 " results/enrichment_plddt_strict.txt\n")
        if note:
            fh.write(f"# {note}\n")
        w = csv.DictWriter(fh, FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for c in cells:
            w.writerow({**c, "e_max": f"{c['e_max']:g}",
                        **{k: f"{c[k]:+.4f}" for k in ("risk_diff", "ci_low", "ci_high")},
                        "p_value": f"{c['p_value']:.4f}"})


if __name__ == "__main__":
    write_grid(grid())
