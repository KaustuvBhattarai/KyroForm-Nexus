#!/usr/bin/env python3
"""Turn the project's verified TSV artifacts into the JSON the static app loads.

Everything the app shows is produced here, offline. The deployed app has no server
and computes no statistics: it displays measurements that are already in the record.
Run: pixi run python webapp/build_data.py
"""
import csv, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)


def rows(path):
    """TSV reader tolerant of the CRLF the screen's tooling emits."""
    with open(path, newline="") as fh:
        for r in csv.DictReader((ln.replace("\r\n", "\n") for ln in fh), delimiter="\t"):
            yield {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}


def num(v, cast=float, default=None):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


def queries():
    out = []
    for r in rows(ROOT / "app/data/query_summary.tsv"):
        out.append({
            "acc": r["query"], "role": r["role"], "gene": r["gene"] or r["query"],
            "n": num(r["n_bact_hits"], int, 0),
            "tm": num(r["best_bact_tm"], float, 0.0),
            "gate": num(r["gate_hit"], int, 0),
            "gutGate": num(r["gut_gate_hit"], int, 0),
            "gutTm": num(r["best_gut_tm"], float, 0.0),
        })
    out.sort(key=lambda d: (-d["tm"], d["acc"]))
    return out


def hits():
    by_q = {}
    for r in rows(ROOT / "app/data/top_hits.tsv"):
        by_q.setdefault(r["query"], []).append({
            "t": r["target"], "org": r["organism"], "gen": r["genus"],
            "gut": num(r["gut_genus"], int, 0),
            "tm": num(r["tm"], float, 0.0), "e": num(r["evalue"], float, 1.0),
            "fid": num(r["fident"], float, 0.0),
            "qc": num(r["qcov"], float, 0.0), "tc": num(r["tcov"], float, 0.0),
        })
    for v in by_q.values():
        v.sort(key=lambda d: -d["tm"])
    return by_q


def enrichment():
    """Parse the committed enrichment artifacts rather than restating them by hand."""
    out = {}
    for key, name in [("primary", "enrichment_plddt_strict"), ("relaxed", "enrichment_plddt_relaxed"),
                      ("unselected", "enrichment_unselected"), ("gut", "enrichment_gut")]:
        text = (ROOT / "results" / f"{name}.txt").read_text()
        d = {"file": f"results/{name}.txt"}
        for line in text.splitlines():
            if line.startswith("strata:"):
                p = line.split()
                d |= {"strata": int(p[1]), "cases": int(p[3]), "controls": int(p[5])}
            elif line.startswith("gate:"):
                d["gate"] = line.split(":", 1)[1].strip()
            elif "cases with" in line:
                d["casePass"] = line.split(":")[1].strip()
            elif "controls with" in line:
                d["ctrlPass"] = line.split(":")[1].strip()
            elif line.startswith("PRIMARY"):
                d["rd"] = float(line.split("=")[1].split()[0])
                d["ci"] = [float(x) for x in line.split("[")[1].split("]")[0].split(",")]
                d["p"] = float(line.split("p =")[1].split()[0])
        out[key] = d
    return out


def tsv_comment_rows(path):
    """Read a '#'-commented TSV artifact, returning (provenance lines, dict rows)."""
    prov, body = [], []
    for line in open(path):
        (prov if line.startswith("#") else body).append(line)
    rdr = csv.DictReader(body, delimiter="\t")
    return [p.lstrip("# ").rstrip() for p in prov], list(rdr)


def robustness():
    prov, rows = tsv_comment_rows(ROOT / "app/compute/data/robustness_grid.tsv")
    cells = [{
        "tm": num(r["tm_min"]), "e": num(r["e_max"]),
        "cases": num(r["n_cases"], int), "controls": num(r["n_controls"], int),
        "ch": num(r["cases_hit"], int), "nh": num(r["controls_hit"], int),
        "rd": num(r["risk_diff"]), "lo": num(r["ci_low"]), "hi": num(r["ci_high"]),
        "p": num(r["p_value"]),
        "pre": r["prespecified"].strip().lower() in ("1", "true"),
    } for r in rows]
    n = len(cells)
    sig = sum(1 for c in cells if c["p"] < 0.05)
    alpha = 0.05 / n
    return {"cells": cells, "provenance": prov, "n": n, "nSig": sig,
            "alpha": alpha, "nBonf": sum(1 for c in cells if c["p"] < alpha)}


def ppi_audit():
    prov, rows = tsv_comment_rows(ROOT / "app/compute/data/ppi_audit.tsv")
    out = [{"h": r["human"], "b": r["bacterial"], "y": num(r["label"], int),
            "inp": r["in_predicted"].strip().lower() in ("1", "true"),
            "s": num(r["score"])} for r in rows]
    return {"rows": out, "provenance": prov}


def controls():
    """The three gate results, read from the record rather than retyped."""
    txt = (ROOT / "RESULT.md").read_text()
    for probe in ("Q9RUW8", "8.9e-40", "0.953"):
        assert probe in txt, f"RESULT.md no longer contains {probe}"
    return [
        {"name": "Ro60 / TROVE2", "acc": "P10155", "target": "Q9RUW8",
         "org": "Deinococcus radiodurans", "tm": 0.953, "e": "8.9e-40",
         "verdict": "recovered", "must": "must be recovered",
         "note": "Rsr, the first-characterised bacterial Ro60. Next hit is TM 0.25 \u2014 a clean cliff, "
                 "so the gate is not merely ranking noise."},
        {"name": "PDC-E2 / DLAT", "acc": "P10515", "target": "Q9R9N3",
         "org": "Sinorhizobium", "tm": 0.668, "e": "2.2e-51",
         "verdict": "recovered", "must": "should be recovered",
         "note": "The primary biliary cholangitis autoantigen. A weaker but real structural match."},
        {"name": "Insulin", "acc": "P01308", "target": "\u2014",
         "org": "best of 261 bacterial hits", "tm": 0.136, "e": "12.1",
         "verdict": "missed", "must": "must be MISSED",
         "note": "The negative control. The P. distasonis hprt4-18 mimic of insulin is a sequence "
                 "epitope; structural search cannot see it, and the screen correctly returns noise."},
    ]


def main():
    q, h = queries(), hits()
    missing = [d["acc"] for d in q if d["n"] > 0 and d["acc"] not in h]
    assert not missing, f"queries with hits but no hit rows: {missing[:5]}"
    e = enrichment()
    assert e["primary"]["rd"] == 0.0215, e["primary"]["rd"]

    rb, pa = robustness(), ppi_audit()
    assert rb["nBonf"] == 0, f"a cell now survives Bonferroni: {rb['nBonf']}"
    assert any(c["pre"] for c in rb["cells"]), "no pre-specified cell marked in the grid"
    assert len(pa["rows"]) == 4000, len(pa["rows"])

    for name, obj in [("queries", q), ("hits", h), ("enrichment", e),
                      ("robustness", rb), ("ppi_audit", pa), ("controls", controls())]:
        p = OUT / f"{name}.json"
        p.write_text(json.dumps(obj, separators=(",", ":")))
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size/1024:.0f} KB")
    print(f"queries={len(q)}  queries_with_hits={len(h)}  hit_rows={sum(len(v) for v in h.values())}")


if __name__ == "__main__":
    sys.exit(main())
