#!/usr/bin/env python3
"""Reproduce the label-construction finding for the superseded PPI dataset.

Reads the three raw tables from the `archive/gnn-v1` branch without checking it out, and measures
whether the dataset's labels encode a real distinction.

Run:  python3 ppi/audit_old_labels.py
"""
import csv, io, statistics as st, subprocess, sys

BRANCH = "origin/archive/gnn-v1"  # fetched ref; this repo does not check the branch out
FILES = {
    "edges": "data/raw/training_edges_with_labels.csv",
    "all":   "data/raw/gut_host_all_ppis.csv",
    "pred":  "data/raw/gut_host_predicted_ppis.csv",
}


def read(path):
    out = subprocess.run(["git", "show", f"{BRANCH}:{path}"],
                         capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"cannot read {BRANCH}:{path} -- {out.stderr.strip()}")
    return list(csv.DictReader(io.StringIO(out.stdout)))


def main():
    edges, allp, pred = (read(FILES[k]) for k in ("edges", "all", "pred"))
    score = {(r["human"], r["bacterial"]): float(r["score"]) for r in allp}
    predset = {(r["human"], r["bacterial"]) for r in pred}
    pos = [(r["human"], r["bacterial"]) for r in edges if r["label"] == "1"]
    neg = [(r["human"], r["bacterial"]) for r in edges if r["label"] == "0"]

    ps = [score[e] for e in pos if e in score]
    ns = [score[e] for e in neg if e in score]
    mp = st.median(ps)

    print(f"edges: {len(edges)}   positives: {len(pos)}   negatives: {len(neg)}")
    print(f"positives drawn from the predicted-PPI file: {len(set(pos) & predset)}/{len(pos)}")
    print()
    print(f"POSITIVES also in the {len(allp)}-row PPI table: {len(ps)}/{len(pos)}"
          f"   median score {mp:.4f}   min {min(ps):.4f}")
    print(f"NEGATIVES also in the {len(allp)}-row PPI table: {len(ns)}/{len(neg)}"
          f"   median score {st.median(ns):.4f}   min {min(ns):.4f}")
    print()
    above = sum(1 for x in ns if x > mp)
    print(f"negatives scoring ABOVE the positives' median: {above}")

    # The finding: if most 'negatives' are themselves high-confidence predicted interactions
    # scoring no lower than the positives, the label does not separate two populations.
    frac = len(ns) / len(neg)
    assert frac > 0.5, "negatives are mostly absent from the PPI table; finding does not reproduce"
    assert st.median(ns) >= mp, "negative median fell below positive median; finding does not reproduce"
    print("\nreproduced: the negative set is drawn from the same high-confidence pool as the "
          "positive set, with no lower scores.")


if __name__ == "__main__":
    main()
