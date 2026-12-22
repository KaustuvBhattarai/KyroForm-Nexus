"""Why the superseded PPI dataset's labels carry no distinction, as plain data for the app.

The source tables live on the `archive/gnn-v1` branch and are read with `git show`, never checked
out -- same approach as ppi/audit_old_labels.py, which established the finding. `build_rows()` needs
the 677,364-row table (~20 MB) and is a build step; the app calls `load_rows()`, which reads the
committed TSV in data/ and nothing else. Stdlib only: no numpy, no plotting, no Streamlit.

Rebuild the artifact:  pixi run python -c "import app.compute.ppi_audit as a; a.write_artifact()"
"""
import csv, datetime, io, pathlib, random, statistics, subprocess
from collections import Counter

REF = "origin/archive/gnn-v1"
SRC = {
    "edges":     "data/raw/training_edges_with_labels.csv",   # 4,000 labelled edges
    "predicted": "data/raw/gut_host_all_ppis.csv",            # 677,364 predicted pairs + score
    "shortlist": "data/raw/gut_host_predicted_ppis.csv",      # the 1,000 rows the positives came from
}
ARTIFACT = pathlib.Path(__file__).resolve().parent / "data/ppi_audit.tsv"
COLS = ("human", "bacterial", "label", "in_predicted", "score")


def _read_csv(path):
    """Rows of a CSV on the archived branch, without checking the branch out."""
    out = subprocess.run(["git", "show", f"{REF}:{path}"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).resolve().parents[2])
    if out.returncode:
        raise RuntimeError(f"cannot read {REF}:{path} -- {out.stderr.strip()}")
    return list(csv.DictReader(io.StringIO(out.stdout)))


def build_rows():
    """The 4,000 labelled edges joined to their score in the predicted table (None if absent).

    -> [{human, bacterial, label: 0|1, in_predicted: bool, score: float|None}], source order.
    """
    score = {(r["human"], r["bacterial"]): float(r["score"]) for r in _read_csv(SRC["predicted"])}
    rows = []
    for r in _read_csv(SRC["edges"]):
        pair = (r["human"], r["bacterial"])
        rows.append(dict(human=pair[0], bacterial=pair[1], label=int(r["label"]),
                         in_predicted=pair in score, score=score.get(pair)))
    return rows


def load_rows(path=ARTIFACT):
    """The same rows, from the committed artifact. This is the app's entry point."""
    with open(path, newline="") as fh:
        rd = csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t")
        return [dict(human=r["human"], bacterial=r["bacterial"], label=int(r["label"]),
                     in_predicted=r["in_predicted"] == "1",
                     score=float(r["score"]) if r["score"] else None)
                for r in rd]


def summary(rows):
    """Per-label counts and score statistics, plus the cross-label comparison that is the finding.

    -> {1: {...}, 0: {...}, 'n_neg_above_pos_median': int, 'min_score': float}
    """
    out = {}
    for label in (1, 0):
        got = [r for r in rows if r["label"] == label]
        s = sorted(r["score"] for r in got if r["score"] is not None)
        out[label] = dict(n=len(got), n_in_predicted=len(s), median=statistics.median(s),
                          mean=statistics.fmean(s), min=min(s), max=max(s))
    neg = [r["score"] for r in rows if r["label"] == 0 and r["score"] is not None]
    out["n_neg_above_pos_median"] = sum(1 for x in neg if x > out[1]["median"])
    out["min_score"] = min(out[1]["min"], out[0]["min"])
    return out


def histogram(rows, bin_width=0.001):
    """Score histogram per label over the same bins, so the app can overlay them.

    The table is thresholded at 0.99, so ten 0.001-wide bins cover it. -> {label: [(bin_lo, count)]}
    """
    scores = {l: [r["score"] for r in rows if r["label"] == l and r["score"] is not None] for l in (1, 0)}
    lo = min(min(s) for s in scores.values())
    hi = max(max(s) for s in scores.values())
    n_bins = max(1, int((hi - lo) / bin_width) + 1)
    out = {}
    for label, s in scores.items():
        counts = [0] * n_bins
        for x in s:
            counts[min(int((x - lo) / bin_width), n_bins - 1)] += 1   # top value lands in the last bin
        out[label] = [(lo + i * bin_width, c) for i, c in enumerate(counts)]
    return out


def sample_pairs(rows, n, seed):
    """n labelled pairs drawn without replacement -- same seed, same draw, for a shareable link."""
    return random.Random(seed).sample(rows, n)


def human_degrees(rows, positives_only=False):
    """Edges per human protein. positives_only counts only label==1 rows (i.e. the graph);
    the default counts every labelled row, which is what degree_baseline() scores."""
    return Counter(r["human"] for r in rows if not positives_only or r["label"] == 1)


def auroc(labels, scores):
    """Rank AUROC, ties sharing an average rank. Degrees are small integers, so ties dominate."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    p = sum(labels)
    n = len(labels) - p
    return (sum(r for r, y in zip(rank, labels) if y == 1) - p * (p + 1) / 2) / (p * n)


def degree_baseline(rows):
    """Human-protein degree alone against the labels: no biology in it at all.

    Below 0.5 means it predicts with the sign flipped, so what a model would have to beat is
    separability = max(auc, 1-auc), not the AUROC. -> {auc, separability, inverted, n_human}
    """
    deg = human_degrees(rows)
    auc = auroc([r["label"] for r in rows], [deg[r["human"]] for r in rows])
    return dict(auc=auc, separability=max(auc, 1 - auc), inverted=auc < 0.5, n_human=len(deg))


def artifact_body(rows):
    """The artifact's data lines (no comments), as one string. The committed file must match."""
    lines = ["\t".join(COLS)]
    for r in rows:
        lines.append("\t".join((r["human"], r["bacterial"], str(r["label"]),
                                "1" if r["in_predicted"] else "0",
                                repr(r["score"]) if r["score"] is not None else "")))
    return "\n".join(lines) + "\n"


def write_artifact(path=ARTIFACT):
    """Regenerate the artifact from the archived branch, provenance comments first."""
    rows = build_rows()
    s = summary(rows)
    head = [
        f"# built {datetime.date.today().isoformat()} by app/compute/ppi_audit.py",
        f"# source ref: {REF} (read with `git show`, never checked out)",
        f"#   labelled edges: {SRC['edges']}  ({len(rows)} rows)",
        f"#   predicted table: {SRC['predicted']}  (677364 rows; scores joined from here)",
        f"#   positives' origin: {SRC['shortlist']}  (1000 rows)",
        f"# positives {s[1]['n']}, of which {s[1]['n_in_predicted']} are in the predicted table"
        f" (median score {s[1]['median']:.4f})",
        f"# negatives {s[0]['n']}, of which {s[0]['n_in_predicted']} are in the predicted table"
        f" (median score {s[0]['median']:.4f})",
        f"# {s['n_neg_above_pos_median']} negatives score above the positives' median;"
        f" lowest score in either class {s['min_score']:.4f}",
        "# score is empty where the pair is absent from the predicted table",
    ]
    pathlib.Path(path).write_text("\n".join(head) + "\n" + artifact_body(rows))
    return path
