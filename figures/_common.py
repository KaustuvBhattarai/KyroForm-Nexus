"""Shared figure setup. Colourblind-safe, no titles inside the image (captions live in the text)."""
import csv, pathlib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
INK, ACCENT, MUTED = "#222222", "#0072B2", "#999999"
CASE, CTRL = "#D55E00", "#0072B2"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.dpi": 150,
})


def read_tsv(path):
    """Read a TSV, skipping '#' provenance comments. Fails loudly if absent."""
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"missing input: {p}\nThis figure cannot be built without it.")
    with open(p) as fh:
        rows = [l for l in fh if not l.startswith("#")]
    if not rows:
        raise SystemExit(f"input has no data rows: {p}")
    return list(csv.DictReader(rows, delimiter="\t"))


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT/stem}.png and .svg")
