#!/usr/bin/env python3
"""Figure 2 - the positive controls. Input: figures/data/positive_controls.tsv (from RESULT.md)."""
from _common import *

rows = read_tsv(HERE / "data/positive_controls.tsv")
rows = sorted(rows, key=lambda r: float(r["tm"]))
y = range(len(rows))
fig, ax = plt.subplots(figsize=(4.6, 2.4))
# 0.60 is the pre-specified structural gate; it is what "recovered" is measured against.
ax.axvline(0.60, color=MUTED, lw=1, ls="--", zorder=0)
ax.text(0.60, len(rows) - 0.3, " TM gate 0.60", fontsize=7, color=MUTED, va="top")

for i, r in zip(y, rows):
    recover = r["expected"] == "recover"
    ax.barh(i, float(r["tm"]), height=0.55, zorder=2,
            color=CTRL if recover else CASE,
            label=("must be recovered" if recover else "must be missed"))

seen, handles, labels = set(), [], []
for h, l in zip(*ax.get_legend_handles_labels()):
    if l not in seen:
        seen.add(l); handles.append(h); labels.append(l)
ax.legend(handles, labels, loc="lower right", frameon=False)
ax.set_yticks(list(y))
ax.set_yticklabels([r["control"] for r in rows])
ax.set_xlabel("TM-score of best (lowest-E) bacterial hit")
ax.set_xlim(0, 1.0)
save(fig, "fig2_positive_controls")
