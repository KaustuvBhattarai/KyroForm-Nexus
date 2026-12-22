#!/usr/bin/env python3
"""Figure 4 - the study's principal limitation: reviewed-proteome coverage of gut commensals.

Input: figures/data/genus_coverage.tsv (transcribed from the table in RESULT.md).
Only `reviewed` entries are searchable in this screen's database.
"""
from _common import *

rows = read_tsv(HERE / "data/genus_coverage.tsv")
rows = sorted(rows, key=lambda r: int(r["reviewed"]))
y = range(len(rows))
fig, ax = plt.subplots(figsize=(4.4, 2.1))
ax.barh([i + 0.2 for i in y], [int(r["unreviewed"]) for r in rows], height=0.38,
        color=MUTED, label="unreviewed (invisible to this screen)", zorder=2)
ax.barh([i - 0.2 for i in y], [max(int(r["reviewed"]), 0.6) for r in rows], height=0.38,
        color=ACCENT, label="reviewed (searchable)", zorder=2)
for i, r in zip(y, rows):
    ax.text(max(int(r["reviewed"]), 0.6) * 1.35, i - 0.2, r["reviewed"],
            va="center", fontsize=6.5, color=INK)
ax.set_xscale("log")
ax.set_yticks(list(y))
ax.set_yticklabels([f"$\\it{{{r['genus']}}}$" for r in rows])
ax.set_xlabel("UniProt entries (log scale)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2)
save(fig, "fig4_reviewed_coverage")
