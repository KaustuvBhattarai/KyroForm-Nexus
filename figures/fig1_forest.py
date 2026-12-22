#!/usr/bin/env python3
"""Figure 1 - the primary result. Input: figures/data/results_summary.tsv (transcribed from RESULT.md)."""
from _common import *

rows = read_tsv(HERE / "data/results_summary.tsv")
rows = rows[::-1]  # top of file at top of plot
y = range(len(rows))
fig, ax = plt.subplots(figsize=(4.0, 2.3))
ax.axvline(0, color=MUTED, lw=1, zorder=0)

for i, r in zip(y, rows):
    rd = float(r["rd"])
    lo, hi = r["ci_lo"].strip(), r["ci_hi"].strip()
    if lo and hi:
        ax.plot([float(lo), float(hi)], [i, i], color=ACCENT, lw=1.6,
                solid_capstyle="butt", zorder=2)
    ax.plot([rd], [i], "o", color=ACCENT, ms=5, zorder=3)
    # p-values sit outside the data area so they cannot collide with the intervals.
    ax.text(1.04, i, f"p = {r['p']}", va="center", ha="left",
            transform=ax.get_yaxis_transform(), fontsize=7, color=INK)

ax.set_yticks(list(y))
ax.set_yticklabels([r["label"] for r in rows])
ax.set_xlabel("risk difference (cases − matched controls)")
ax.set_xlim(-0.20, 0.16)
ax.set_ylim(-0.7, len(rows) - 0.3)
save(fig, "fig1_primary_forest")
