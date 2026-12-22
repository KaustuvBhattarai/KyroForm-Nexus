#!/usr/bin/env python3
"""Figure 5 - does message passing help? Input: figures/data/ppi_models.tsv (from ppi/model/train.py).

Separability = max(AUROC, 1-AUROC). The degree baseline is drawn as the bar a model must clear,
because degree alone reaches ~0.57 on this dataset (see ppi/DATASET_AUDIT.md).
"""
from _common import *

rows = read_tsv(HERE / "data/ppi_models.tsv")
order = ["random", "mlp_ablation", "degree_pos", "hgnn"]
label = {"random": "random", "mlp_ablation": "MLP\n(no graph)",
         "degree_pos": "degree", "hgnn": "HeteroSAGE"}
data = {(r["split"], r["model"]): r for r in rows}

fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.3), sharey=True)
for ax, split, title in zip(axes, ["edge", "cold"], ["edge split", "cold-start split"]):
    deg = float(data[(split, "degree_pos")]["separability"])
    for i, m in enumerate(order):
        r = data[(split, m)]
        sep, auc = float(r["separability"]), float(r["auroc"])
        inverted = auc < 0.5
        ax.bar(i, sep - 0.5, bottom=0.5, width=0.62, zorder=2,
               color=CASE if m == "hgnn" else (MUTED if m in ("random", "mlp_ablation") else ACCENT))
        if inverted:
            # Mark direction: a score below 0.5 predicts the label with its sign flipped.
            ax.text(i, sep + 0.004, "inv", ha="center", fontsize=6, color=INK)
    ax.axhline(deg, color=ACCENT, lw=1, ls="--", zorder=1)
    ax.axhline(0.5, color=INK, lw=0.8, zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label[m] for m in order], fontsize=6.5)
    ax.set_title(title, fontsize=8)
    ax.set_ylim(0.49, 0.63)
axes[0].set_ylabel("separability\nmax(AUROC, 1−AUROC)")
axes[0].text(0.05, float(data[("edge", "degree_pos")]["separability"]) + 0.003,
             "degree bar", fontsize=6, color=ACCENT)
save(fig, "fig5_ppi_models")
