#!/usr/bin/env python3
"""Figure 3 - matching quality. Cases vs matched controls on the two matched covariates.

Inputs: data/sets/controls_matched.tsv (case/control pairs and lengths)
        figures/data/plddt_cases.tsv, figures/data/plddt_controls.tsv (mean pLDDT per accession)
The pLDDT tables are copies of work/local/, which is gitignored; they are versioned here so this
figure regenerates from a clean checkout.
"""
from _common import *

pairs = read_tsv(ROOT / "data/sets/controls_matched.tsv")
case_len = {r["matched_to_case"]: int(r["case_len"]) for r in pairs}
ctrl_len = {r["control"]: int(r["control_len"]) for r in pairs}
pl_case = {r["accession"]: float(r["mean_plddt"]) for r in read_tsv(HERE / "data/plddt_cases.tsv")}
pl_ctrl = {r["accession"]: float(r["mean_plddt"]) for r in read_tsv(HERE / "data/plddt_controls.tsv")}

cl, kl = list(case_len.values()), list(ctrl_len.values())
cp = [pl_case[a] for a in case_len if a in pl_case]
kp = [pl_ctrl[a] for a in ctrl_len if a in pl_ctrl]
if not cp or not kp:
    raise SystemExit("no pLDDT values matched the accessions in controls_matched.tsv")

fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0))
for ax, (c, k, label, bins) in zip(axes, [
    (cl, kl, "length (residues)", 24),
    (cp, kp, "mean pLDDT", 24),
]):
    ax.hist(k, bins=bins, color=CTRL, alpha=0.55, label=f"controls (n={len(k)})", density=True)
    ax.hist(c, bins=bins, color=CASE, alpha=0.55, label=f"cases (n={len(c)})", density=True)
    ax.set_xlabel(label)
    ax.set_yticks([])
axes[0].set_ylabel("density")
axes[0].legend(frameon=False, loc="upper right")
save(fig, "fig3_matching_quality")

med = lambda v: sorted(v)[len(v) // 2]
print(f"  length  median: cases {med(cl)}  controls {med(kl)}")
print(f"  pLDDT   median: cases {med(cp):.1f}  controls {med(kp):.1f}")
