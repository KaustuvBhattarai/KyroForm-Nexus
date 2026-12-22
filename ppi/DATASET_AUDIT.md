# Why the original PPI dataset was rebuilt rather than retrained

*Measured 22 Dec 2026. Reproduce with `python3 ppi/audit_old_labels.py`, which reads the three raw
tables from the `archive/gnn-v1` branch and asserts the finding still holds.*

## The earlier finding

The December audit of the original project established that the `label` column of
`data/raw/training_edges_with_labels.csv` was never read, so all edges — including the 3,000
curated negatives — were trained as positives. The obvious remedy is to read the column and
retrain.

## Why that remedy does not work

The labels do not encode a distinction that a model could learn.

| | Positives | Negatives |
|---|---|---|
| Count | 1,000 | 3,000 |
| Drawn from `gut_host_predicted_ppis.csv` | **1,000 / 1,000** | — |
| Also present in the 677,364-row PPI table | 1,000 / 1,000 | **2,141 / 3,000 (71%)** |
| Median confidence score | 0.9962 | **0.9966** |
| Minimum confidence score | 0.9900 | 0.9900 |

**1,153 of the negatives score above the positives' median.**

All 1,000 positives are predicted interactions with confidence 0.99–1.00. 71% of the negatives are
drawn from the same high-confidence predicted-interaction pool, and their median confidence is
marginally *higher* than the positives'. For most of the data, "positive" and "negative" is an
arbitrary partition of one population.

So a correctly-implemented model trained on these labels should score near chance on the majority of
the data, and would do so for a reason no architecture can fix. The measured AUC of 0.518 is
consistent with a dataset whose labels carry little signal, not only with a broken training loop.

### The steelman, stated honestly

859 of the 3,000 negatives (29%) are **not** in the high-confidence PPI table and may be genuine
negatives. A restricted dataset of 1,000 positives against those 859 could carry real signal. Two
reasons not to build on it:

1. The negatives were not constructed as negatives — they are whatever fell outside a lookup, so
   their composition is uncontrolled and probably confounded with protein popularity.
2. The positives remain *predicted* interactions. A model trained on them learns to reproduce
   another predictor's output, which is not the stated scientific claim.

## A second artefact: node degree

Measured on the same 4,000 edges (858 human nodes, 285 bacterial), scoring each pair by node degree
alone and computing AUC against the labels:

| Score | AUC | Inverted |
|---|---|---|
| Human-protein degree | **0.379** | **0.621** |
| Bacterial-protein degree | 0.509 | — |
| Degree product | 0.401 | 0.599 |

Human degree lands *below* 0.5, which means it is predictive with the sign flipped: positives
systematically involve **lower-degree** human proteins. A model that learned nothing but "rarely-seen
human protein implies interaction" would score about **0.62** on this dataset, with no biology in it.

Two consequences. Any reported AUC on this data below ~0.62 is worse than counting edges. And the
replacement dataset must control degree explicitly rather than hope it does not matter — which is why
negatives are sampled to match the positives' degree distribution, and why the degree baseline runs
first on every evaluation.

## What replaces it

Positives from experimental evidence, and negatives constructed deliberately — sampled to match the
positives' node-degree distribution, so that a model cannot succeed by learning which proteins are
well studied. Degree is the first baseline in `ppi/eval/`, and it exists to be hard to beat.

**This finding is itself a result.** Label construction, not model architecture, is what decided the
original outcome, and it is measurable and reproducible from the committed data.

---

## Degree-matched negatives do not fully remove the degree shortcut (22 Dec 2026)

Built with `ppi/dataset/build_dataset.py`: 4,259 unique positives from the IntAct extraction, with
negatives sampled to match each positive's endpoint degrees (leave-one-out, so a held-out positive's
endpoints are matched on their *training* degree).

| Dataset | degree_pos AUROC | separability |
|---|---|---|
| Old dataset (for comparison) | 0.379 | **0.621** |
| Unrestricted, seeds 0/1/2 | 0.412 / 0.415 / 0.422 | 0.588 / 0.585 / 0.578 |
| Organism-restricted, seeds 0/1/2 | 0.421 / 0.437 / 0.432 | 0.579 / 0.563 / 0.568 |

Better than the old dataset, **but the shortcut is not removed** — the 95% CI on the seed-0 runs,
[0.387, 0.439] and [0.394, 0.447], excludes 0.5. Setting the matching tolerance to zero did not help
(0.396). The cold-start split does not fix it either (separability 0.546–0.563).

### Why, and why node sampling cannot fix it

**67% of human proteins and 50% of microbial proteins have exactly one positive edge.** Under an edge
holdout, a degree-1 protein whose only edge is held out has **training degree 0**. No negative can
have training degree 0, because every protein in this dataset exists *only* by virtue of a positive
edge. So "training degree 0" implies "held-out positive", and that is a leak in the dataset's
construction rather than in the sampler.

This appears to be general: in a sparse interaction dataset whose node universe is defined by the
positive edges, degree-matched negative sampling cannot close the degree channel under edge holdout.
The principled fix is to widen the node universe with proteins carrying no recorded interaction, so
genuine degree-0 nodes exist on both sides — at the cost of importing study bias, since an absence of
recorded interactions partly reflects how well a protein has been studied.

### What this means for reporting

**The bar is the degree baseline's separability (~0.57), not 0.5.** A model is only interesting here
insofar as it beats that, and any result reported against a 0.5 null on this data would be
overstating itself by about 7 points. This is recorded before any model has been trained.

The organism-restricted variant is the one to use: a pooled screen of one organism carries no
evidence about another, so an unrestricted negative may pair a human protein with a microbe it was
never tested against — an untested pair, not a negative.

### Negative control for the model pipeline (22 Dec 2026)

Before real features existed, the full training pipeline was run on **random 64-dim node features**
(organism-restricted dataset, edge split, 200 epochs). This is the ML counterpart of the
label-permutation null in the structural screen: uninformative inputs must produce an uninformative
result.

| Model | AUROC | separability |
|---|---|---|
| degree_pos | 0.421 | 0.579 (inv) |
| random | 0.489 | 0.511 |
| **mlp_ablation** (random features, no graph) | **0.485** | 0.515 |
| **hgnn** (random features, with graph) | **0.520** | 0.520 |

The no-graph ablation sits at chance, as it must — random features carry nothing. The HGNN reaches
0.520, slightly above, because message passing can exploit graph structure even when the features are
meaningless; that small excess is the amount of "signal" available from topology alone under this
split, and it is a quantity to subtract, not to claim.

Note the training losses: 0.0085 for the HGNN against 0.164 for the MLP. On a graph where 67% of
human proteins have a single edge, message passing memorises the training edges almost completely
while generalising barely above chance. Any later result has to be read against that tendency.

### Provenance for two paper numbers that had no record (22 Dec 2026)

Auditing `paper/short_no_ground_truth.md` and `paper/preprint.md` cell-by-cell against this
project's records, 96 of 98 numeric claims traced to a measurement already written down. Two did
not — both correct, neither recorded. Written down here so the papers are fully sourced.

**1. Median confidence of the predicted table.** The short paper gives the 677,364-pair predicted
set a median score of 0.9964. Recomputed over every row of
`data/raw/gut_host_all_ppis.csv` on `origin/archive/gnn-v1`:

```
rows = 677364   median = 0.996408   mean = 0.995971   min/max = 0.990000 / 1.000000
```

Note the minimum: **no pair in the file scores below 0.99.** The table is not a confidence
distribution at all — it is a thresholded list, which is why the positives (median 0.9962) and the
"negatives" drawn from it (0.9966) are indistinguishable. The number in the paper is right, and it
is weaker evidence of discrimination than a median alone suggests.

**2. The eight taxon IDs** used in the PSICQUIC ground-truth queries. Re-verified against
`rest.uniprot.org/taxonomy/<id>`, 22 Dec 2026:

| Taxon ID | UniProt scientific name | Rank |
|---|---|---|
| 818 | *Bacteroides thetaiotaomicron* | species |
| 853 | *Faecalibacterium prausnitzii* | species |
| 239935 | *Akkermansia muciniphila* | species |
| 216816 | *Bifidobacterium longum* | species |
| 28116 | *Bacteroides ovatus* | species |
| 821 | *Phocaeicola vulgatus* | species |
| 1678 | *Bifidobacterium* | genus |
| 39491 | *Agathobacter rectalis* | species |

All eight resolve, and the names match those printed in the paper. Two were renamed by NCBI after
much of the literature was written (*Bacteroides vulgatus* → *Phocaeicola vulgatus*;
*Eubacterium rectale* → *Agathobacter rectalis*), which is a way a query can silently return zero
for a real organism — checked rather than assumed.

### CORRECTED 22 Dec 2026 — the degree-baseline AUROC was 0.378, and is 0.379

The human-degree baseline was reported in this file, in `ppi/eval/run_eval.py`, in
`ppi/eval/test_eval.py` and in `paper/short_no_ground_truth.md` as **AUROC 0.378, separability
0.622**. Recomputed twice independently — once by the agent that built `app/compute/ppi_audit.py`,
once by hand from `training_edges_with_labels.csv` on `origin/archive/gnn-v1` — the value is:

```
human-degree AUROC = 0.379338   separability = 0.620662
```

Scoring each of the 4,000 labelled pairs by the degree of its human protein in those same 4,000
rows, rank AUROC with ties sharing an average rank. The companion figures move with it in the same
direction (bacterial degree 0.5111 against a published 0.509; degree product 0.4047 against 0.401),
which says the method is right and the published triple came from a slightly different one-off
calculation that was never committed as code. No variant tried reproduces 0.378 while also
reproducing the bacterial 0.509.

All four places now read **0.379 / 0.621**. Nothing downstream changes: the sign, the inversion,
and the conclusion — that a model knowing only protein popularity reaches about 0.62 of
separability — are identical. It is recorded because the number appeared in a paper draft, and
because a figure quoted from an uncommitted calculation is exactly the kind of thing this project
does not get to do twice.
