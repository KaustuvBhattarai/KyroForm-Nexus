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
| Human-protein degree | **0.378** | **0.622** |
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
