# No experimental evidence base exists for human–gut commensal protein interaction prediction

**Kaustuv Bhattarai**
Kathmandu Engineering College, Tribhuvan University

---

## Abstract

Computational prediction of interactions between human proteins and gut commensal bacterial
proteins is an active area, and large interaction sets are readily obtained from confidence-scored
resources. We asked how many such interactions are supported by experimental evidence. Querying
five curated interaction databases through PSICQUIC, we find **55,843 human/non-human protein
interactions, of which zero involve any human gut commensal genus we tested**. By contrast, a
confidence-scored predicted set for the same question is trivially obtainable at a scale of
677,364 pairs. Supervised models in this area are therefore trained and evaluated against
predictions rather than observations. We further show, in one published dataset, how this manifests:
its positives are predicted interactions scoring 0.99–1.00, and 71% of its curated negatives are
drawn from the same high-confidence predicted pool, with a marginally *higher* median score than the
positives. We argue that the absence of ground truth, not model capacity, is the binding constraint
in this area, and that it should be stated in work that depends on it.

## 1. The question

Molecular interaction between the gut microbiome and the human host is mechanistically plausible and
clinically interesting. A natural computational framing is supervised link prediction: given a human
protein and a bacterial protein, predict whether they interact. This requires labelled examples.

We asked a prior question: do labelled examples exist?

## 2. Method

We queried the PSICQUIC REST service at EBI on 22 December 2026, which exposes curated,
literature-derived interaction records, each carrying a PSI-MI experimental detection method. For
each database we counted:

1. `taxidA:9606 AND NOT taxidB:9606` — all human/non-human interactions.
2. `taxidA:9606 AND taxidB:<T>` and `taxidB:9606 AND taxidA:<T>`, for taxon `T` in: *Bacteroides
   thetaiotaomicron* (818), *Faecalibacterium prausnitzii* (853), *Akkermansia muciniphila* (239935),
   *Bifidobacterium longum* (216816), *Bacteroides ovatus* (28116), *Phocaeicola vulgatus* (821),
   *Bifidobacterium* (1678), and *Agathobacter rectalis* (39491).

Counts are the service's own `format=count`, not a local filter. Queries are reproducible.

## 3. Result

| Database | Human vs non-human | Gut commensal (8 taxa, both directions) |
|---|---|---|
| IMEx consortium | 28,485 | **0** |
| IntAct | 19,171 | **0** |
| MINT | 7,450 | **0** |
| HPIDB (PSICQUIC mirror) | 729 | **0** |
| MPIDB | 8 | **0** |
| **Total** | **55,843** | **0** |

The human/non-human records that do exist are dominated by pathogens: in IntAct, *Yersinia pestis*
contributes 2,147, with *Bacillus anthracis* and *Francisella tularensis* next. Extracting the
human–bacterial subset of IntAct gives 4,310 interactions over 2,272 human and 1,806 bacterial
proteins, of which approximately **97% derive from pooled yeast two-hybrid screens**.

For contrast, a confidence-scored *predicted* human/gut-bacterial interaction set is obtainable at a
scale of **677,364 pairs**, with a median score of 0.9964. That median describes a
thresholded list rather than a confidence distribution: no pair in the file scores below
0.990, so the score separates nothing within the set it is attached to.

**The ratio of available predicted to available experimental gut-commensal interactions is
677,364 : 0.**

## 4. How this propagates into a dataset

The absence of ground truth does not prevent a supervised dataset from being built; it determines
what such a dataset contains. We examined one: 4,000 labelled human/gut-bacterial edges, 1,000
positive and 3,000 negative.

| | Positives | Negatives |
|---|---|---|
| n | 1,000 | 3,000 |
| Drawn from the predicted set | 1,000 / 1,000 | — |
| Present in the 677,364-pair predicted table | 1,000 / 1,000 | **2,141 / 3,000 (71%)** |
| Median confidence score | 0.9962 | **0.9966** |
| Minimum confidence score | 0.9900 | 0.9900 |

**1,153 negatives score above the positives' median.** The negatives are not non-interactors; they
are predicted interactions that were assigned the opposite label. For the majority of the data the
label is an arbitrary partition of a single population, and a correctly implemented model should
approach chance on it for reasons no architecture can address.

A second, independent artefact is present in the same data: scoring each pair by human-protein
degree alone yields AUROC **0.379**, i.e. **0.621 with the sign inverted**, because positives
systematically involve lower-degree human proteins. Any performance below ~0.62 reported on that
dataset is therefore worse than counting edges.

## 5. What follows

**For practitioners.** A model for human/gut-commensal interaction cannot currently be validated
against observation. This is a statement about the evidence base, not about any particular method,
and it should appear in the limitations of work that depends on it. Where predicted interactions are
used as labels, the target being learned is another predictor's output, and the paper should say so.

**On negatives.** Sampling negatives from the same scored pool as the positives produces labels that
do not separate two populations. Negative construction deserves the same scrutiny as model design;
in this case it determined the outcome entirely.

**On baselines.** Node degree should be reported as a baseline, in both directions. A score below
0.5 is not uninformative — it is informative with its sign flipped — so the quantity to report is
separability, `max(AUROC, 1 − AUROC)`. Reporting signed AUROC alone would have concealed the
artefact above.

**What would change this.** Targeted interaction assays on abundant commensals — *B.
thetaiotaomicron*, *F. prausnitzii*, *A. muciniphila* — even at the scale of a few hundred validated
pairs, would convert this from an unanswerable question to a hard one. Until then, transfer from
host–pathogen data with an explicit domain-shift evaluation is the most defensible available route,
and its limits should be reported rather than assumed away.

## Data and code availability

All queries, extraction scripts, the dataset audit and its reproduction script are at
https://github.com/KaustuvBhattarai/KyroForm-Nexus. `ppi/audit_old_labels.py` reproduces §4 from the
raw tables and asserts the finding, failing loudly if it ceases to hold.

## Competing interests

The dataset examined in §4 was constructed by the author for a previous project. That work is
retained unmodified in the repository's `archive/gnn-v1` branch. This paper reports the author's own
audit of it.
