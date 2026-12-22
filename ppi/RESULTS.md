# Does message passing help for host–bacterial interaction prediction?

*Measured 22 Dec 2026. Five seeds per cell. Reproduce with `ppi/model/train.py`; per-run JSON
manifests record the seed, split, feature file and input sha256.*

## Setup

- **Data**: 4,259 experimentally supported human–bacterial interactions from IntAct, with
  degree-matched negatives, organism-restricted. 8,433 rows, positive rate 0.505.
- **Features**: ESM-2 650M mean-pooled embeddings (1,280-dim), padding and special tokens masked,
  z-scored on training nodes.
- **Models**: bipartite heterogeneous GraphSAGE, and an identical-capacity encoder with **no message
  passing** as the ablation. Early stopping on a validation fold carved out of train; the test fold
  is scored once.
- **The bar is the degree baseline, not 0.5.** See [DATASET_AUDIT.md](DATASET_AUDIT.md): degree alone
  reaches ~0.57 separability on this data, and that was fixed in writing before any model ran.

Separability is `max(AUROC, 1−AUROC)`, because a score below 0.5 is informative with its sign
flipped and reporting only signed AUROC would hide exactly this dataset's artefact.

## Result

| Split | degree | random | MLP (no graph) | **HeteroSAGE** |
|---|---|---|---|---|
| **edge** | 0.572 | 0.513 | 0.508 | **0.595** |
| **cold-start** | 0.548 | 0.514 | 0.514 | **0.524** |

Mean separability over seeds 0–4. Signed AUROC, which carries the interpretation:

| Split | model | signed AUROC | direction |
|---|---|---|---|
| edge | degree | 0.428 | inverted |
| edge | **HeteroSAGE** | **0.405** | **inverted** |
| edge | MLP | 0.492 | chance |
| cold | degree | 0.452 | inverted |
| cold | **HeteroSAGE** | **0.516** | **forward, at chance** |
| cold | MLP | 0.504 | chance |

## Reading

**1. ESM-2 features carry no usable signal for this task.** The no-message-passing ablation sits at
0.508 and 0.514 — chance in both splits. A 650M-parameter protein language model, given both
partners' sequences, cannot tell an observed interaction from a degree-matched unobserved one here.

**2. The graph model's apparent advantage is the degree artefact.** On the edge split HeteroSAGE
reaches 0.595, beating the degree baseline's 0.572 — but its AUROC is **inverted in the same
direction as degree, and slightly stronger**. It is not adding biology to degree; it is a better
estimator of degree.

**3. Under cold-start it collapses.** With no human protein shared between train and test,
HeteroSAGE falls to 0.524 — below the degree baseline, barely above random's 0.514 — **and the
inversion disappears**. The signal was never a property of the proteins; it was a property of which
proteins had been seen.

**So message passing does help, and for the wrong reason.** The honest summary is that nothing in
this setup generalises to unseen proteins.

This is the comparison the predecessor project could not make: it passed an empty edge index to its
model at inference, so it was running the no-graph ablation while reporting it as a graph model, and
had no cold-start split that would have exposed the difference.

## What this does not establish

- **Truncation.** ESM-2 takes 1,022 residues; **26.8% of rows involve a protein longer than that**
  (longest 8,797 aa). Chunk-and-average over windows is the obvious improvement and is not done here.
- **Assay noise.** ~97% of the positives come from pooled yeast-two-hybrid screens of *Y. pestis*,
  *B. anthracis* and *F. tularensis*. Pooled Y2H is noisy and pathogen-biased.
- **Negatives are unobserved pairs, not verified non-interactors.**
- **Scale.** 4,259 positives over 2,272 human and 1,806 microbial proteins, where 67% of human
  proteins have a single edge. A richer graph might support message passing; this one does not.
- **Architecture search.** One architecture, a small early-stopped sweep. A different model might do
  better, though the MLP result suggests the features, not the architecture, are the binding
  constraint.

## Controls that make the null readable

| Control | Expectation | Result |
|---|---|---|
| Random node features, no graph | chance | 0.485 |
| Random node features, with graph | slightly above chance | 0.520 |
| Random scores | chance | 0.513 / 0.514 |
| Degree baseline | detects the known artefact | 0.572 / 0.548, inverted |
| Held-out pair in message-passing graph | assertion fails | never triggered |

The pipeline reports chance when given nothing, and detects the artefact that is known to be there.
