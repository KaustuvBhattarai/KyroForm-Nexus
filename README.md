# What can be learned about host–microbe molecular interaction, and what only appears to be

Two studies of the same question from opposite directions, each reporting a null with the controls
that make the null readable.

| | Question | Answer |
|---|---|---|
| **[Structural mimicry screen](#the-question)** | Are human autoantigens unusually likely to have bacterial structural lookalikes? | **No** — risk difference +0.0215, p = 0.62 |
| **[Link prediction](ppi/RESULTS.md)** | Does a graph neural network predict host–bacterial protein interaction? | **Not beyond a degree artefact** — and nothing generalises to unseen proteins |

Running through both: **a number without its null is not a result.** Every statistic here is
reported beside the null it was tested against, every positive control could have failed, and every
claim that had to be withdrawn is kept in place with its date.

---

## The question

Molecular mimicry — the idea that an immune response raised against a microbial protein cross-reacts
with a structurally similar human protein — is a long-standing hypothesis for how autoimmunity
starts. It has one well-characterised instance in lupus: **Greiling et al. (2018)** showed that gut
commensal orthologs of the Ro60 autoantigen trigger lupus autoimmunity: lupus sera immunoprecipitated
commensal Ro60 ribonucleoproteins, human Ro60-specific CD4 memory T-cell clones were activated by
Ro60-containing bacteria, and germ-free mice monocolonised with a Ro60-ortholog commensal developed
anti-human-Ro60 responses and glomerular immune-complex deposits.

That is a single autoantigen in a single system. The hypothesis is often discussed as though it were
general. This study asks whether it is:

> **How general is Ro60-type commensal mimicry — across the gut microbiome, and across the
> autoantigen repertoire?**

The question is answerable either way. Broad mimicry would be a significant finding; **Ro60 being
close to unique is an equally significant constraint on a hypothesis the field treats as general.**

## The result

Bacterial proteins were searched structurally (Foldseek) against human SLE autoantigens and against
human control proteins matched on subcellular compartment, length, and AlphaFold confidence. The
primary endpoint is the difference in the fraction of proteins with a gate-level bacterial hit.

| Analysis | Risk difference | p |
|---|---|---|
| **Primary** (compartment/length/pLDDT-matched controls) | **+0.0215**, 95% CI [−0.0469, +0.0945] | **0.62** |
| Relaxed matching (1:1–3) | +0.0176, CI [−0.0516, +0.0891] | 0.63 |
| Unselected controls (no autoantigen exclusion) | +0.048 | 0.129 |
| **Gut-restricted** (237 prevalent UHGG genera) | **+0.0255** | 0.385 |
| Severity-tiered SLE | −0.016 | 0.81 |
| Sequence channel | −0.002 | 1.00 |
| Epitope concentration | 0.082 observed vs 0.083 null | — |

Three independent tests, all null: autoantigens are no more likely than matched controls to have
bacterial structural lookalikes; bacterial matches do not concentrate at known epitopes; and the one
non-null statistic turns out not to be mimicry (below).

## Why the null is believable

A null is only worth reporting if the instrument that produced it demonstrably works. Three positive
controls, fixed in advance:

| Control | Expected | Result |
|---|---|---|
| Human Ro60 → commensal Ro60 ortholog | **must** be recovered | *Deinococcus* `Q9RUW8` at **TM 0.953**, E = 8.9e-40 (next hit TM 0.25 — a clean cliff), then expands via Pfam PF05731 to 28 gut-genus members including *B. theta* `Q8A6W0` |
| PDC-E2 lipoyl domain → bacterial ortholog | should be recovered | recovered |
| Human insulin → unrelated bacterial protein | **must** be missed | missed, TM 0.136 |

The pipeline finds real mimicry where real mimicry is known to exist, and correctly rejects a
negative. It then finds no general pattern beyond it.

### Two apparent positives, both traced to artefacts

Reported here because finding them is most of the work:

1. **Mean best-TM difference** stays at **+0.11, p = 0.0001** after matching — this endpoint is *not*
   null. Tested directly for bacterial specificity, the gap is **larger for archaea (+0.151) than for
   bacteria (+0.125)**. Archaea are not what the commensal-mimicry hypothesis is about, so a signal
   stronger against archaea is not evidence for it. The honest reading: SLE autoantigens in this set
   are more often ancient, conserved proteins with prokaryotic homologs *of any kind*.
2. **A loose-threshold result** (TM > 0.6, E < 1e-5) gave **+0.108, p = 0.0041**, surviving Bonferroni
   over the 12-cell grid, with bacteria beating archaea — the direction mimicry predicts. It is an
   artefact of **database composition**: 90,798 bacterial targets against 5,639 archaeal, 16:1, so a
   bacterial search gets 16× as many chances to clear any threshold. Equalising target counts
   removes it.

Four further confounds were found and removed during the work: AlphaFold-confidence mismatch between
cases and controls (~60% of the original apparent effect), 13 antigen-receptor chains in the case
set, IEDB records of peptides **tested and found negative** being counted as known epitopes (68% of
placements), and low-complexity sequence composition in the sequence channel.

## What this study does not establish

- **Reviewed proteomes only.** The screen ran against AlphaFold/Swiss-Prot, which contains almost no
  gut commensals: *Faecalibacterium* 1 reviewed protein, *Roseburia* 2, *Prevotella* 15 — against
  *Escherichia* 24,480. The structures exist in AlphaFold DB; they are not in the reviewed subset.
  This is the study's principal limitation and it bounds every claim above.
- **Whole-protein scale only.** The structural gate (TM > 0.60 *and* E < 1e-9) is calibrated for
  full-length proteins and is unreachable at domain scale. Queried as a 118-residue domain, this
  project's own positive control `Q9RUW8` fails the gate at E = 3.2e-08. Sub-domain motif mimicry of
  the kind **Szymula et al. (2014)** reported is therefore invisible to this screen, and the null
  says nothing about it.
- **Mimicry as published is not gut-specific.** Szymula's most potent mimic is 60× more potent than
  the Ro60 peptide itself and comes from *Capnocytophaga ochracea* — an **oral** organism, selected
  from the Human Oral Microbiome Database. Restricting to gut genera excludes by construction the
  most potent known instance of the phenomenon being tested.
- **The sequence channel is uncalibrated.** It has no working positive control, so its null describes
  an instrument of unknown sensitivity and is weaker than the structural null.

**The sentence the evidence supports:** *no excess of bacterial structural similarity in SLE
autoantigens over compartment-, length- and confidence-matched controls, at the resolution of
reviewed proteomes, for whole-protein-scale similarity.*

## The second study: link prediction

Full write-up in **[ppi/RESULTS.md](ppi/RESULTS.md)**; the data critique is in
**[ppi/DATASET_AUDIT.md](ppi/DATASET_AUDIT.md)**.

Mean separability — `max(AUROC, 1−AUROC)` — over five seeds, on 4,259 experimentally supported
human–bacterial interactions from IntAct with degree-matched negatives:

| Split | degree | random | MLP (no graph) | **HeteroSAGE** |
|---|---|---|---|---|
| **edge** | 0.572 | 0.513 | 0.508 | **0.595** |
| **cold-start** | 0.548 | 0.514 | 0.514 | **0.524** |

Three findings:

1. **ESM-2 features carry no usable signal here.** The no-message-passing ablation sits at chance in
   both splits. A 650M-parameter protein language model, given both partners' sequences, cannot
   separate an observed interaction from a degree-matched unobserved one.
2. **The graph model's edge-split advantage is the degree artefact.** HeteroSAGE beats the degree
   baseline, but its AUROC is *inverted in the same direction as degree and slightly stronger* — it
   is a better estimator of degree, not a model of biology.
3. **Under cold-start it collapses** to 0.524, below the degree baseline, and the inversion
   disappears. The signal was a property of which proteins had been seen, not of the proteins.

Two things make those readable rather than merely discouraging. **The bar is the degree baseline,
not 0.5** — degree alone reaches ~0.57 on this data, fixed in writing before any model ran. And
there is **no experimental ground truth for human/gut-commensal interaction at all**: IntAct returns
19,171 human/non-human interactions, of which *zero* involve any target gut commensal genus, while
677,364 predicted ones were readily available. Work in this area is largely evaluating predictions
against predictions.

## How it was kept honest

- **The statistic was pre-specified** — `enrich.py` was written, with its thresholds fixed, before the
  control search ran.
- **Label permutation is a test, not a footnote.** `enrich.py` asserts that permuted set membership
  returns a null risk difference, and the test suite invokes it.
- **The positive control can fail.** `gate.sh` is an end-to-end gate that asserts Ro60 recovers a
  bacterial ortholog *and* that insulin stays missed.
- **Every citation is verified against the publisher record** — authors, venue, year, DOI, PMID —
  before it is written down.
- **Every correction is dated and kept in place.** [`RESULT.md`](RESULT.md) is the full record: every
  measurement, every confound, and every claim that had to be withdrawn, including the ones that were
  wrong for a day before being caught. Nothing is quietly edited out.

## Reproducing

```bash
pixi install
pixi run test     # test suite, including the label-permutation null
make gate         # the end-to-end positive-control gate
make all          # raw data -> every figure
```

`RESULT.md` is the authoritative record of results; the figures regenerate from the data in this
repository. Stages requiring a large external download are separate targets that `make all` does not
trigger.

## Layout

| Path | |
|---|---|
| `RESULT.md` | the complete measurement record, with dated corrections |
| `enrich.py` | the pre-specified primary enrichment test |
| `build_controls.py` | matched control construction (compartment, length, pLDDT caliper) |
| `build_gut_set.py` | gut genus set, derived from the UHGG v3.0 catalogue |
| `map_epitopes.py` | IEDB epitope placement (positive assays only) |
| `gate.sh`, `gate_vwa.sh` | positive-control gates |
| `figures/` | figure generation |
| `app/` | a web app for exploring the screen |
| `tests/` | the test suite |
| `ppi/RESULTS.md` | the link-prediction study |
| `ppi/DATASET_AUDIT.md` | why its dataset was rebuilt rather than retrained |
| `ppi/model/` | heterogeneous GraphSAGE and its no-message-passing ablation |
| `ppi/eval/` | splits, metrics and the baselines a model must beat |
| `embed/` | ESM-2 embeddings, with the pooling fix and its regression test |

## Prior work this builds on

- **Greiling TM, et al.** Commensal orthologs of the human autoantigen Ro60 as triggers of
  autoimmunity in lupus. *Sci Transl Med.* 2018;10(434):eaan2306. PMID 29593104. — the biology, and
  the reason the Ro60 positive control exists.
- **Szymula A, Rosenthal J, Szczerba BM, Bagavant H, Fu SM, Deshmukh US.** T cell epitope mimicry
  between Sjögren's syndrome Antigen A (SSA)/Ro60 and oral, gut, skin and vaginal bacteria.
  *Clin Immunol.* 2014;152(1-2):1-9. doi:10.1016/j.clim.2014.02.004. PMID 24576620. — the sub-domain
  mimicry axis this screen cannot resolve.
- Proteome-scale Foldseek mimicry screening has precedent in host–pathogen systems
  (bioRxiv **preprint** 2024, doi:10.1101/2024.04.10.588793) and in *Plasmodium* (PMC11732093). The method here is
  not novel; the application to the autoantigen repertoire is.

---

*This repository previously hosted a different project, preserved unmodified on the
[`archive/gnn-v1`](../../tree/archive/gnn-v1) branch.*
