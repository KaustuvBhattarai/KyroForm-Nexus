# Two nulls in host–microbe molecular interaction: a conservation-controlled structural mimicry screen, and a degree-controlled link-prediction benchmark

**Kaustuv Bhattarai**
Kathmandu Engineering College, Tribhuvan University

---

## Abstract

Molecular mimicry between commensal bacteria and human autoantigens is an established mechanism in
one system — Ro60 in systemic lupus erythematosus — and is frequently discussed as though it were
general. We tested that generality with a proteome-scale structural screen, and separately asked
whether host–bacterial protein interaction is predictable by a graph neural network. Both return
nulls, and in both cases the informative content is in the controls.

In the structural screen, SLE autoantigens are **not** more likely than human control proteins
matched on subcellular compartment, length and AlphaFold confidence to have a bacterial structural
lookalike (risk difference +0.0215, 95% CI [−0.0469, +0.0945], p = 0.62; gut-restricted +0.0255,
p = 0.385). Three positive controls behave as specified: human Ro60 recovers the *Deinococcus
radiodurans* ortholog at TM 0.953, PDC-E2 recovers its bacterial ortholog, and insulin is correctly
missed at TM 0.136. Two apparent positives were traced to artefacts — a secondary similarity signal
that proves **stronger for archaea (+0.151) than bacteria (+0.125)**, and a threshold-dependent
result surviving Bonferroni that disappears when a 16:1 imbalance in database target counts is
equalised.

In the link-prediction benchmark, a heterogeneous GraphSAGE beats a degree baseline under an edge
split (separability 0.595 vs 0.572) but its score is **inverted in the same direction as degree**;
under a cold-start split it collapses to 0.524 and the inversion disappears. A matched-capacity
ablation without message passing is at chance in both splits, so ESM-2 embeddings contribute
nothing. The model is a better estimator of node degree, not of biology.

We report both nulls with the confounds that produced the apparent positives, and argue that in this
area the binding constraints are evidence availability and label construction rather than model
capacity.

---

## 1. Introduction

Greiling *et al.* (2018) showed that gut commensal orthologs of the Ro60 autoantigen trigger lupus
autoimmunity: patient sera immunoprecipitated commensal Ro60 ribonucleoproteins, human Ro60-specific
CD4 memory T-cell clones responded to Ro60-containing bacteria, and germ-free mice monocolonised
with a Ro60-ortholog commensal developed anti-human-Ro60 responses with glomerular immune-complex
deposits. This is one autoantigen in one system.

Structural search has since become cheap enough to ask whether the pattern generalises. Foldseek
makes proteome-scale structural comparison tractable, and the approach has precedent in
host–pathogen systems. The standing objection to computational mimicry screens is that sequence and
structural similarity are abundant by chance, and that candidate lists are easy to produce and hard
to believe. The statistical design is therefore not a detail of such a study; it is the study.

We ask two questions:

1. **Is Ro60-type commensal mimicry general** — across the gut microbiome, and across the
   autoantigen repertoire?
2. **Is host–bacterial protein interaction predictable** from sequence and interaction topology?

Both are answerable either way. Broad mimicry would be significant; Ro60 being close to unique is an
equally significant constraint on a hypothesis treated as general.

---

## 2. Study 1: structural mimicry screen

### 2.1 Design

**Autoantigen set.** Human-source SLE epitopes from IEDB (DOID:9074), collapsed to unique source
proteins, giving **155 autoantigens** after removing antigen-receptor chains (see §2.5).

**Control set.** Human reviewed proteins excluding all IEDB autoantigens for SLE, RA, T1D and MS,
matched to each case on **subcellular compartment**, **length (±25%)** and **mean pLDDT (±5)**, at
1:3. An exclusion-free "unselected" control set was built in parallel to expose ascertainment bias
rather than hide it.

**Screen.** Foldseek against the AlphaFold/Swiss-Prot database. The gate is **TM > 0.60 and
E < 1e-9**, fixed before the control search ran.

**Primary statistic.** The difference in the fraction of proteins with a gate-level bacterial hit,
tested by permuting case/control membership *within* matched strata, with bootstrap confidence
intervals over strata.

The analysis script asserts that label-permuted input returns a null risk difference, and the test
suite invokes it.

### 2.2 Positive controls

| Control | Required | Observed |
|---|---|---|
| Ro60 (`P10155`) → bacterial ortholog | must be recovered | `Q9RUW8` *D. radiodurans*, **TM 0.953**, E = 8.9e-40; next hit TM 0.25 |
| PDC-E2 (`P10515`) → bacterial ortholog | should be recovered | `Q9R9N3` *Sinorhizobium*, TM 0.668, E = 2.2e-51 |
| Insulin (`P01308`) | must be **missed** | best of 261 bacterial hits: **TM 0.136**, E = 12.1 |

The insulin result is a measured bound: a 15-residue mimic inside a non-homologous enzyme does not
register structurally at all. Any null this screen returns is a null about *domain-scale* mimicry,
and the insulin control is the evidence for saying so rather than merely conceding it.

`P10515` is itself in the SLE case set, so it is a recall check rather than an independent control.

### 2.3 Result

| Analysis | Cases | Controls | Risk difference | p |
|---|---|---|---|---|
| **Primary** (pLDDT-matched) | 28/122 | 73/351 | **+0.0215** [−0.0469, +0.0945] | **0.62** |
| Relaxed matching | — | — | +0.0176 [−0.0516, +0.0891] | 0.63 |
| Unselected controls | — | — | +0.048 | 0.129 |
| **Gut-restricted** (237 genera) | 23/140 | 54/389 | **+0.0255** | 0.385 |
| Severity-tiered SLE | — | — | −0.016 | 0.81 |
| Sequence channel | — | — | −0.002 | 1.00 |
| Epitope concentration | 0.082 observed | 0.083 null | — | — |

Autoantigens are not more likely than matched controls to have bacterial structural lookalikes;
bacterial matches do not concentrate at known epitopes.

### 2.4 Two apparent positives, both artefacts

**The secondary statistic is conservation, not mimicry.** Mean best-TM difference remains **+0.114,
p = 0.0001** after matching. Tested for bacterial specificity:

| Target domain | Cases | Controls | Difference |
|---|---|---|---|
| Bacteria | 0.776 | 0.651 | +0.125 |
| **Archaea** | 0.680 | 0.530 | **+0.151** |
| Eukaryota | 0.932 | 0.893 | +0.039 |

The gap is **larger for archaea than bacteria**. Archaea are not what the commensal-mimicry
hypothesis concerns, so a signal stronger against archaea is not evidence for it. SLE autoantigens
in this set are more often ancient conserved proteins with prokaryotic homologs *of any kind* than
their matched controls.

**A threshold-dependent result is database composition.** At TM > 0.6, E < 1e-5 on the unselected
controls, the risk difference is **+0.108, p = 0.0041**, surviving Bonferroni over a 12-cell grid,
with bacteria beating archaea — the direction mimicry predicts. The database holds **90,798
bacterial targets against 5,639 archaeal**, 16:1, so a bacterial search gets sixteen times as many
chances to clear any threshold. Restricting both domains to a fixed random 5,639 targets removes the
effect.

### 2.5 Confounds found and removed

| Confound | Effect |
|---|---|
| **pLDDT mismatch** between cases and controls | +0.0535 (p = 0.12) → **+0.0215 (p = 0.62)**; ~60% of the apparent effect |
| **13 antigen-receptor chains** in the case set | IG/TR chains appear in IEDB because epitopes were mapped *on* receptors |
| **Negative-only epitopes** | 2,830 of 4,142 placements (68%) were peptides *tested and found negative*; counting them inverts their meaning |
| **16:1 target-count imbalance** | see §2.4 |
| **Low-complexity composition** | drove a nominal sequence-channel positive (0.17 vs 0.10, p = 0.0001) |

### 2.6 Scope: what the gate can and cannot resolve

Szymula *et al.* (2014) report T-cell mimicry between Ro60 371–381 and bacterial vWFA/BatA peptides.
Querying Ro60's vWFA domain (residues 372–489, the paper's own boundaries) against the database
returns 237 hits. **33 bacterial vWA domains clear TM ≥ 0.60; none clears E ≤ 1e-9**, the best being
E = 2.0e-02. Our own positive control `Q9RUW8`, queried as a 118-residue domain, scores TM 0.972 but
**fails the gate at E = 3.2e-08**, passing only because the full-length query reaches E = 8.9e-40 —
a gap of 32 orders of magnitude for the same protein pair.

Three independent reasons make that mimicry axis invisible here: the paper's organisms are absent
from the reviewed database; a ~118-residue domain at 17–20% identity cannot reach E ≤ 1e-9 whatever
its TM; and the paper's own instrument was BLAST plus manual selection plus a T-cell assay, so its
hits were never search-significant and were not required to be.

We did **not** relax the threshold post hoc. Discovering that a pre-specified gate is unreachable at
domain scale is a finding about resolution, not a licence to loosen it until something appears.

**Supported claim:** *no excess of bacterial structural similarity in SLE autoantigens over
compartment-, length- and confidence-matched controls, at the resolution of reviewed proteomes, for
whole-protein-scale similarity.*

---

## 3. Study 2: link prediction

### 3.1 The evidence problem

Supervised link prediction requires labelled interactions. Querying five curated databases through
PSICQUIC (22 Dec 2026) returns **55,843 human/non-human interactions and zero involving any of eight
gut commensal taxa**, checked in both directions. Predicted interaction sets for the same question
are obtainable at a scale of 677,364 pairs. This is treated at length in a companion note; here it
determines the design: we train on **host–pathogen** data, where experimental labels exist, and
treat that as the positive control for the method.

### 3.2 Design

**Data.** 4,259 unique experimentally supported human–bacterial interactions extracted from IntAct
(2,272 human and 1,806 bacterial proteins), ~97% from pooled yeast two-hybrid screens of *Y.
pestis*, *B. anthracis* and *F. tularensis*.

**Negatives.** Sampled to match each positive's endpoint degrees, leave-one-out so that a held-out
positive's endpoints are matched on *training* degree, and restricted to within the same screen
organism — a pooled screen of one organism carries no evidence about another, so an unrestricted
negative is an untested pair rather than a negative.

**Features.** ESM-2 650M mean-pooled embeddings, padding and special tokens masked, z-scored on
training nodes.

**Models.** Bipartite heterogeneous GraphSAGE, and a matched-capacity encoder **without message
passing** as the ablation. Early stopping on a validation fold carved from train; the test fold is
scored once. Five seeds.

**Metric.** Separability, `max(AUROC, 1 − AUROC)`. A score below 0.5 is informative with its sign
flipped, and reporting signed AUROC alone would conceal an inverted artefact — as it would have here.

### 3.3 The degree bar

Degree-matched sampling **reduces but does not remove** the degree shortcut: separability 0.56–0.59,
with confidence intervals excluding 0.5. The cause is structural. **67% of human proteins have
exactly one positive edge**, so under an edge holdout their training degree is 0 — and no negative
can have training degree 0, because every protein in the dataset exists only by virtue of a positive
edge. "Training degree 0" therefore implies "held-out positive", and node sampling cannot close that
channel. Widening the node universe with proteins carrying no recorded interaction is the principled
fix, at the cost of importing study bias.

**The bar is therefore the degree baseline, not 0.5.** This was fixed in writing before any model
was trained.

### 3.4 Result

Mean separability over five seeds:

| Split | degree | random | MLP (no graph) | **HeteroSAGE** |
|---|---|---|---|---|
| **edge** | 0.572 | 0.513 | 0.508 | **0.595** |
| **cold-start** | 0.548 | 0.514 | 0.514 | **0.524** |

Signed AUROC, which carries the interpretation:

| Split | degree | MLP | **HeteroSAGE** |
|---|---|---|---|
| edge | 0.428 (inverted) | 0.492 | **0.405 (inverted)** |
| cold-start | 0.452 (inverted) | 0.504 | **0.516 (forward)** |

**ESM-2 features carry no usable signal.** The no-message-passing ablation is at chance in both
splits: a 650M-parameter protein language model, given both partners' sequences, cannot separate an
observed interaction from a degree-matched unobserved one.

**The graph model's advantage is the degree artefact.** HeteroSAGE beats the degree baseline on the
edge split, but is inverted in the same direction and slightly stronger — a better estimator of
degree, not a model of biology.

**Under cold-start it collapses.** With no human protein shared between train and test, HeteroSAGE
falls below the degree baseline, barely above random, and the inversion disappears. The signal was a
property of which proteins had been seen, not of the proteins.

### 3.5 Controls

| Control | Expectation | Observed |
|---|---|---|
| Random node features, no graph | chance | 0.485 |
| Random node features, with graph | slightly above chance | 0.520 |
| Random scores | chance | 0.513 / 0.514 |
| Degree baseline | detects the known artefact | 0.572 / 0.548, inverted |
| Held-out pair in message-passing graph | assertion fails | never triggered |

The pipeline reports chance when given nothing and detects the artefact known to be present.

---

## 4. Limitations

**Study 1.** The screen runs on reviewed (Swiss-Prot) proteomes, which contain almost no gut
commensals: *Faecalibacterium* 1 reviewed protein, *Roseburia* 2, *Prevotella* 15, against
*Escherichia* 24,480. The structures exist in AlphaFold DB; they are not in the reviewed subset.
This bounds every claim in §2. The gate resolves whole-protein orthology and not sub-domain motif
mimicry (§2.6). The sequence channel has no working positive control, so its null describes an
instrument of unknown sensitivity. Mimicry as published is not gut-specific: the most potent mimic
reported by Szymula *et al.* is from an oral organism selected from an oral database, so restricting
to gut genera excludes by construction the most potent known instance of the phenomenon.

**Study 2.** ~97% of positives are pooled yeast two-hybrid from three pathogens — noisy and
pathogen-biased. ESM-2 takes 1,022 residues and **26.8% of rows involve a longer protein** (longest
8,797 aa); chunk-and-average would cover the full sequence and is not done here. Negatives are
unobserved pairs, not verified non-interactors. One architecture was tested with a small
early-stopped sweep; the ablation result suggests features rather than architecture are the binding
constraint, but this is not an architecture search.

---

## 5. Discussion

Both studies return nulls, and in both the controls carry the information.

The structural screen's value is not that it found nothing but that it can distinguish finding
nothing from failing to look. Two analyses in it would have been reportable as positives: a
secondary statistic at p = 0.0001, and a threshold cell surviving Bonferroni correction at
p = 0.0041. Each dissolved under a specificity control that could have gone the other way — the
archaeal comparison, and target-count equalisation. Neither control is expensive; both are omitted
routinely.

The link-prediction study shows the same pattern in a different register. A model that beat its
baseline on the conventional split was exploiting an artefact that an inverted-AUROC check and a
cold-start split exposed. Reporting signed AUROC against a 0.5 null — the default — would have
concealed it twice over.

What limits progress in this area is not model capacity. For gut commensals specifically there is no
experimental evidence base at all, and where labels exist they are often constructed in ways that do
not separate two populations. Those are tractable problems, but they are problems of data rather
than architecture, and they are not solved by a larger model.

**A null, reported with its controls, is a result.** The alternative — a candidate list with no
defensible null — is cheap to produce and worth correspondingly little.

---

## Methods summary

Full detail, every intermediate measurement and every dated correction are in `RESULT.md`,
`ppi/RESULTS.md` and `ppi/DATASET_AUDIT.md` in the repository. Figures regenerate from versioned
data with `make all`. Test suites cover label-permutation nulls, matching tolerances, exact epitope
placement, split leakage, and embedding batch-invariance.

## Data and code availability

https://github.com/KaustuvBhattarai/KyroForm-Nexus

## Competing interests

A previous project by the author claimed a graph neural network result for host–microbiome
interaction prediction. The author's audit established that the result did not exist; that work is
retained unmodified on the repository's `archive/gnn-v1` branch, and the dataset critique in §3.1
and the companion note is the author's audit of his own prior data.

## References

1. Greiling TM, Dehner C, Chen X, *et al.* Commensal orthologs of the human autoantigen Ro60 as
   triggers of autoimmunity in lupus. *Sci Transl Med.* 2018;10(434):eaan2306. PMID 29593104.
2. Szymula A, Rosenthal J, Szczerba BM, Bagavant H, Fu SM, Deshmukh US. T cell epitope mimicry
   between Sjögren's syndrome Antigen A (SSA)/Ro60 and oral, gut, skin and vaginal bacteria.
   *Clin Immunol.* 2014;152(1-2):1-9. PMID 24576620.
3. Langefeld CD, Ainsworth HC, Cunninghame Graham DS, *et al.* Transancestral mapping and genetic
   load in systemic lupus erythematosus. *Nat Commun.* 2017;8:16021. PMID 28714469.
4. van Kempen M, Kim SS, Tumescheit C, Mirdita M, Lee J, Gilchrist CLM, Söding J, Steinegger M.
   Fast and accurate protein structure search with Foldseek. *Nat Biotechnol.*
   2024;42(2):243-246. (Published online 8 May 2023.)
5. Lin Z, Akin H, Rao R, *et al.* (15 authors; Rives A, senior). Evolutionary-scale prediction of
   atomic-level protein structure with a language model. *Science.* 2023;379(6637):1123-1130.
   doi:10.1126/science.ade2574.

*All references verified against the publisher record (Crossref and PubMed). Note that Foldseek is
frequently cited as 2023 from its online-first date; the issue is 42(2), February 2024.*
