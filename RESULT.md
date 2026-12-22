# Ro60 positive-control gate — PASSED (20 Dec 2026)

Reproduce: `./gate_ro60.sh` (exit 0 = pass). Foldseek 8/da3e122, AFDB v6, 95 structures.

## Positive arm

Every gut-commensal TROVE-domain protein that has an AlphaFold structure finds human Ro60
(P10155) as its **rank-1** hit out of 51 human targets:

| Query | Organism | E-value | TM-score | % identity | qcov |
|---|---|---|---|---|---|
| Q8A6W0 | *B. thetaiotaomicron* VPI-5482 | 1.6e-18 | **0.829** | 16.2% | 0.97 |
| A0A0D0HE00 | *Prevotella pectinovora* | 1.0e-18 | 0.798 | 16.0% | 0.96 |
| A0A7W6MY93 | *Butyricimonas faecihominis* | 2.6e-18 | 0.756 | 15.3% | 0.96 |
| A0A5P8E871 | *Pseudoprevotella muciniphila* | 8.5e-17 | 0.805 | 17.0% | 0.96 |

`Q8A6W0` is a *B. thetaiotaomicron* Ro60 ortholog. (CORRECTED 21 Dec: it is the VPI-5482 strain's
entry, but Greiling et al. never name VPI-5482 — their Methods say a primary human isolate of
*B. theta*. The species matches; the strain claim was mine, not theirs.) The
method recovers the one commensal mimicry system with human serological and T-cell evidence
behind it, unprompted.

**The 16% sequence identity is the whole argument for this approach.** At that identity with
TM-score 0.83 and 97% coverage, the relationship is unambiguous structurally and marginal-to-
invisible to identity-based search. This is the capability Foldseek adds, demonstrated rather
than asserted.

Two of the six gut TROVE proteins (A0ABZ0FRQ7, A0ABX7H457, both *Butyricimonas*) have no AFDB
entry. Not biological misses — an AFDB coverage gap, and a real one to budget for.

## Negative arm — the result that matters more

**17 of 30** non-TROVE *Bacteroides* proteins hit human Ro60 *at some level*, and for 4 of them
P10155 was the single best hit. Bare "does it hit Ro60" is therefore uninformative.

Effect size separates them completely:

| | E-value | TM-score | qcov |
|---|---|---|---|
| TROVE queries (n=14) | 1.0e-18 – 4.6e-10 | 0.656 – 0.829 | 0.92 – 0.97 |
| Controls (n=17) | 7.8e-2 – 3.9e0 | 0.162 – 0.499 | 0.11 – 0.86 |

An **eight-order-of-magnitude gap** in E-value, no overlap in TM-score. Gate thresholds set from
this: E < 1e-9 and TM > 0.60.

This is the project's central premise confirmed on real data in its first hour: a hit list without
a null is worthless, and the same screen that looks convincing on hit/no-hit is decisive only on
effect size.

## Sequence vs structure on the same known-true pair

Tested whether a sensitive sequence search could replace the structural screen (which would have
removed the need for bacterial structures entirely). It cannot. Human Ro60 (P10155) against the
full *B. thetaiotaomicron* proteome (4,782 sequences), MMseqs2 `-s 7.5`:

| Method | Rank of Q8A6W0 | E-value | Query coverage | Verdict |
|---|---|---|---|---|
| MMseqs2, max sensitivity | 2 | **1.24** | 21% (113/538 aa) | indistinguishable from noise — the rank-1 hit Q8A2H1 is a false positive at the *same* E-value |
| Foldseek, structural | 1 | **1.6e-18** | 97% | decisive |

Eighteen orders of magnitude. This is the empirical answer to "why not just BLAST it?" and it should
be a figure in the paper — the reviewer question answered with a measurement on the one pair where
ground truth is known.

Consequence: **no cheap sequence prefilter.** Bacterial structures are required, so the acquisition
problem below is real and cannot be designed around.

## Structure acquisition — the bulk routes do not exist

| Route | Verdict |
|---|---|
| AFDB per-proteome tars | **48 organisms only**, none of them *Bacteroides*, *Parabacteroides*, *Faecalibacterium*, *Eubacterium* or *Odoribacter*. Nearest gut species are *E. coli* and *C. jejuni* |
| `foldseek databases Alphafold/Proteome` (1.8 GB) | Same 46 taxids; **0 hits** for any gut taxid |
| `afdb50` (122.6 GB) | Cluster representatives only — **demonstrably excludes Q8A6W0**, which is absent from a server search that returned hits down to E=9.1. Inadequate at any size |
| Full `afdb` (491.5 GB) | Exceeds the 348 GB free on this disk; Cα-only coordinates |
| Foldseek web server | Works, returns taxonomy, but caps at 1,000 hits, has no working taxonomic filter (`taxFilter` is silently ignored — the server returned an identical cached ticket), and searches afdb50, so it inherits the cluster-representative gap. Good for spot checks, not the screen |
| **Per-accession fetch** | The only viable route. ~180 KB/structure as bcif; measured 5.6/s at 16 parallel but hit hard HTTP 429 throttling with no `Retry-After`, still throttled a minute later |

**Scope implication:** the plan's "~50 species ≈ 240,000 proteins" is not affordable against that
throttle. A live fetch of the *B. theta* proteome alone ran at ~0.25/s — about 5 h for one
organism, 75 h for a 15-species panel — because it spent most of its time in 429 backoff. 404s ran
at 8%, not the 2% estimated. The per-accession route was abandoned at 314/4,782.

## The route that works: search clusters, then expand them

Reframing solved it. Instead of fetching bacterial proteomes to search *against*, use the 663 human
structures as **queries** against the clustered database, then expand each hit cluster to its
members and filter those to gut taxa.

Validated end to end on the positive control:

1. `Q8A6W0` belongs to **UniRef50_W8F621** ("TROVE domain-containing protein", 360 members).
2. A server search of human Ro60 against `afdb50` finds that cluster.
3. Expanding the cluster gives 299 valid UniProtKB members (61 are UniParc `UPI...` entries with no
   AFDB structures, and one invalid id fails the whole bulk request, so they must be filtered out).
4. Filtering members to gut genera returns **Q8A6W0** (*B. theta*) and `A0A0D0HE00`
   (*Prevotella pectinovora*).

So the positive control is recoverable with **zero bacterial proteome downloads**. The
cluster-representative limitation that disqualified `afdb50` as a target database is exactly what
makes it the right one here — it finds the protein family, and taxonomy filtering picks the gut
members out afterwards.

The cluster is environmental-dominated (*Chryseobacterium* 77, *Hymenobacter* 64, *Mucilaginibacter*
32) with only 2 gut members, independently confirming the Pfam-based finding that gut Ro60 orthologs
are genuinely rare.

**Adopted:** the public Foldseek server as the search engine, with UniRef50 expansion and taxonomic
filtering downstream. Zero disk. A local 122.6 GB `afdb50` copy was started and cancelled; it is the
better endpoint for iteration but is not bought before the pilot says there is something to measure.

**Server cap, measured 21 Dec 2026 — it does not censor the positive control.** The 1,000-hit limit
is applied at search time, not at display: the raw `.m8` download carries exactly 1,000 lines and
`/api/result/{id}/1` returns an empty second entry, so there is no pagination and no way to raise it.
But the 1,000th Ro60 hit sits at **E = 9.149**, i.e. the search exhausted everything significant well
inside the budget. So the cap is only a problem for queries where it actually binds, and that is
measurable per query: record the worst-hit E-value alongside the hits. A query whose 1,000th hit is
still significant is censored and must be re-run locally; one whose tail is noise is complete.

**The server rejects `.bcif`.** `P10155.bcif` returns job status `ERROR`; the identical structure as
`.pdb` runs. The 648 `bcif` files in `data/struct/human_q` are therefore unusable for this route and
case structures are refetched as PDB into `data/struct/case_pdb` (`fetch_pdb.sh`).

Hit records carry `taxId` and `taxName`, and each job returns a Kraken-style taxonomy report, so
bacterial hits can be separated without a UniProt round-trip.

## MHC-II layer: unavailable as planned

NetMHCIIpan 4.3 and MixMHC2pred 2.1 are both academic-licence-only and require an institutional
email at a publicly funded institution. No such affiliation is available, so **binding prediction is
out**, and IEDB's `mhc_ii` standalone carries the same restriction.

Replacement: use IEDB's **recorded** MHC class II restriction annotations rather than predicting
binding — for each candidate, report which overlapping human epitopes have experimentally
determined class II restriction, and to which alleles. This is weaker evidence (it says the human
epitope is presented, not that the bacterial peptide is) and must be described as such, but it is
licence-free, uses measurement instead of prediction, and cannot be accused of dressing up a
predictor's output as immunology.

## Two findings that correct the plan

1. **Gut Ro60 orthologs are rare, not abundant.** The plan said "328 TROVE proteins in
   Bacteroidetes, abundant in gut taxa." Wrong emphasis: of those 328, only **6** are in gut
   genera. The rest are environmental — *Chryseobacterium* (82), *Hymenobacter* (67),
   *Mucilaginibacter* (30), *Flavobacterium* (26). Corrected in the plan.

2. **Environmental TROVE proteins mimic human Ro60 just as strongly as gut ones**
   (TM 0.66–0.81 vs 0.76–0.83). Ro60-orthology is a conserved-domain property, not a gut-specific
   one. So gut residence cannot be inferred from structural similarity, and the planned non-gut
   bacterial control set is load-bearing rather than a nicety. Any claim that gut organisms are
   special has to come from exposure/abundance, not from the structural signal.

## Set construction — two data-quality traps caught

**1. IEDB's `source_organism_iris` filter is not an exact-taxon filter.** Querying human-source
SLE epitopes returned 230 source antigens, of which **62 were not human**: mouse (26), bovine (13),
rat (9), Tasmanian devil (8), *T. cruzi* (2), dog, rabbit. The field matches taxonomic relatives.
Several are genuine SLE antigens under the wrong species' accession (e.g. P62315, an Sm-D ortholog),
so the error is invisible by eye — the protein names look right. Corrected by post-filtering on
UniProt `organism_id:9606`: **168 human SLE autoantigens**.

**2. "Autoantigen" is a low-specificity label outside SLE.** Unique source antigens per disease,
after full pagination (the API silently caps at 10,000 records per request, and `offset` requires
an `order` parameter or it 400s):

| Disease | Epitopes | Unique source antigens | Share of reviewed human proteome |
|---|---|---|---|
| SLE | 4,316 | 230 (168 human) | 1.1% |
| MS | 8,923 | 2,823 | 14% |
| RA | 27,045 | 5,524 | 27% |
| T1D | 15,405 | 6,920 | **34%** |

The union is **11,632 of 20,429** reviewed human proteins — 57% of the proteome is an "autoantigen"
for at least one of the four. T1D's and RA's sets are evidently proteome-wide serological screens,
not curated antigen lists. Two consequences: the control-exclusion list is appropriately
conservative, but **the planned SLE-vs-RA/T1D/MS disease comparison is not valid as designed**,
because the sets differ in curation quality by an order of magnitude rather than in biology.

## Matched control set

`build_controls.py` — 495 controls, 1:3, matched to 167 of 168 cases on primary subcellular
compartment and length (±25%), drawn from reviewed human proteins excluding all 11,632 IEDB
autoantigens. Length medians: cases 298.5, controls 283. Seeded (`random.seed(0)`), with two
assertions that fail the build if a known autoantigen enters the controls or the length medians
diverge by >15%.

Case-set composition worth noting for the conservation control: **39% nuclear** — the Sm/La/Ro
picture. Nuclear proteins are disproportionately conserved nucleic-acid-binding proteins with
genuine bacterial homologs, which is precisely the confound the screen has to survive.

## Shortcuts taken

`shortcut: human control targets are 40 arbitrary reviewed cytoplasmic proteins in a 420-580 aa
band, not matched on fold class or pLDDT; upgrade to the matched background before any enrichment
statistic is computed (Stage 2).`

`shortcut: thresholds E<1e-9 / TM>0.60 are fitted to this 95-structure sample, not validated;
re-derive on the full screen before using them to call candidates.`

## "Gut resident" — defined from a catalogue, before the hits were looked at

The gate used a hand-written genus grep. That is the post-hoc set definition the design forbids, so
it is replaced by `build_gut_set.py` → `data/sets/gut_genera.tsv`, derived from the **MGnify
human-gut genome catalogue v3.0 (UHGG)**, `genomes-all_metadata.tsv`
(sha256 `dd3cbd4efdb6235c037c59aa3f4ef4559d92534ba01059c4badaa0de592f95b9`, 286,596 genomes,
6,442 species representatives, 119,346 distinct human gastrointestinal samples). Every genome in it
came from a human GI sample, so membership is a property of a published, versioned catalogue rather
than of my judgement.

Per genus the table records genomes, species representatives, and **sample prevalence** — the
fraction of the 119,346 samples that contributed a genome of that genus. Prevalence is the better
metric because genome count tracks assembly effort.

**Threshold fixed 21 Dec 2026, before any screen hit was classified: a genus is gut-resident if its
sample prevalence is ≥ 0.1% (≥ 119 samples).** That admits **237** of 1,341 genera. The full table
is kept so sensitivity to the threshold can be reported rather than assumed.

| Prevalence cut | Genera admitted |
|---|---|
| ≥ 0.1% | 237 |
| ≥ 0.5% | 87 |
| ≥ 1% | 51 |
| ≥ 5% | 6 |

It separates the cases that matter by three orders of magnitude: *Bacteroides* 14.6% of samples,
*Phocaeicola* 9.5%, *Roseburia* 7.1% — against *Flavobacterium* 0.003% (3 genomes) and
*Chryseobacterium* 0.002% (2 genomes), the environmental genera that dominate the Ro60 cluster.
*Hymenobacter* and *Mucilaginibacter* do not appear in the catalogue at all. So the environmental
control set stays genuinely non-gut under this definition.

`shortcut: genus-level matching, because Foldseek returns NCBI organism names and the catalogue is
GTDB-typed; a non-gut species inside a gut genus therefore counts as gut. Tighten to species once a
GTDB->NCBI mapping is in place.`

## The server will not serve the screen — it says so

A sequential run of the 162 case structures stopped at **31/162**. The server's own reply:

```json
{"status":"RATELIMIT","reason":"The Foldseek server is a shared resource. If you submit a lot of
 jobs, other Foldseek users ..."}
```

That, and not the hit cap, is what rules the public server out for the screen. It remains the right
tool for spot checks and for the Ro60 gate. The run was stopped rather than paced around the limit.

### Prebuilt Foldseek databases, sizes measured 21 Dec 2026

| Database | Download | Note |
|---|---|---|
| `afdb_swissprot` | 1.5 GB | reviewed only, v6 |
| `afdb_proteome` | 1.7 GB | 48 organisms, 0 gut taxids — already ruled out |
| `cath50` / `pdb100` | 0.9 / 2.2 GB | experimental structures only |
| `teddb_afdb50` | 59.5 GB | TED domains at 50%, but built on AFDB **v4** |
| `afdb50` | 114.1 GB | v6; what the server searches, so the gate carries over |
| `afdb` | 457.7 GB | exceeds free disk |

## Preliminary screen — 31 of 162 SLE autoantigens, against `afdb50`

Partial and not a result. Reported because two things in it change the design.

| | |
|---|---|
| Queries with ≥1 bacterial hit | 22/31 (71%) |
| Queries with bacterial hits at gate effect size (E<1e-9, qcov>0.6) | 10/31 |
| Bacterial hit records | 2,941 |
| **Queries censored by the 1,000-hit cap** (worst hit still E<1e-3) | **2/31 (6%)** |

**1. The cap barely bites.** 29 of 31 queries ran out of significant hits well inside 1,000; Ro60's
worst hit is E=9.99. The censoring argument I used against the server route was overstated — it is
the rate limit that disqualifies it, not the cap.

**2. The conservation confound is visible immediately, before any control.** The bacterial-hit-rich
queries are conserved metabolic and nucleic-acid-binding enzymes — α-enolase `P06733` (322 bacterial
hits, best E=6.4e-53), citrate synthase `O75390`, ATP synthase subunit a `P00846`, COX1 `P00395`,
RNA Pol III `O14802`. Every one is a real autoantigen *and* a protein with genuine bacterial
orthologs. Without the matched controls this would read as a spectacular positive result, and it is
mostly phylogeny.

### A set-construction fix the partial screen exposed

**13 of the 168 case accessions are immunoglobulin or T-cell receptor chains** — `IGHV3-30`,
`IGHV3-9`, `IGLV4-69`, `IGLC7`, `IGLL5`, `IGHG1`, `P0DP02`, `TRBV20-1`, `TRBV9`, `TRBV7-8`,
`TRBV12-3`, `TRBC1`, `P0DTU4`. They are in IEDB because epitopes were mapped *on* antigen receptors,
not because they are disease autoantigens. All of them returned zero bacterial hits, so keeping them
would deflate the case hit rate and bias the screen toward a null.

**Pre-specified exclusion:** drop accessions whose primary gene symbol matches `^(IG[HKL]|TR[ABGD])`.
(`HSPA5`/BiP matches a naive name regex via "immunoglobulin heavy chain-binding protein" and is a
genuine autoantigen — filter on gene symbol, not protein name.) Case set: 168 → 155.

## A second positive control — and a deliberate negative one

The single-control weakness is the biggest threat to any null this screen returns. Two literature
pairs, both checked against the published record rather than recalled:

| Control | Human protein | Bacterial counterpart | Expectation |
|---|---|---|---|
| **PDC-E2 / PBC** — recall, easy | `P10515` ODP2_HUMAN, which UniProt itself names "70 kDa mitochondrial autoantigen of primary biliary cirrhosis" | *Novosphingobium aromaticivorans* lipoylated E2 subunits; patient serology plus a mouse model (Selmi 2003, Mattner 2008) | **Must be recovered.** A true lipoyl-domain ortholog, so the structural channel has no excuse |
| **insB:9-23 / T1D** — recall, hard | `P01308` insulin, 110 aa | *Parabacteroides distasonis* hprt, peptide hprt4-18 (Girdhar K, Huang Q, *et al.*, **PNAS 2022;119(31):e2120028119**, doi:10.1073/pnas.2120028119) | **Expected to be missed.** A 15-residue mimic in a non-homologous enzyme; if the structural channel found it that would be surprising |

The hard control is the more useful of the two: it puts a measured bound on what a structural screen
cannot see, which is what makes a null interpretable rather than merely unfalsified.

Two caveats recorded rather than buried. *Novosphingobium* is **absent from UHGG v3.0** and
*Sphingomonas* has 3 genomes in 119,346 samples, so PDC-E2 tests recall against a literature mimic
but says nothing about gut residence. And bacterial PDC-E2 is a genuine ortholog, exactly like
commensal Ro60 — so both positive controls test the same easy regime, which is why the insulin
control matters.

I had recalled the T1D paper as "Hebbandi Nanjundappa et al., Cell 2017". That is wrong; it is Huang
et al., PNAS 2022. Caught by checking, which is the whole reason the plan requires checking.

## Local search, 2.5 GB: the pilot that the server could not run

`afdb_swissprot` (1.5 GB download, 2.5 GB built, AFDB v6, reviewed proteins only) searched locally
with `foldseek easy-search`, `--max-seqs 10000 -e 10`, TM-score in the output.

| | |
|---|---|
| Ro60 (`P10155`) alone | **10 s** |
| All 149 case structures | **75 s**, 363,549 hits, every query returned |

For comparison the server managed 31 of 162 in roughly an hour before refusing. Whatever database we
end up searching, it is searched locally.

### Both positive controls recovered; the hard one missed, as designed

| Control | Best bacterial hit | TM | E | Verdict |
|---|---|---|---|---|
| Ro60 `P10155` | `Q9RUW8` *Deinococcus radiodurans* (Rsr, the first-characterised bacterial Ro60) | **0.953** | 8.9e-40 | recovered; next hit is TM 0.25, a clean cliff |
| PDC-E2 `P10515` | `Q9R9N3` *Sinorhizobium* | 0.668 | 2.2e-51 | recovered |
| Insulin `P01308` | best bacterial hit of 261 | **0.136** | 12.1 | **missed — noise.** The *P. distasonis* hprt4-18 mimic is invisible to structural search |

The insulin result is the useful one. It is a measured bound: a 15-residue mimic inside a
non-homologous enzyme does not register structurally at all. Any null this screen returns is a null
about *domain-scale* mimicry, and the insulin control is the evidence for saying so rather than
merely conceding it.

`P10515` is also in the SLE case set, so it is not an independent control. Noted rather than hidden.

### The confound, visible before a single control was run

32 of 149 cases have a bacterial hit at TM > 0.6 and E < 1e-9. The roster: α-enolase `P06733`
(TM 0.964), glucose-6-phosphate isomerase `P06744` (0.993), HSP60 `P10809` (0.681), BiP `P11021`
(0.949), β-actin `P60709` (0.927), COX1 `P00395` (0.980), citrate synthase `O75390` (0.988). Every
one is a genuine autoantigen *and* a protein with real bacterial orthologs. Reported without a
matched control this is a spectacular-looking positive result and almost all of it is phylogeny.
This is why the control set, not the hit list, is the finding.

### What the 114 GB would buy — measured on the 31 queries that have both

The 31 queries the server completed against `afdb50` can be compared directly with the same 31
against the 2.5 GB database (E < 1e-9, qcov > 0.6, the criteria the server reports):

| | `afdb50` (114 GB) | `afdb_swissprot` (2.5 GB) |
|---|---|---|
| Queries with ≥1 gate-level bacterial hit | **10 / 31** | 7 / 31 |
| Gate-level bacterial hit records | 848 | 1,665 |
| Ro60 gate-level bacterial hits | **153** | **1** |

The two find overlapping but different query sets: `afdb50` finds candidates for `P01730` (CD4),
`O60814` (histone H2B) and `A0A2R8Y619` that Swiss-Prot has nothing for, while Swiss-Prot returns
more hits per query where it has any, because it is not truncated at 1,000.

Read carefully, that table says **the 2.5 GB database loses about 30% of the queries that have
anything to find**, and is far thinner per family (1 bacterial Ro60 against 153). Thinness per family
matters less than it looks, because quantification happens by expanding the family against all of
UniProtKB rather than by counting database hits — one representative is enough to *name* the family.
Coverage of which families get discovered at all is the real cost.

### The expansion key has to change for the small database

`Q9RUW8` sits in `UniRef50_Q9RUW8` (29 members). `Q8A6W0`, the *B. theta* Ro60 the gate is built on,
sits in `UniRef50_W8F621` (360 members). UniRef50 clusters are disjoint, so **expanding the
Swiss-Prot hit by UniRef50 cannot reach the positive control.**

Both proteins carry Pfam **PF05731 (TROVE)**, and that family has 1,662 bacterial members of which 6
are in gut genera, `Q8A6W0` among them. So on the small database the expansion key must be **domain
family (Pfam/InterPro), not 50%-identity cluster** — which is arguably the better unit for mimicry
anyway, at the cost of the specificity a 50% cluster gives. On `afdb50` the UniRef50 route is already
validated end to end.

### The small-database architecture passes the gate end to end

```
human structure -> local Foldseek vs afdb_swissprot -> bacterial hit -> Pfam family
                -> all bacterial UniProtKB members -> UHGG prevalent-genus filter -> gut candidates
```

Run on Ro60: `P10155` → `Q9RUW8` (TM 0.953) → **PF05731** → 1,662 bacterial members → **28 in
prevalent gut genera, `Q8A6W0` among them.** `gate_ro60.sh`'s criterion is met with no large
download at all.

The 28: *Bacteroides thetaiotaomicron*, *Prevotella pectinovora*, *Butyricimonas* (3 spp.),
*Clostridium* (13 spp.), *Acinetobacter* (5), *Klebsiella* (2), *Salmonella* (3).

**Third correction to the plan's Ro60 counts.** The plan said 328 Bacteroidetes TROVE proteins,
"abundant in gut taxa". My 20 Dec correction said only 6 were in gut genera. Both came from
hand-written genus greps. Against the UHGG definition the answer is **28**, and the *Acinetobacter*,
*Klebsiella* and *Salmonella* entries are exactly where genus-level matching is too coarse — these
are gut-detected but not commensals in the sense the hypothesis means. The figure to quote is 28
with that caveat attached, not 6 and not 328.

## A confound in the control set itself — caught before the headline statistic

Mean pLDDT from the B-factor column of every case and control structure (`plddt.py`):

| Set | n | Median mean-pLDDT |
|---|---|---|
| Cases | 149 | **83.1** |
| Matched controls | 448 | **76.6** |

The cases are better folded than the controls matched to them, by 6.6 pLDDT. And structure quality
predicts structural hits:

| | n | Median mean-pLDDT |
|---|---|---|
| Cases **with** a gate-level bacterial hit | 32 | **89.0** |
| Cases **without** | 117 | 80.4 |

Pearson **r(mean pLDDT, best bacterial TM) = +0.409** across the 149 cases.

So a case/control difference of 6.6 pLDDT, on a covariate correlated r=0.41 with the outcome, sits
inside the primary comparison. **Part of any apparent enrichment would be structure quality rather
than biology.** `build_controls.py` matches on compartment and length only — the open `shortcut:`
in its docstring — and this is the measurement that converts that shortcut from a tidy-up into a
blocker. Matching must include a pLDDT band before the primary statistic is quoted as a result.

Matching on pLDDT needs structures for the control *pool*, not just the drawn controls, which is the
chicken-and-egg problem: ~10,700 eligible pool members, ~300 KB each. Two ways out, neither taken yet
— iteratively fetch candidates within band until 1:3 is filled, or post-stratify the existing sets by
pLDDT band and accept the power loss.

## First enrichment statistic — 21 Dec 2026

`enrich.py`, written and committed before the control search was run. 144 matched strata
(144 cases, 397 controls), stratified permutation with labels permuted *within* stratum,
10,000 permutations, bootstrap over whole strata.

```
cases with a gate-level bacterial hit:    32/144   (22.2%)
controls with a gate-level bacterial hit: 67/397   (16.9%)

PRIMARY   risk difference   = +0.0535   95% CI [-0.0140, +0.1242]   p = 0.1215
SECONDARY mean best-TM diff = +0.1586   95% CI [+0.1230, +0.1935]   p = 0.0001

self-check: mean risk difference under 200 permuted labellings = -0.0041 (null, as required)
```

**The primary test is null.** SLE autoantigens are not significantly more likely than
compartment- and length-matched human proteins to have a bacterial structural lookalike at
TM > 0.6 / E < 1e-9. The confidence interval crosses zero.

**The secondary test is significant and must not be reported as a result.** A mean best-TM
difference of +0.159 at p = 0.0001 looks decisive, and it is the exact signature of the confound
measured an hour earlier: cases exceed their controls by 6.6 mean pLDDT, and mean pLDDT correlates
r = +0.41 with best bacterial TM. Better-folded proteins align better against everything. A
continuous similarity score is sensitive to that; a thresholded gate is much less so, which is
precisely why the two statistics disagree in this direction.

Taking the +0.159 at face value would reproduce the original project's failure in a new costume —
a striking p-value standing on an uncontrolled covariate. The secondary statistic is uninterpretable
until the controls are matched on pLDDT, and the pre-specification is what makes it possible to say
so rather than to quietly promote whichever number came out smaller.

Caveats that stand regardless: searched against reviewed proteins only (2.5 GB), which the 31-query
comparison suggests loses about 30% of discoverable queries; thresholds inherited from the Ro60 gate
and not validated; no epitope-overlap layer yet; a single disease.

## Decision: reviewed-only database (user, 21 Dec 2026)

The screen runs on `afdb_swissprot` (2.5 GB built). `afdb50` is not downloaded. The known cost is
recorded above: roughly 30% of discoverable queries are lost relative to `afdb50` on the 31-query
comparison, and that figure goes in the limitations, not in a footnote.

## Epitope layer

`fetch_epitopes.sh` re-pulled SLE epitopes with the fields the first pull omitted (the saved
`iedb_SLE.json` held only two). 5,026 records. `map_epitopes.py` locates each linear peptide inside
its parent antigen's UniProt sequence by **exact substring match only** — an approximate match would
invent a coordinate, which is the precise failure mode this project exists to correct.

| | |
|---|---|
| Records | 5,026 |
| Placed | 3,937 → **4,142 placements** over **142 antigens** |
| Dropped: peptide absent from parent sequence | 609 (13%) |
| Dropped: no parent antigen | 162 |
| Dropped: not a linear peptide | 119 |
| Dropped: non-human host response | 104 |
| Dropped: **mimotope** | 95 |

The mimotopes are a trap worth naming: phage-display peptides that mimic dsDNA are recorded as SLE
epitopes but are not epitopes of any human protein. The 609 unplaceable peptides are most likely
isoform or precursor-numbering mismatches; they are counted and dropped rather than fuzzy-matched.

### MHC class II — read off allele names, not the class field

IEDB's `mhc_classes` and `mhc_allele_names` arrays are **not parallel**: 178 of 451 records with both
disagree in length, and an allele list can contain `"human"` or `"mouse"` where
`mhc_allele_resolutions` is `"class"`, meaning species-and-class only with no allele. Joining the two
fields produces class I alleles on rows tagged class II. Restriction is therefore taken from the
allele **name** (`^HLA-D[PQR]`).

**148 placements carry an allele-level human class II restriction.** The commonest:
HLA-DR (57, low resolution), DRB1\*01:01 (47), **DRB1\*15:01 (24)**, DPA1\*02:01/DPB1\*14:01 (16),
**DRB5\*01:01 (12)**, **DR3 (11)**, DRB1\*04:01 (10).

That gives the risk-versus-non-risk differential the plan asked for without a licensed predictor:
DRB1\*15:01, DRB5\*01:01 and DR3/DRB1\*03:01 are the SLE-associated class II alleles,
DRB1\*01:01 and DRB1\*04:01 are not. It is measurement rather than prediction, which is the point —
but 148 placements is a thin layer and must be reported as suggestive, never as a result. A
specific-allele claim also needs a citable source for SLE risk alleles; not yet obtained.

### Epitope concentration: null

`epitope_overlap.py`. For each gate-level bacterial hit on a protein with placed epitopes, the
fraction of the aligned query block that is epitope-covered, against a null that slides the block to
a random position in the same protein (10,000 draws, block and protein length preserved).

| | Observed | Null |
|---|---|---|
| All 6,809 pairs over 29 proteins | 0.085 | 0.087 |
| The 288 pairs where the test has power (block < 50% of protein) | **0.026** | **0.026** |

**No concentration at epitopes.** One of 288 powered pairs reaches p < 0.05 where 14.4 are expected
by chance.

The power split matters and is why both rows are shown. 5,502 of 6,809 alignments cover ≥90% of the
query protein — whole-chain ortholog matches — and for those the sliding-window null has almost no
freedom, so the test cannot detect concentration even in principle. Quoting the all-pairs row alone
would be reporting a null from a test that could not have come out otherwise. The honest claim is
the restricted one.

The deficit of significant pairs relative to chance (1 vs 14.4) indicates the null is conservative
for sparse epitope coverage, where window sums are lumpy and discrete. Worth fixing before this is
written up; it does not change the direction of the result.

The one pair that does reach nominal significance: α-enolase `P06733` × `O30885`, TM 0.966,
212-residue block, observed epitope fraction 0.387 against a null of 0.213, p = 0.026 — which
survives no multiple-testing correction and sits on the most conserved protein in the set.

### SLE class II risk alleles — source and caveats

Risk/non-risk split for the differential, with a verified citation (Crossref record checked):

> Langefeld CD, Ainsworth HC, Graham DSC, Kelly JA, Comeau ME, *et al.* **Transancestral mapping and
> genetic load in systemic lupus erythematosus.** *Nature Communications* **8**:16021 (2017).
> doi:10.1038/ncomms16021

| | Alleles | In our 144 class II placements |
|---|---|---|
| **Risk**, named in Langefeld's main text | the **DR3** and **DR15** haplotypes (DRB1\*03:01, DRB1\*15:01, linked DRB5\*01:01) | DRB1\*15:01 (20), DRB5\*01:01 (12), DR3 (11) |
| **Not named as risk** — *not* the same as "shown to be non-risk" | DRB1\*01:01, DRB1\*04:01 | DRB1\*01:01 (47), DRB1\*04:01 (10) |

> **CORRECTED 21 Dec 2026.** An earlier version of this table labelled DRB1\*01:01 and DRB1\*04:01
> "non-risk" and cited Langefeld for it. **Langefeld's main text names only DR3 and DR15 as risk
> haplotypes and does not mention those two alleles at all.** Citing a paper for a claim it does not
> make is the specific failure the audit of the previous project found eight times over, and it
> happened here in my own writing within a day of my restating the rule. Any per-allele contrast
> needs a source that actually makes per-allele calls, or it must be framed as "named vs not named",
> which is much weaker and is what the table now says.

Two caveats that have to travel with any differential computed from this:

1. **The causal variant is contested.** DRB1\*03:01's association may be substantially carried by the
   C4 locus, and DRB1\*15:01's by linkage with the XL9 region, rather than by peptide presentation by
   the DR molecule itself. A presentation-mediated interpretation is therefore an assumption, not a
   given.
2. **Ancestry.** DRB1\*03:01 is rare in East Asian populations and the strongest class II signal in
   African-ancestry cohorts is DRB1\*15:03, not \*15:01. A risk/non-risk dichotomy built on European
   data does not transfer.

Directly relevant to the positive control: DRB1\*03:01's association is reported as strongest in
**anti-Ro and anti-La antibody-positive** SLE, which is the serological subset Ro60 defines. That
connects the HLA layer to the Ro60 anchor rather than leaving it as a separate bolt-on, and it is
the one place where this thin layer may be worth more than its record count suggests.

## Primary result, on pLDDT-matched controls — 21 Dec 2026

Same pre-specified test, controls now matched on compartment, length **and** mean pLDDT
(median difference −0.6, down from +6.6).

| | Strict 1:3 | Relaxed 1:1–3 |
|---|---|---|
| Strata | 122 cases, 351 controls | 128 cases, 359 controls |
| Cases with a gate-level bacterial hit | 28/122 (23.0%) | 29/128 (22.7%) |
| Controls | 73/351 (20.8%) | 75/359 (20.9%) |
| **PRIMARY** risk difference | **+0.0215**, 95% CI [−0.0469, +0.0945], **p = 0.62** | **+0.0176**, CI [−0.0516, +0.0891], **p = 0.63** |
| **SECONDARY** mean best-TM diff | +0.1142, CI [+0.0794, +0.1480], p = 0.0001 | +0.1089, CI [+0.0745, +0.1422], p = 0.0001 |
| Label-permutation self-check | −0.0071 (null) | −0.0098 (null) |

**The primary test is null, and more clearly so than before.** Matching on pLDDT removed about 60%
of the apparent effect: +0.0535 at p = 0.12 became +0.0215 at p = 0.62. SLE autoantigens are not
more likely than matched human proteins to have a bacterial structural lookalike. The result is
stable across both matching schemes, so it does not hang on the 1:3-versus-1:1–3 choice.

### The surviving secondary signal is not mimicry — it is conservation

The mean best-TM difference stays at +0.11, p = 0.0001, after pLDDT matching. Rather than report that
as a weak positive, it can be tested directly: if it reflects *commensal* mimicry, it must be
specific to bacteria. Best TM-score per query by target domain, same 131 strata (human self-hits
excluded):

| Target domain | Cases | Controls | Difference |
|---|---|---|---|
| **Bacteria** | 0.776 | 0.651 | **+0.125** |
| **Archaea** | 0.680 | 0.530 | **+0.151** |
| Eukaryota | 0.932 | 0.893 | +0.039 |

**The gap is larger for Archaea than for Bacteria.** Archaea are not what the commensal-mimicry
hypothesis is about, so a signal that is *stronger* against archaea than against bacteria is not
evidence for it. The small eukaryotic gap is a ceiling effect — TM to eukaryotic homologs is near
saturation in both groups. The honest reading: SLE autoantigens in this set are more often ancient,
conserved proteins with prokaryotic homologs *of any kind* than their matched controls are, and the
secondary statistic measures that, not mimicry.

A likely mechanism for the residual, worth testing before write-up: the control pool excludes all
11,632 IEDB autoantigens, and well-studied conserved proteins are more likely to appear in IEDB at
all, so the exclusion preferentially strips conserved proteins out of the control pool. That is
ascertainment bias entering through the exclusion list rather than through the case set — exactly the
"autoantigens are just well-studied proteins" objection, arriving by an unexpected route.

## Where this leaves the question

> *How general is Ro60-type commensal mimicry — across the gut microbiome, and across the autoantigen
> repertoire?*

On this evidence: **not general.** Three independent tests, all null —

1. autoantigens are no more likely than matched controls to have bacterial structural lookalikes
   (p = 0.62);
2. bacterial matches do not concentrate at known epitopes (0.026 observed vs 0.026 null);
3. the one non-null statistic is stronger for archaea than bacteria, so it is conservation rather
   than mimicry.

Meanwhile the positive controls work: Ro60 recovers *Deinococcus* Rsr at TM 0.953 and expands to
*B. theta* `Q8A6W0`; PDC-E2 recovers its bacterial ortholog. The pipeline finds real mimicry where
real mimicry is known to exist, and finds no general pattern beyond it.

That is a publishable constraint on a hypothesis the field treats as general, and it is the outcome
the design was built to be able to report. Bounds that must travel with it: reviewed proteins only
(~30% of discoverable queries lost), domain-scale structural similarity only (the insulin control
shows peptide-scale mimicry is invisible), a single disease, 24 of 155 cases unmatched and
systematically the long/poorly-folded ones, and unvalidated thresholds.

## Threshold sensitivity — the null is not uniform, and that is reported, not buried

`shortcut:` in `RESULT.md` flagged that TM > 0.60 / E < 1e-9 were inherited from the Ro60 gate and
never validated. Sweeping the primary statistic over a 4x3 grid (relaxed set, pLDDT-matched):

| TM > | E < 1e-5 | E < 1e-9 | E < 1e-20 |
|---|---|---|---|
| 0.50 | **+0.099  p = 0.023** | +0.007  p = 0.885 | +0.003  p = 1.000 |
| 0.60 | **+0.100  p = 0.024** | +0.018  p = 0.634 | +0.003  p = 1.000 |
| 0.70 | +0.045  p = 0.269 | +0.018  p = 0.629 | +0.003  p = 1.000 |
| 0.80 | +0.026  p = 0.542 | +0.008  p = 0.871 | −0.002  p = 1.000 |

At the full 10,000 permutations the two loose-E cells hold: TM > 0.50 / E < 1e-5 gives
**+0.0993, 95% CI [+0.0159, +0.1841], p = 0.0229** (53/128 cases vs 113/359 controls), and
TM > 0.60 / E < 1e-5 gives **+0.0998, CI [+0.0156, +0.1882], p = 0.0237**.

**So the headline null holds at the pre-specified threshold and at every stricter one, but reverses
to a nominal positive at the loosest E-value cut.** That has to be stated plainly:

- The pre-specified cut (E < 1e-9) was fixed before this analysis and stands as primary. The answer
  there is null.
- The grid is 12 highly correlated tests. Two nominal hits at p ≈ 0.023 do not survive even a crude
  Bonferroni correction (0.05/12 = 0.0042), so this is not a positive result.
- But it is not nothing either, and it points somewhere specific: E ≈ 1e-5 with TM ≈ 0.5-0.6 is
  exactly the band where genuine remote homology and structural false positives are hardest to tell
  apart. Whether the extra case hits there are real is the question a validated threshold would
  answer, and nothing in this screen answers it.

Reporting only the pre-specified cell would be defensible and would also be the kind of selective
presentation this project exists to stop doing. Both go in.

## Ascertainment test — toggling only the autoantigen exclusion

The residual secondary signal was hypothesised to come from the control pool's exclusion list: all
11,632 IEDB autoantigens for SLE/RA/T1D/MS are removed from the pool, and well-studied conserved
proteins are more likely to be in IEDB at all. `build_controls.py --no-exclusion` runs the identical
compartment/length/pLDDT matching with the exclusion switched off, isolating that one variable.

**First result, before any search was run.** Matching rate against the same 155 cases:

| Control pool | Eligible | Cases matched | pLDDT median difference | Cases dropped for want of in-caliper controls |
|---|---|---|---|---|
| Exclusion **on** (11,632 removed) | 10,720 | 131/155 | −0.7 | 18 |
| Exclusion **off** | 19,925 | **147/155** | **+0.0** | **2** |

Removing the exclusion takes unmatched cases from 18 to 2 and the pLDDT difference to exactly zero.
The exclusion list is not removing arbitrary proteins — it is removing the proteins that most
closely resemble the cases on compartment, length and fold confidence. That is what an ascertainment
confound looks like from the inside, and it was visible from the matching rate alone.

It also explains the 24 unmatched cases reported above as a limitation: they are largely an artefact
of the exclusion, not of the proteome.

### Ascertainment: the exclusion list shifts conservation, but only slightly

Best shape-match score per query by target domain, same strata, human self-hits excluded:

| Control pool | Bacteria | Archaea | Eukaryota |
|---|---|---|---|
| Exclusion **on** (filtered) | 0.651 | 0.530 | 0.893 |
| Exclusion **off** (unselected) | 0.669 | 0.551 | 0.906 |
| **Cases** | **0.776** | **0.680** | **0.932** |
| case − filtered | +0.125 | +0.151 | +0.039 |
| case − unselected | +0.110 | +0.141 | +0.028 |

So the exclusion does remove conserved proteins from the control pool — but it accounts for only
about 12% of the gap (+0.125 → +0.110). **My hypothesis was right in direction and wrong in
magnitude.** The gap is a property of the case set, not of the exclusion: SLE autoantigens in this
set really are more often ancient, conserved proteins than matched human proteins, however the
controls are drawn.

### The threshold-dependent positive was database composition, not biology

On the unselected controls — the better control set: perfect pLDDT match, 147/155 cases matched, no
exclusion-driven depletion — the loose threshold gave a stronger result than before:

| Threshold | Bacteria | Archaea |
|---|---|---|
| TM > 0.6, E < 1e-9 (pre-specified) | +0.048, p = 0.129 | — |
| TM > 0.6, E < 1e-5 | **+0.108, p = 0.0041** | +0.063, p = 0.134 |

p = 0.0041 survives a crude Bonferroni over the 12-cell grid (0.05/12 = 0.0042), and bacteria beat
archaea, which is the direction mimicry predicts. For a while this looked like a real, specific,
threshold-dependent signal.

**It is not.** The database holds **90,798 bacterial targets against 5,639 archaeal** — 16:1. A
bacterial search therefore gets 16 times as many chances to clear any threshold, so "bacteria beats
archaea" on a thresholded count is expected with no biology at all, and the archaea comparison is not
a valid specificity control for the binary statistic as it stands. Restricting both domains to a
fixed random 5,639 targets (same subset for cases and controls, seeded):

| Domain | Targets | Risk difference | p |
|---|---|---|---|
| Bacteria | 5,639 | **+0.0276** | **0.565** |
| Archaea | 5,639 | +0.0553 | 0.123 |

The bacterial enrichment vanishes and archaea is again numerically larger. **The loose-threshold
positive was target-count artefact.**

Two lessons recorded rather than smoothed over. First, the specificity control I used to dismiss the
continuous statistic was itself confounded, and I used it for several steps before checking its
database composition — the right reflex was to ask "how many targets does each domain actually have?"
before drawing any conclusion from the comparison. Second, a conclusion that survives only at one
threshold and one domain, in a 16:1 unbalanced database, is exactly the shape of a result that should
be stress-tested before it is believed, including when it is one's own.

### Final position

The screen's answer does not depend on the control scheme, the matching ratio, or the threshold once
target counts are equalised. **Commensal mimicry of SLE autoantigens is not general beyond Ro60.**

| Test | Result |
|---|---|
| Enrichment vs compartment/length/pLDDT-matched controls | **null** (p = 0.62 filtered, p = 0.13 unselected) |
| Same, exclusion-free control pool, 147/155 cases | **null** |
| Same, loose threshold, target counts equalised | **null** (p = 0.57) |
| Concentration at known epitopes | **null** (0.026 observed vs 0.026 null) |
| Positive control Ro60 | **recovered**, TM 0.953 → `Q8A6W0` |
| Positive control PDC-E2 | **recovered** |
| Hard negative control (insulin peptide mimic) | **missed**, as designed |

## The coverage limitation is far worse than first reported — correction

The reviewed-only database was chosen on my estimate that it "loses about 30% of discoverable
queries", measured on 31 queries. **That estimate was right for what it measured and badly wrong as a
guide to this study's question.** Two measurements made afterwards:

### 1. The headline statistic never restricted to gut bacteria

`enrich.py` filtered hits on `_Bacteria` in the lineage and nothing else. Of the 10,811 gate-level
bacterial hits counted for the case set, only **18.8%** are in prevalent gut genera. The genera most
hit are *Escherichia* (512), *Bacillus* (438), *Staphylococcus* (393), *Streptococcus* (325),
*Salmonella* (312), *Pseudomonas* (302), *Mycobacterium* (295), *Burkholderia* (289) — laboratory
strains and pathogens. The question being answered was therefore "do SLE autoantigens have bacterial
lookalikes among well-studied bacteria", not the question on the label.

Fixed: `GUT_ONLY=1` restricts scoring to the UHGG prevalent genera. The result survives the fix —
risk difference **+0.0255, p = 0.385** at the pre-specified threshold, +0.0183, p = 0.674 at the
loose one — so the conclusion stands, but it now answers the question asked. The secondary statistic
falls from +0.099 to +0.055.

### 2. Swiss-Prot has essentially no gut commensals

Reviewed vs unreviewed UniProt entries per genus:

| Genus | Reviewed (searchable here) | Unreviewed (invisible here) |
|---|---|---|
| *Bacteroides* | 1,468 | 210,576 |
| *Phocaeicola* | 272 | 46,367 |
| ***Faecalibacterium*** | **1** | 44,371 |
| ***Roseburia*** | **2** | 30,723 |
| *Prevotella* | 15 | 76,251 |
| *Escherichia* | 24,480 | 149,177 |

All of Swiss-Prot holds 337,425 reviewed bacterial proteins, and *Escherichia* alone is 7% of them.
*Faecalibacterium prausnitzii*, among the most abundant commensals in the human gut, contributes
**one**. *Roseburia* contributes two.

So the screen as run is not 30% blind to gut commensals; for the dominant commensal genera it is
effectively **totally** blind, and the surviving "gut-resident" hits come from *Bacteroides*,
*Escherichia*, *Klebsiella* and *Salmonella* — the gut genera that happen to be well studied.

**The structures exist.** Spot-checking unreviewed gut proteins against AFDB v6: `D4K0U8`, `D4JYC5`,
`D4K0Z0` (*Faecalibacterium*), `A0AAQ2UBJ9` (*Roseburia*), `I8WKG9`, `I8ZLQ5`, `I8ZXG4`
(*Phocaeicola*) all return 200. Seven of nine resolve. They are simply absent from the 2.5 GB
reviewed-only database.

### Routes evaluated for closing this, and their costs

| Route | Verdict |
|---|---|
| Pfam-family expansion from the human side | **Dead on cost.** 583 human queries carry 629 distinct Pfam families; PF00012 alone has 40,334 bacterial members. Millions of accessions, and per-accession AFDB fetching runs below 1/s |
| `ESMAtlas30` (MGnify metagenomic proteins — exactly the missing population) | **102.4 GB** and carries **no taxonomy**, so it could not be filtered to gut organisms even with the disk |
| `teddb_afdb50` (TED domains) | 59.5 GB, but built on AFDB **v4** |
| **`afdb50`** | **114.1 GB**, v6, holds TrEMBL-derived cluster representatives, so gut commensals are represented. ~6–9 h to download and build. 311 GB free |

**Honest consequence.** On the reviewed-only database the defensible claim is narrower than what has
been written above: *mimicry of SLE autoantigens by well-characterised bacteria is not general.*
Claiming anything about the gut microbiome requires a database that contains gut commensals.

## Three corrections from the disease-comparison work (21 Dec 2026)

### 1. 68% of the "known epitopes" were peptides that tested NEGATIVE

IEDB records failed assays as well as passing them, and `map_epitopes.py` treated every record as an
epitope. Of 4,142 placements, **2,830 (68%) came from records carrying only `Negative` qualitative
measures** — peptides tested and found *not* to be epitopes. Calling those "known epitopes" inverts
their meaning, and the epitope-overlap test ran on all of them.

Fixed: placement now requires at least one positive measure. The table falls from 4,142 placements
over 142 antigens to **1,312 over 141**. Re-running the overlap test on the corrected table:

| | Observed | Null |
|---|---|---|
| All pairs (positive-only epitopes) | 0.082 | 0.083 |

**The epitope null survives the correction**, independently reproduced here and by the subagent that
found it. But the layer is a third of the size it was, and the class II count falls from 148 to 144.

### 2. The cross-disease comparison is dead, and the reason is worse than "curation depth"

The plan's SLE-vs-RA/T1D/MS comparison was already flagged invalid on set-size grounds. The actual
mechanism is sharper. Counting positive-evidence antigens and asking how many a single IEDB reference
accounts for:

| Disease | Positive antigens | Top single reference supports |
|---|---|---|
| **RA** | 5,586 | **4,848 (87%)** |
| **T1D** | 7,822 | **5,963 (76%)** |
| MS | 3,000 | 1,682 (56%) |
| **SLE** | 292 | 79 (**27%**) |

RA's and T1D's antigen sets are each essentially one proteome-scale screen. A pre-specified
evidence-depth ladder (≥2 references, ≥3 references, T-cell evidence, ≥2 non-screen references) was
applied identically to all four diseases and **no rung recovers comparability** — the best is 7.6x
apart, and the ≥2-references rung makes it *worse* (48x), because T1D antigens appear in several
screens that each count as independent. The per-disease bar needed to shrink RA/T1D/MS to SLE's size
is ≥26, ≥92 and ≥69 references against SLE's 2.

A post-hoc variant does pass at 2.5x, and is recorded as inadmissible: it was chosen after being seen
to work, it is a knife-edge, and it strips 80-96% of RA/T1D/MS antigens while SLE barely moves, so
what survives is not a sample of their autoantigen repertoires.

**Verdict: drop the cross-disease comparison.** Keep one methods sentence stating why.

### 3. Severity-tiered SLE — the honest replacement, and it is null

Splitting the 155 cases into well-attested (≥2 independent references) and single-report:

| Tier | Strata | Risk difference vs matched controls | 95% CI |
|---|---|---|---|
| Well-attested | 97 | +0.057 | [−0.010, +0.131] |
| Single-report | 41 | +0.073 | [−0.057, +0.203] |
| **Difference** | | **−0.016** | **[−0.162, +0.121], p = 0.81** |

Null across every robustness variant tried (relaxed controls, gut-only, T-cell evidence, non-screen
references; p = 0.41 to 0.97). So the main null does not depend on how well attested an antigen is —
a useful robustness statement, though underpowered for effects below ~0.12-0.16.

Reported but not treated as a finding: the raw hit rate runs the *other* way (0.19 well-attested vs
0.29 single-report), because the tiers differ in length (median 246 vs 453 aa) and pLDDT (84.6 vs
77.9) — which is exactly what the matching removes, and a reminder of how much the matching is doing.

### 4. Seven screened cases have no positive SLE evidence at all

`O60812`, `P01730`, `P05114`, `P10909`, `P49747`, `Q05329`, `Q06828` — negative-only or non-human-host
records. Three more (`A0A5S8K779`, `A0A5S8K7A4`, `A0ACI8TB10`) have no positive evidence *and* no AFDB
structure, so they never entered the screen; that reconciles the count of 10 with the count of 7.

Sensitivity analysis excluding the 7:

| | Risk difference | p |
|---|---|---|
| All bacteria | +0.0550 | 0.0775 |
| Gut-restricted | +0.0294 | 0.3763 |

The cleanest case set nudges the estimate up and closer to the line without crossing it. The honest
statement is that membership in the case set should require a positive record, and that doing so does
not change the conclusion.

## Citation audit (21 Dec 2026)

Every citation checked against Crossref/PubMed records, never against memory or search summaries.
Full ledger in `paper/CITATIONS.md`. **Five were wrong, two of them mine in this document.**

| Citation | Status |
|---|---|
| Greiling 2018, Sci Transl Med 10(434):eaan2306, PMID 29593104 | **exact** |
| Langefeld 2017, Nat Commun 8:16021 | record exact; 3rd author is Cunninghame Graham DS, not Graham DSC |
| T1D mimic paper | **wrong twice.** Not "Hebbandi Nanjundappa, Cell 2017" (a real but different paper — a *Bacteroides* integrase mimotope of IGRP206-214), and not "Huang et al." either. It is **Girdhar K**, Huang Q (2nd of 11), *et al.*, PNAS 2022;119(31):e2120028119. A 2023 erratum exists |
| Foldseek | DOI and authors right; it is Nat Biotechnol **42(2):243-246**, online 2023, in print **2024** |
| Plasmodium screen (PMC11732093) | Muthye V, Wasmuth JD, Front Parasitol 2023;2:1162697. Its "control set" is 15 negative-control species |
| Host-microbe structural screen, bioRxiv 2024 | Penunuri G, Wang P, Corbett-Detig R, Russell SL. **Still a preprint** in every index checked |
| Selmi 2003 / Mattner 2008 (PDC-E2) | both exact. **But Mattner 2008 is a glycolipid/NKT-cell mechanism paper** and does not support "PDC-E2 mimicry causes disease" |
| UHGG catalogue v3.0 | **no dedicated paper exists.** Almeida 2021 covers lineage only; add Gurbich 2023, J Mol Biol 435(14):168016, plus a versioned URL and access date. v3.0 numbers must not be attributed to Almeida 2021 |
| AlphaFold DB v6 | cite **Bertoni** *et al.*, NAR 54(D1):D358-D362 — not Varadi — alongside Jumper 2021 |
| IEDB | Vita *et al.*, NAR 2025;53(D1):D436-D443, plus access date; the project queried the live API and stores no release number |

Two of those errors were mine, written today, in a document whose own rules forbid them: the
Langefeld non-risk attribution, and the VPI-5482 strain claim. Both are corrected in place above.
The lesson recorded rather than smoothed over: restating the "verify every citation" rule does not
substitute for applying it, and the failure mode is citing a real paper for a claim it does not make,
which no DOI check catches.

## A third positive control exists, and it is the one the design needs

**Ro60's vWA domain versus non-TROVE bacterial vWA proteins** — Szymula A, Rosenthal J, Szczerba BM,
Bagavant H, *et al.*, *Clin Immunol* 2014;152(1-2):1-9, doi:10.1016/j.clim.2014.02.004, PMID 24576620.
Title verified: "T cell epitope mimicry between Sjögren's syndrome Antigen A (SSA)/Ro60 and oral,
gut, skin and vaginal bacteria."

Why this is the right third control: the existing two (Ro60/TROVE, PDC-E2/lipoyl) are both
**whole-protein orthologs**, and insulin/hprt is a **peptide-scale miss**. Nothing tests the
**sub-domain scale in between** — and "this null is about domain-scale mimicry" is a claim this
record makes repeatedly with no control behind it.

- UniProt annotates `P10155` residues **361-538** (178 of 538) as a vWFA-like domain; the paper's
  own Discussion gives "the vWFA domain of Ro60 (amino acids **372-489**)". The control below uses
  the paper's boundaries, since the paper defines the mimicry axis being tested.
- The mapped epitope **371-381** (`FLLAVDVSASM`) lies inside it.
- Gut-commensal vWA members exist: *B. fragilis* BatA, `Q5LCG4` and `Q9X4N3`.

> **CORRECTED 21 Dec 2026, twice.** The line above originally read "each containing the paper's
> peptide exactly". I corrected that to "does not reproduce" on the grounds that neither `Q5LCG4`
> nor `Q9X4N3` contains Ro60 371-381 `FLLAVDVSASM`.
>
> **That correction was itself wrong, and in the same way as the error it replaced.** I tested the
> *human* peptide against a *bacterial* protein and reported its absence as if it refuted the claim.
> Szymula et al. never assert that BatA contains the Ro60 peptide. Having now read the paper
> (PMC4004658, verbatim), its Table 2 defines peptide **P100 = `IDIMLAIDVSTSMLA`, "BatA 88-102,
> *Bacteroides fragilis*"**. Checked against the fetched sequences: `IDIMLAIDVSTSMLA` begins at
> **residue 88 of both `Q5LCG4` and `Q9X4N3`** — the paper's protein and the paper's numbering,
> exactly. The 7/11 window `IMLAIDVSTSM` I reported as a refutation *is* the paper's match.
>
> Both errors share one cause: a claim entered this document before its source was read. The first
> time I accepted a subagent's string match without running it; the second time I ran a string match
> without checking what the source actually claimed. Running the test is not verification if the
> hypothesis under test is not the published one.

Caveats to carry: murine T-cell evidence only (HLA-DR3 transgenic hybridomas, no human data); it is
Ro60 again so not independent of control 1; the vWA MIDAS motif is fold-defining, so recovering BatA
cannot demonstrate mimicry-specific selectivity. Whether the current gate (E<1e-9, TM>0.60) fails a
~33%-coverage match is **an untested guess** — run both the full-length query and the 361-538 crop.

Rejected after checking: *Klebsiella* nitrogenase vs HLA-B27 (six-residue match, unrelated folds,
the association itself called unproven by a 2018 review); EBV EBNA1 vs GlialCAM (viral, both epitopes
in predicted disordered regions); *C. jejuni* vs GM1 (confirmed **glycan** mimicry, Yuki 2004, PNAS
101:11404 — unusable for a protein-structure screen). No other SLE gut mimic has a protein-level
structural basis beyond Ro60.

## Sequence channel — built, run, and null

The plan's second channel: MMseqs2 against bacterial reference proteomes, authoritative where pLDDT
is low and linear B-cell epitopes dominate. 138 UniProt reference proteomes, one per genus
(gut arm 347,369 sequences over 118 genera; non-gut 30,925 over 10; archaea 24,320 over 10),
186 MB, `mmseqs easy-search -s 7.5 -e 10`, 26 s, 19,345 alignments. Statistic pre-specified before
the search and identical in design to `enrich.py`.

| Group | Cases | Controls | Risk difference [95% CI] | p |
|---|---|---|---|---|
| All strata (147) | 34/147 (23.1%) | 100/428 (23.4%) | −0.002 [−0.066, +0.063] | 1.00 |
| **Low-confidence (57)** | 13/57 | 31/164 | +0.039 [−0.051, +0.136] | 0.50 |
| Higher-confidence (90) | 21/90 | 69/264 | −0.028 [−0.112, +0.060] | 0.62 |
| Interaction | | | +0.067 | 0.34 |

Null across a 4x3 sensitivity grid of E-value and coverage; best cell p = 0.11.

### The channel does not close the gap it was built to close

It was justified entirely by the disorder argument — SmB/B' (mean pLDDT 69.5) and La/SSB (74.5) are
the clinically central lupus antigens and the structural channel cannot see them.

| Antigen | MMseqs best gut-arm hit | Exact 8-mer positions matched (control baseline 1.9%) |
|---|---|---|
| SmB/B' `P14678` | **none** (best is archaeal, E = 0.32) | 0.9% |
| La/SSB `P05455` | **none** | 1.7% |
| U1A `P09012`, U1C `P09234` | none in gut arm | |

**The sequence channel is as blind to SmB/B' and La as the structural channel is.** The architectural
argument for having two channels was sound; the second channel did not deliver on it.

### Two nominal positives, both composition

1. **Exact 9-mer matching** (post hoc) gave +0.107, p = 0.015 overall and +0.190, p = 0.009 in the
   subgroup. Cases carry far more **low-complexity sequence** than their matched controls (0.17 vs
   0.10, p = 0.0001; 0.28 vs 0.16 in the subgroup) — which compartment/length/pLDDT matching does not
   remove. Excluding low-complexity k-mers: null (+0.064, p = 0.12). At equal target counts the
   contrast is as large against **non-gut** bacteria (+0.102) as against gut draws (+0.052).
2. **Epitope concentration in low-confidence antigens**, 0.460 vs null 0.358, p = 0.033 — comes
   entirely from 4 of 12 proteins whose matches span over half the chain, where the rotation null has
   no freedom. In the 8 powered proteins: 0.310 vs 0.273, p = 0.24.

Target-count equalisation again: raw hit rates track target counts (23.1% gut / 347k, 16.3%
non-gut / 31k, 18.4% archaea / 24k); cut to 24,320 each, gut is **not** richer (14.4% vs 16.3% vs
18.4%) and the risk difference is +0.002 (20 redraws, range −0.039 to +0.039).

### Positive controls for this channel: none works

| Pair | Result |
|---|---|
| Ro60 vs *B. theta* `Q8A6W0` | **missed** — no alignment at E ≤ 10. Consistent with the earlier measurement (MMseqs E = 1.24, rank 2, 21% coverage vs Foldseek 1.6e-18, 97%) |
| Ro60 vWA vs BatA | **missed** — 19-23 bits |
| insulin B:9-23 vs *P. distasonis* hprt | **inconclusive** — `A6LD70` residues 4-18 share 1/15 with insB:9-23; either that is not the paper's protein or the mimic is not identity-based |

So the sequence channel has **no working positive control for the mimicry class it was built to
detect**, and its null is therefore a statement about an uncalibrated instrument.

### The limitation that bounds it

**One reference proteome per genus.** Peptide-scale mimicry is species- and strain-specific, and
*B. fragilis* is absent from the target set (only *B. theta* represents *Bacteroides*), so BatA could
not have been recovered even by a perfect instrument. 119 of 237 prevalent genera have no UniProt
reference proteome at all — the GTDB-only `CAG-*`, `UBA*`, `ECMA0423` names, together 5.3% of
samples. The 118 named genera carry 75.6% of summed prevalence. *Escherichia* is in neither arm.

**Defensible sentence:** *no excess of sequence-detectable bacterial similarity in SLE autoantigens,
including poorly-folded ones, at the resolution of one reference proteome per prevalent genus.*

---

## Third positive control — the Ro60 vWFA domain, run 21 Dec 2026

`gate_vwa.sh`. Query: residues **372-489** carved from `AF-P10155-F1-model_v6`, original numbering
kept (882 atoms; self-check asserts >400). Target: `afdb_swissprot`, `-e 10`, `--max-seqs 2000`.
237 hits.

### Source, verified against the publisher record

**Szymula A, Rosenthal J, Szczerba BM, Bagavant H, Fu SM, Deshmukh US.** *T cell epitope mimicry
between Sjögren's syndrome Antigen A (SSA)/Ro60 and oral, gut, skin and vaginal bacteria.*
Clin Immunol. 2014;152(1-2):1-9. doi:10.1016/j.clim.2014.02.004. PMID **24576620**;
PMCID PMC4004658 (author manuscript; full text read verbatim, Abstract through Discussion).

Three facts from the paper that change how this control must be read:

1. **The mimics are near-matches, not exact ones.** Table 2's vWFA/BatA peptides sit at 11/15 to
   12/15 identity to the Ro60 15-mer `KRFLLAVDVSASMNQ`. The paper's criticality data name residues
   374-380 (A, V, D, V, S, A, S) as the determinants — a motif, not a string.
2. **They were found by BLAST and then hand-filtered**, with the stated criterion that the source
   organism appear in the **Human Oral Microbiome Database**. No E-value or identity threshold is
   given. Validation is T-cell hybridoma potency, not search significance.
3. **The most potent mimic is oral, not gut.** P106, `IDIVMAIDVSASMLS` (vWFA 92-106,
   *Capnocytophaga ochracea*), is "at least 60 fold more potent than the Ro60 peptide" itself.

### Result: recovers the gate, returns no bacterium at threshold

| | |
|---|---|
| Self-recovery | `P10155` at t=373-489, fident 1.000, qcov 0.992, TM 1.009 — carve and numbering correct |
| Ro60 orthologs | Mouse `O08848` TM 1.004 · *Xenopus* `P42700` TM 0.869 · *C. elegans* `Q27274` TM 0.972 |
| **Bacterial Ro60 ortholog** | **`Q9RUW8` (*D. radiodurans*) TM 0.972, qcov 0.983, fident 0.398, E = 3.2e-08** |
| Bacterial vWA, non-Ro60 | 33 clear TM ≥ 0.60 — *B. subtilis* `P70961` 0.714, `P70960` 0.662, then *Pectobacterium*, *Serratia*, *Yersinia*, *Erwinia*, *E. coli*, *Shigella* at 0.60-0.63 |
| Gut commensals | **none at any threshold** |
| **Passing both primary thresholds (TM ≥ 0.60 *and* E ≤ 1e-9)** | **6 hits, all eukaryotic.** Zero bacteria |

### What this control actually establishes

**The pre-specified E-value threshold is calibrated for full-length proteins and is unreachable at
domain scale.** `Q9RUW8` is this project's own positive control; queried as a 118-residue domain it
fails the gate at E = 3.2e-08, and passes only because the full-length query returns
**E = 8.9e-40** — a gap of 32 orders of magnitude between the same pair of proteins at
full-length and at domain scale.

> **CORRECTED 22 Dec 2026.** This sentence originally gave the full-length figure as E = 1.6e-18.
> That is `Q8A6W0`'s E-value from the reverse-direction search (gut TROVE query against human
> Ro60, table at the top of this file), not `Q9RUW8`'s. The correct value is **8.9e-40**, from the
> positive-control table above. The error strengthens rather than weakens the argument: the
> full-length/domain gap is 32 orders of magnitude, not 10. The wrong value also reached README.md
> and was published to GitHub before being caught; it is corrected there too.
Every bacterial vWA domain in the database clears the TM criterion and none comes within six orders
of magnitude of the E criterion (best: `P70960`, E = 2.0e-02). The earlier note that threshold
behaviour here was "an untested guess" is now resolved: the gate does fail a domain-scale match.

So the Szymula mimicry axis is invisible to this screen for **three independent reasons**, only one
of which is a coverage problem:

1. **Coverage** — *B. fragilis*, *Capnocytophaga*, *Prevotella disiens*, *B. finegoldii*,
   *B. intestinalis*, *Alistipes finegoldii* are all absent from Swiss-Prot.
2. **Threshold scale** — a ~118-residue domain at 17-20% identity cannot reach E ≤ 1e-9, whatever
   its TM-score.
3. **Detection class** — the paper's own instrument was BLAST plus manual selection plus a T-cell
   assay. Its hits were never search-significant and were not required to be.

Point 3 is the one that matters most for how the null is written. **The sequence channel's "BatA
missed, 19-23 bits" is not an instrument failure; it is the correct behaviour of a calibrated
instrument on a target that was never significant by search.** That row in the table above should be
read as such, not as a failed control.

### The limitation this creates for the gut framing

Szymula's strongest mimic is an **oral** organism, selected from an **oral** database, and the paper's
title names "oral, gut, skin and vaginal" bacteria in that order. A gut-restricted screen therefore
**excludes by construction the most potent known instance of the phenomenon it is testing.** This is
a design limitation of the gut restriction, not of the data, and it has to be stated: Ro60-type
mimicry as published is not a gut-specific claim, and `GUT_ONLY=1` narrows the question rather than
sharpening it.

### Not done, deliberately

Re-running the primary enrichment with a domain-scale threshold would be **post hoc**. The screen's
threshold was pre-specified; discovering that it is unreachable at domain scale is a finding about
the screen's resolution, not a licence to relax it until something appears. A domain-scale screen is
a separate, pre-specifiable study: segment both arms by Pfam domain, re-derive the null per domain
length, and fix the threshold before looking. Recorded here so it cannot later be presented as
having been planned.

**Bounded statement this control supports:** *the structural channel resolves whole-protein orthology
(Ro60/TROVE, PDC-E2/lipoyl) and does not resolve sub-domain motif mimicry of the kind Szymula
reported; the null applies to the former and is uninformative about the latter.*

## The threshold surface, and a claim of mine that it refuses (22 Dec 2026)

Built for the web app: the primary statistic recomputed across an 11 x 6 grid of structural
thresholds (TM 0.40-0.90 in steps of 0.05, crossed with E < 1e-3, 1e-5, 1e-9, 1e-15, 1e-20,
1e-30), 10,000 stratified permutations per cell, seed 0. Code `app/compute/robustness.py`,
grid `app/compute/data/robustness_grid.tsv`. The pre-specified cell reproduces the committed
result exactly -- 28/122 and 73/351, +0.0215, CI [-0.0469, +0.0945], p = 0.6229 -- to all four
printed decimals, because the implementation keeps `enrich.py`'s RNG draw order rather than
re-deriving the statistic.

**I had described this figure, before building it, as showing that no choice of threshold
rescues the null. It does not show that.**

| | |
|---|---|
| Cells | 66 |
| Nominally p < 0.05 | **22**, all positive |
| Surviving Bonferroni (alpha = 0.00076) | **0** |
| Smallest p | 0.0008, at TM 0.40-0.50 with E < 1e-30 (14/122 vs 18/351, RD +0.0635) |

The surface is **non-monotone**: enrichment appears at the loosest E cut (1e-5), vanishes at the
pre-specified 1e-9, and returns -- strongest -- at the tightest (1e-30). It also appears along the
TM 0.90 row. The pre-specified cell sits in a trough between those two regions.

### What that most likely is, stated as interpretation and not as measurement

Both significant regions are where "conserved homolog" dominates the hit set: E < 1e-30 selects
long, near-exact alignments, and TM >= 0.90 selects near-identical folds. This project has already
measured that the case set is more often ancient and conserved than its matched controls, and that
the effect is *larger against archaea (+0.151) than against bacteria (+0.125)* -- which is not what
a commensal-mimicry hypothesis predicts. The threshold surface is consistent with that same
confound reappearing at the extremes, rather than with mimicry becoming detectable there. I have
not measured this directly, and it should not be written up as though I had.

### How this must be presented

Not as a flat null. The honest statement is: **the result is not significant at the pre-specified
threshold, nominal significance exists elsewhere on the surface, and none of it survives correction
for having looked at 66 cells.** A reader who moves the thresholds will find p < 0.05, and the
figure has to tell them what that is worth before they find it, not after. The app shows a
significance contour and the multiplicity statement beside the grid for that reason.

One caveat carried from the implementation: stratum membership in `enrich.py` is
threshold-independent -- a query stays in the analysis if it has any bacterial hit at any E -- so
the denominators remain 122/351 across the whole grid while the numerators shrink. That is faithful
to the committed method, and it is why the tightest cells have so few hits in either arm.

### Why this is in the record

The grid was built to illustrate a conclusion I had already stated. It returned something else, and
the agent that built it said so rather than presenting the figure I had described. Had it done the
reverse, the app would now carry a confident caption that the underlying data does not support --
which is the precise failure this whole project exists to correct.

## Two presentation facts found while building the web app (22 Dec 2026)

Neither changes a result. Both are recorded because the app displays these numbers to people who
did not run the screen, and a number whose label overstates it is how the previous project failed.

### 1. 1,303 alignments score above the theoretical maximum of TM = 1

TM-score is bounded in [0, 1] by construction. Foldseek's `alntmscore` is an approximation, and in
this screen's output it exceeds 1 in a small minority of rows:

| Arm | Rows | TM > 1 | Share | Max |
|---|---|---|---|---|
| Cases (`cases_sp2.m8`) | 363,549 | 707 | 0.194% | 1.013 |
| Controls (`ctrl2_all.m8`) | 1,006,020 | 596 | 0.059% | 1.017 |

The excess is at most 1.7%, and the gate sits at TM > 0.60, so nothing downstream moves: a hit
scoring 1.013 passes exactly as a hit scoring 0.95 does. It is recorded because "TM-score 1.011"
read by a biologist means *identical structures*, and the honest gloss is that this is Foldseek's
approximate alignment TM, not a TM-align score. Values are shown unaltered in the app, with that
caveat attached, rather than clamped -- silently clipping to 1.000 would hide the approximation
instead of disclosing it.

### 2. The summary TM and the hit table answer different questions

`app/build_index.py` keeps the **top 15 bacterial hits by E-value** per query (plus the top 15 from
prevalent gut genera), while `best_bact_tm` in the summary is the maximum TM over **all** of that
query's bacterial hits. The two can disagree, and visibly do: NACA (`E9PAV3`) reports 1,264
bacterial hits and a best TM of 1.011, while its displayed table holds 26 rows topping out at 0.939
-- because the highest-TM hit does not rank in the top 15 by E-value.

Nothing is wrong with either number; they were simply never shown side by side before. The app now
states the ranking and the counts in the table header rather than letting a reader assume the table
is the whole hit list, which is the reading the earlier layout invited.
