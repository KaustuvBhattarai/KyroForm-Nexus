# Citation verification, 21 Dec 2026

Scope: Task 1 of the literature pass. Nothing here was written from memory. Every claim carries a status tag.
No existing file was edited. No git. No subagents. No database download, no alphafold.ebi.ac.uk, no Foldseek web server.

## How things were checked, and the status tags

Sources actually queried: Crossref API (`api.crossref.org/works/<DOI>`), PubMed esearch/esummary/efetch (NCBI E-utilities),
Europe PMC REST, bioRxiv API, NCBI PMC full-text XML (efetch db=pmc), UniProt REST (single-record and UniParc record lookups only,
not a download), the EBI FTP README for catalogue v3.0, and one WebSearch (summary only).

| Tag | Meaning |
|---|---|
| **VERIFIED** | Crossref record and PubMed record both read, agree with each other and with the reference string given |
| **CORRECTION** | Verified, but the reference as supplied or as used in the project differs; correction given |
| **ONE-SOURCE** | Only one index record read (named) |
| **FULLTEXT** | Statement read in the article text (PMC full text, named) |
| **ABSTRACT** | Statement read in the PubMed abstract only; full paper not read |
| **TITLE-ONLY** | Only the title/record seen. The paper's content was not read |
| **OWN-COMPUTATION** | I derived it from a UniProt record or a string search; not stated by a publication |
| **PROJECT-FILE** | Read from a file in this project, not from the literature |
| **SEARCH-SUMMARY** | Came from a search-engine summary. NOT verification |
| **UNVERIFIED** | Could not be checked. Do not cite |

## What was wrong (read this first)

| # | Where | Problem | Status |
|---|---|---|---|
| 1 | RESULT.md lines 298 and 309-310; the task brief | The T1D paper is cited as "Huang et al., PNAS 2022". **First author is Girdhar K.** Huang Q is the 2nd author of 11. The project's own "correction" paragraph (lines 309-310) swaps one wrong attribution for another. Correct: Girdhar K, Huang Q, Chow IT, et al. | CORRECTION |
| 2 | RESULT.md line 17-18: "Q8A6W0 ... *B. thetaiotaomicron* VPI-5482 ... Greiling et al.'s strain" | Greiling et al. name the species (*B. thetaiotaomicron*, Ro60 from faeces) but I could not find "VPI-5482", "5482" or "ATCC 29148" anywhere in the full text, and the Methods say they grew "**a primary human isolate of B. theta** (ref 59)". The strain identity is not supported and the Methods point the other way. The species-level statement is fine. | UNVERIFIED (strain), FULLTEXT (PMC5918293) |
| 3 | RESULT.md lines 546-547 (Langefeld) | Citation record is correct (title, journal, volume, article number, year, DOI). Minor: 3rd author is "Cunninghame Graham DS" (PubMed), not "Graham DSC". | CORRECTION (minor) |
| 4 | RESULT.md ~line 560 (Langefeld cited for the DRB1 risk / non-risk split) | The main text (PMC5520018) names DR3 (DRB1\*03:01-DQA1\*05:01-DQB1\*02:01) and DR15 as the most significant class II **risk** haplotypes. DRB1\*01:01 and DRB1\*04:01 (the project's "non-risk" row) do **not appear anywhere in the main text**. Per-allele calls would be in Supplementary Data 4/5, which I did not read. The paper also contains the sentence "DRB1\*15:01 and 15:03 are clustered amongst protective alleles" in a clustering analysis, which sits oddly beside DR15 being a risk haplotype. So the citation exists, but it is **not verified to support the non-risk alleles**. | UNVERIFIED (non-risk row), FULLTEXT |
| 5 | Foldseek "Nat Biotechnol 2023" (brief) | Published online 8 May 2023, but the volume is 42(2):243-246, **February 2024**. Cite as 2024 (online 2023). | CORRECTION |
| 6 | bioRxiv structural proteome screen | Real, authors found. **Still a preprint** in every index checked. Cite as a preprint. | VERIFIED |
| 7 | "Selmi 2003 / Mattner 2008" | Both real (below). Mattner 2008 is a **glycolipid / NKT-cell** mechanism paper, not a protein-mimicry paper. It supports "infection induces anti-PDC-E2 antibodies in mice", not "PDC-E2 structural mimicry causes disease". | ABSTRACT |
| 8 | catalogue v3.0 | The v3.0 README names **no publication**. No v3.0-specific paper exists in PubMed or Crossref as far as I could find. Do not cite Almeida 2021 for v3.0 numbers. | VERIFIED (absence, not proof) |

Items (a), (b), (e), (f), (h-Almeida) matched the brief on authors, venue and DOI; (g) matched on DOI and authors but the year needs the note in row 5.

---

## (a) Greiling et al., Sci Transl Med 2018 — VERIFIED exactly

> Greiling TM, Dehner C, Chen X, Hughes K, Iñiguez AJ, Boccitto M, Ruiz DZ, Renfroe SC, Vieira SM, Ruff WE, Sim S, Kriegel C,
> Glanternik J, Chen X, Girardi M, Degnan P, Costenbader KH, Goodman AL, Wolin SL, Kriegel MA.
> **Commensal orthologs of the human autoantigen Ro60 as triggers of autoimmunity in lupus.**
> *Sci Transl Med* 2018;10(434):eaan2306. Published 28 Mar 2018. doi:10.1126/scitranslmed.aan2306. PMID 29593104.

- Crossref: 20 authors, container "Science Translational Medicine", volume 10, issue 434, article-number eaan2306, issued 2018-03-28. PubMed PMID 29593104 resolves to the same title, journal, volume, issue, DOI. **VERIFIED.**
- Content, ABSTRACT: Ro60 orthologs in skin, oral and gut commensals; lupus sera immunoprecipitated commensal Ro60 RNPs; human Ro60-specific CD4 memory T-cell clones were activated by Ro60-containing bacteria; germ-free mice monocolonised with a Ro60-ortholog commensal made anti-human-Ro60 responses and glomerular immune-complex deposits.
- Content, FULLTEXT (PMC5918293): species is *Bacteroides thetaiotaomicron* (faecal Ro60); mice were monocolonised with B. theta. Patient sera **bound recombinant BtRo60 on Western blot but did not immunoprecipitate it**, and the authors discuss that distinction. Strain: "primary human isolate of B. theta" (see problem 2).

## (b) Langefeld et al., Nat Commun 2017 — VERIFIED exactly (minor author-form note)

> Langefeld CD, Ainsworth HC, Cunninghame Graham DS, Kelly JA, Comeau ME, Marion MC, Howard TD, Ramos PS, Croker JA, Morris DL,
> Sandling JK, Almlöf JC, et al. (108 authors). **Transancestral mapping and genetic load in systemic lupus erythematosus.**
> *Nat Commun* 2017;8:16021. Published 17 Jul 2017. doi:10.1038/ncomms16021. PMID 28714469.

- Crossref: volume 8, issue 1, article-number 16021, online 2017-07-17, 108 authors. Crossref splits the 3rd author as family "Graham", given "Deborah S. Cunninghame"; PubMed has "Cunninghame Graham DS". Use the PubMed form. **VERIFIED.**
- Content, FULLTEXT (PMC5520018): DR3 and DR15 haplotypes carry the most significant class II risk alleles across populations. See problem 4 for what is NOT supported.

## (c) The T1D gut-microbial insulin mimic — CORRECTION (first author)

> Girdhar K, Huang Q, Chow IT, Vatanen T, Brady C, Raisingani A, Autissier P, Atkinson MA, Kwok WW, Kahn CR, Altindis E.
> **A gut microbial peptide and molecular mimicry in the pathogenesis of type 1 diabetes.**
> *Proc Natl Acad Sci U S A* 2022;119(31):e2120028119. Online 25 Jul 2022; issue date 2 Aug 2022.
> doi:10.1073/pnas.2120028119. PMID 35878027.

- Crossref and PubMed agree: 11 authors, **first author Girdhar K**, Huang Q second. Volume 119, issue 31, article e2120028119. **VERIFIED, with CORRECTION to "Huang et al.".**
- Erratum exists: *PNAS* 2023;120(28):e2309963120, doi:10.1073/pnas.2309963120, PMID 37410868, titled "Correction to Supporting Information for Girdhar et al." What was corrected: **UNVERIFIED** (title only).
- Crossref lists a preprint: doi:10.1101/2020.10.22.350801 (relation record only; not read).
- ABSTRACT, consistent with how RESULT.md describes the control: 17 microbial peptides with >50% identity to insB:9-23; the *P. distasonis* hprt4-18 peptide activated human T-cell clones from T1D patients and NOD T-cell hybridomas; *P. distasonis* colonisation accelerated diabetes in female NOD mice.
- "Hebbandi Nanjundappa et al., Cell 2017" is **a real, different paper** (VERIFIED, Crossref+PubMed): *Cell* 2017;171(3):655-667.e17, doi:10.1016/j.cell.2017.09.022, PMID 29053971, "A Gut Microbial Mimic that Hijacks Diabetogenic Autoreactivity to Suppress Colitis". ABSTRACT: a *Bacteroides* integrase encodes a low-avidity mimotope of IGRP206-214. It is the wrong citation for the insulin B:9-23 / hprt mimic, but it is not fabricated.

## (d) bioRxiv structural proteome screen — VERIFIED, still a preprint

> Penunuri G, Wang P, Corbett-Detig R, Russell SL. **A Structural Proteome Screen Identifies Protein Mimicry in Host-Microbe Systems.**
> *bioRxiv* 2024. Posted 13 Apr 2024. doi:10.1101/2024.04.10.588793. PMID 38645127 (preprint record). Europe PMC PPR837168.

- Crossref: type posted-content/preprint, 4 authors, issued 2024-04-13, **no `relation` to a published version**. bioRxiv API `details`: version 1, `published: "NA"`; bioRxiv API `pubs` endpoint: "no articles found for published version". PubMed: only the preprint record (pubtype Preprint). Europe PMC: only the PPR record. Title search on Crossref found no journal article of that title.
- Conclusion: **no peer-reviewed version found as of 21 Dec 2026.** Absence in these indices is not proof; re-check immediately before submission.
- ABSTRACT: uses *Legionella pneumophila* as the validation set, then *H. pylori* and *Wolbachia*. It is a host-bacterium screen, not a gut-commensal autoimmunity screen.
- Related and verified, but **I did not read it and do not claim it is the published version**: Russell SL, Penunuri G, Condon C. "Diverse genetic conflicts mediated by molecular mimicry and computational approaches to detect them." *Semin Cell Dev Biol* 2025;165:1-12 (epub 29 Jul 2024), doi:10.1016/j.semcdb.2024.07.001, PMID 39079455. ONE-SOURCE (PubMed), TITLE-ONLY.

## (e) PMC11732093 — VERIFIED

> Muthye V, Wasmuth JD. **Proteome-wide comparison of tertiary protein structures reveals molecular mimicry in *Plasmodium*-human interactions.**
> *Front Parasitol* 2023;2:1162697. Published 15 Jun 2023. doi:10.3389/fpara.2023.1162697. PMID 39816809. PMC11732093.

- Europe PMC (queried by PMCID), Crossref and PubMed agree on 2 authors, journal, volume 2, article 1162697, DOI. **VERIFIED.**
- ABSTRACT: Foldseek; database of PDB structures plus AlphaFold models of *P. falciparum*, human, and **15 negative-control species** ("species not infected by P. falciparum"); mimicry found in 3 previously proposed proteins and 41 further candidates. So the "control structure set" is a set of control *species*, not control proteins.
- Note: PubMed/PMC deposit appears to date from Jan 2025 (PMC ID range); the paper itself is 2023. Cite 2023.

## (f) PBC: Selmi 2003 and Mattner 2008 — VERIFIED

> Selmi C, Balkwill DL, Invernizzi P, Ansari AA, Coppel RL, Podda M, Leung PS, Kenny TP, Van De Water J, Nantz MH, Kurth MJ, Gershwin ME.
> **Patients with primary biliary cirrhosis react against a ubiquitous xenobiotic-metabolizing bacterium.**
> *Hepatology* 2003;38(5):1250-1257. doi:10.1053/jhep.2003.50446. PMID 14578864.

> Mattner J, Savage PB, Leung P, Oertelt SS, Wang V, Trivedi O, Scanlon ST, Pendem K, Teyton L, Hart J, Ridgway WM, Wicker LS, Gershwin ME, Bendelac A.
> **Liver autoimmunity triggered by microbial activation of natural killer T cells.**
> *Cell Host Microbe* 2008;3(5):304-315. doi:10.1016/j.chom.2008.03.009. PMID 18474357.

- Both: Crossref and PubMed agree on authors (12 and 14), venue, volume, issue, pages, year, DOI. **VERIFIED.**
- Selmi, ABSTRACT: sera from 100% (77/77) of anti-PDC-E2-positive PBC patients reacted, titres to 10^-6, against two lipoylated *N. aromaticivorans* proteins (47 and 50 kD), ~100-1000x higher than against *E. coli*; 0/195 controls reacted; ~25% of patients and controls had *N. aromaticivorans* in stool. Authors say "two bacterial proteins have homology with PDC-E2".
- Mattner, ABSTRACT: infection of mice induced antibodies to microbial PDC-E2 **and its mitochondrial counterpart** and chronic T-cell-mediated autoimmunity against small bile ducts; disease induction **required NKT cells** responding to cell-wall α-glycuronosylceramides on CD1d. The mechanism is glycolipid, not PDC-E2 mimicry.
- Related, VERIFIED (Crossref+PubMed): Padgett KA, Selmi C, et al. *J Autoimmun* 2005;24(3):209-219, doi:10.1016/j.jaut.2005.01.012, PMID 15848043, "Phylogenetic and immunological definition of four lipoylated proteins from *Novosphingobium aromaticivorans*" (ABSTRACT not read; title only).
- RESULT.md says the recovered PDC-E2 hit is `Q9R9N3` *Sinorhizobium* (PROJECT-FILE). That is a homolog of the bacterium in the literature, not *N. aromaticivorans* itself. The literature link is by homology, which is already conceded in RESULT.md.

## (g) Foldseek — CORRECTION (year)

> van Kempen M, Kim SS, Tumescheit C, Mirdita M, Lee J, Gilchrist CLM, Söding J, Steinegger M.
> **Fast and accurate protein structure search with Foldseek.** *Nat Biotechnol* 2024;42(2):243-246. Published online 8 May 2023.
> doi:10.1038/s41587-023-01773-0. PMID 37156916.

- Crossref: volume 42, issue 2, pages 243-246, online 2023-05-08, print 2024-02, 8 authors; PubMed identical. DOI as supplied is correct. **VERIFIED.** Crossref also lists a preprint, doi:10.1101/2022.02.07.479398 (relation record only).

## (h) MGnify human gut catalogue

**Almeida 2021 — VERIFIED**

> Almeida A, Nayfach S, Boland M, Strozzi F, Beracochea M, Shi ZJ, Pollard KS, Sakharova E, Parks DH, Hugenholtz P, Segata N, Kyrpides NC, Finn RD.
> **A unified catalog of 204,938 reference genomes from the human gut microbiome.** *Nat Biotechnol* 2021;39(1):105-114. Epub 20 Jul 2020.
> doi:10.1038/s41587-020-0603-3. PMID 32690973.

- Crossref (13 authors, volume 39, issue 1, pp 105-114, online 2020-07-20, print 2021-01) and PubMed agree. The "2021" is the issue year; the online year is 2020.

**Version 3.0 — no dedicated citation found (VERIFIED absence in the README; UNVERIFIED that none exists anywhere)**

- README_v3.0.txt (read in full from the EBI FTP server): 286,621 prokaryotic genomes, 6,461 species-level clusters, 2,327 studies, MGnify genomes pipeline v4.0.0, 95,696 MAGs and 650 isolates added and 98,957 genomes removed since v2.0.2. **It names no publication and gives no "how to cite".**
- PubMed and Crossref searches (title/keyword) for a v3.0 catalogue paper returned nothing. One WebSearch returned nothing on v3.0 (SEARCH-SUMMARY, not verification).
- The MGnify API genome-catalogues listing shows `human-gut-v2-0-2` as the latest human-gut entry (genome-count 4744) and no v3.0 entry. v3.0 is therefore, as far as I can see, available on the FTP only. I do not know why.
- Suggested citation set (each part VERIFIED separately):
  1. Almeida 2021 above, for the catalogue's origin (v1.0 lineage only).
  2. Gurbich TA, Almeida A, Beracochea M, Burdett T, Burgin J, Cochrane G, Raj S, Richardson L, Rogers AB, Sakharova E, Salazar GA, Finn RD. "MGnify Genomes: A Resource for Biome-specific Microbial Genome Catalogues." *J Mol Biol* 2023;435(14):168016. doi:10.1016/j.jmb.2023.168016. PMID 36806692. (Crossref+PubMed.) ABSTRACT not read; title and authors only.
  3. A dataset/URL citation: "MGnify human-gut genome catalogue v3.0, https://ftp.ebi.ac.uk/pub/databases/metagenomics/mgnify_genomes/human-gut/v3.0/, README_v3.0.txt, accessed 21 Dec 2026", stating the pipeline version (v4.0.0).
  4. Optionally the platform paper: Richardson L, et al. "MGnify: the microbiome sequence data analysis resource in 2023." *Nucleic Acids Res* 2023;51(D1):D753-D759. doi:10.1093/nar/gkac1080. PMID 36477304 (PubMed; ONE-SOURCE). A WebSearch summary also gave this as MGnify's general citation (SEARCH-SUMMARY).
- Do **not** cite the 2026 NAR paper "MGnify analyses in 2027" (Richardson L, et al., doi:10.1093/nar/gkag1235, PMID 43069503). It is VERIFIED to exist (Crossref+PubMed) but its abstract concerns analysis pipeline v6 and the web/API services, not genome catalogues.

## (i) AlphaFold DB and IEDB

**AFDB v6.** The entry IDs in PMC full text of the 2025 AFDB paper read `AF-Q6QM28-F1-v6`, and the text says the current release "restores alignment with UniProt (2025_03)" and adds isoforms and MSAs (FULLTEXT, PMC12807749 via NCBI efetch). So v6 is described by this paper:

> Bertoni D, Tsenkov M, Magana P, Nair S, Pidruchna I, Querino Lima Afonso M, Midlik A, Paramval U, Lawal D, Tanweer A, Last M, Patel R, Laydon A, Lasecki D, Dietrich N, Tomlinson H, Žídek A, Green T, Kovalevskiy O, Lau A, Kandathil S, Bordin N, Sillitoe I, Mirdita M, Jones D, Orengo C, Steinegger M, Fleming JR, Velankar S.
> **AlphaFold Protein Structure Database 2025: a redesigned interface and updated structural coverage.**
> *Nucleic Acids Res* 2026;54(D1):D358-D362. Online 22 Nov 2025. doi:10.1093/nar/gkaf1226. PMID 41273079.

- Crossref (29 authors, volume 54, issue D1, pages D358-D362, online 2025-11-22, print 2026-01-06) and PubMed agree. VERIFIED. **First author is Bertoni, not Varadi.** I cannot confirm from an EBI release note that "v6" is the official label (I was told not to fetch alphafold.ebi.ac.uk); the evidence is the `-v6` IDs and the UniProt 2025_03 statement in this paper.
- Cite alongside, each VERIFIED (Crossref+PubMed):
  - Jumper J, Evans R, Pritzel A, et al. (34 authors). "Highly accurate protein structure prediction with AlphaFold." *Nature* 2021;596(7873):583-589. doi:10.1038/s41586-021-03819-2.
  - Varadi M, Anyango S, Deshpande M, et al. (27 authors). "AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models." *Nucleic Acids Res* 2022;50(D1):D439-D444. doi:10.1093/nar/gkab1061. PMID 34791371.
  - Varadi M, Bertoni D, Magana P, et al. (23 authors). "AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences." *Nucleic Acids Res* 2024;52(D1):D368-D375. doi:10.1093/nar/gkad1011. PMID 37933859.
  - Optional: Fleming J, Magana P, Nair S, et al. (23 authors). "AlphaFold Protein Structure Database and 3D-Beacons: New Data and Capabilities." *J Mol Biol* 2025;437(15):168967. doi:10.1016/j.jmb.2025.168967. PMID 40133787.
- Not verified: which of these a given AFDB structure's own metadata asks users to cite, and the AFDB licence text.

**IEDB.** PROJECT-FILE: `fetch_epitopes.sh` queries the live `query-api.iedb.org/epitope_search` endpoint, and the output files are dated 21 Dec 2026. The project stores **no release number**; the data are a date-stamped live query. Record "IEDB query API, accessed 21 Dec 2026" in the methods.

> Vita R, Blazeska N, Marrama D, IEDB Curation Team Members, Shackelford D, Zalman L, Foos G, Zarebski L, Chan K, Reardon B, Fitzpatrick S, Busse M, Coleman S, Sedwick C, Edwards L, MacFarlane C, Ennis M, Duesing S, Bennett J, Greenbaum J, De Almeida Mendes M, Mahita J, Wheeler DK, Cantrell JR, Overton JA, Natale DA, Sette A, Peters B.
> **The Immune Epitope Database (IEDB): 2024 update.** *Nucleic Acids Res* 2025;53(D1):D436-D443. Online 18 Nov 2024. doi:10.1093/nar/gkae1092. PMID 39558162.

- Crossref (28 authors incl. a group author) and PubMed agree. VERIFIED. This is the epitope-focused update and is the appropriate one for epitope-overlap work.
- A newer one exists, VERIFIED (Crossref+PubMed): Scheffer L, Richardson EM, Vita R, Zarebski L, Blazeska N, Wheeler DK, Cantrell JR, Greenbaum JA, Marrama D, Duesing S, Carri I, Nymann Deleuran S, Lees WD, Christley S, Corrie B, Cowell LG, Sette A, Peters B. "The Immune Epitope Database (IEDB) in 2026: updates of immune receptor data." *Nucleic Acids Res*, online 10 Nov 2026, doi:10.1093/nar/gkag1120, PMID 43006132. **Volume, issue and pages not yet assigned in either index.** ABSTRACT: centred on T-cell and B-cell receptor data. The project uses epitope records, not receptors, so cite it only if receptor data are used.
- Not verified: that the 2024 paper describes the schema of the API the project queried.

---

## Use of search summaries

Nothing above rests on a search summary except where tagged SEARCH-SUMMARY. The single WebSearch added nothing that is not also in a verified record.

## Not checked

- Contents of the PNAS 2023 erratum; the full text of Girdhar 2022, Selmi 2003, Mattner 2008, Almeida 2021.
- Whether Q8A6W0 (RESULT.md's "Ro60 ortholog") is the Ro60 sequence Greiling et al. expressed.
- Supplementary Data 4/5 of Langefeld 2017.
- Any citation in RESULT.md beyond those matched by `grep` for "et al", "doi", "PMID", journal names (lines 17, 298, 309-310, 546-548). A different phrasing of a citation elsewhere would have been missed.
