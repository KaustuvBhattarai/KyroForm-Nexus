# Existing ESM-2 embeddings: findings

Branch `archive/gnn-v1` does not exist (`git branch -a` shows only main). Old GNN history is commit 436548d (parent of df3412c); all reads used `git show 436548d:<path>`. Scripts: embed/insp.py (parses .pt without torch, via zipfile+numpy), embed/m.py (matching). torch is NOT installed in pixi (ModuleNotFoundError); numpy is.

## Artefacts (436548d:outputs/models/)
- human_concat_emb.pt: 2,614,888 B; bare tensor (no dict, no keys), float32, shape (464, 1408)
- bact_concat_emb.pt: 1,336,417 B; bare tensor, float32, shape (237, 1408)
- esm2_embeddings_1143_proteins.pkl: 5,878,169 B; dict accession -> float32 ndarray(1280). 1138 keys (696 human, 442 starting A0A), despite "1143" in name. 1137 distinct vectors.

## Row -> accession mapping: NOT recoverable
- .pt files have no key list, and nothing in the repo history references them except the files themselves (`git grep concat_emb 436548d` hits only the binaries). No generating code exists in any notebook/script.
- 464/237 rows do not match any accession list: training_edges_with_labels.csv has 858 unique human / 285 unique bacterial; pkl has 696 / 442.
- Columns 128:1408 are approximately the pkl ESM-2 vectors (best cosine median 0.976, but only 81/464 human and 23/237 bact rows exceed 0.999; max abs diff 0.17, so not exact). ESM mean-pool vectors are mutually very similar (random-pair cosine ~0.8), so nearest-neighbour matching is not discriminative below 0.999. Row order matches neither edge-file appearance order nor sorted order (0 hits).
- Reverse-engineering would be partial (~104 rows) and unverifiable.

## Model / pooling / "concat"
- Only recorded in code: notebooks/Kyroformv1.ipynb: `AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D")`, `last_hidden_state.mean(dim=1)` ("Mean pool"); README: "ESM-2 650M mean-pooled vectors (1280 dim)". Mean over dim=1 includes padding/special tokens (unmasked).
- 1408 = 128 + 1280 (my inference from the column test above: the last 1280 approximate ESM-2; first 128 columns norm median ~2.6, std ~0.24, content unknown, possibly a graph/structure feature). What "concat" meant is NOT documented anywhere.

## Sanity (concat .pt)
- No NaN/Inf, no zero rows, all rows distinct (464/464, 237/237 unique).
- Row norms: human min 5.27 / median 7.76 / max 10.35; bact 5.58 / 8.00 / 10.73.
- Random-pair cosine: human mean 0.80 (min 0.32, max 0.95); bact mean 0.85 (min 0.60, max 0.95): normal for raw mean-pooled ESM-2, not degenerate, but needs centering for similarity work.
- pkl: no NaN, norm 4.51 / 8.23 / 10.28.

## Overlap with current project
- autoantigens_sle_clean.txt: 155 accessions, 3 in pkl.
- controls_matched.tsv `control`: 372 unique, 4 in pkl.
- (.pt files cannot be tested: no accessions.) Old set is a PPI-database human/bacterial pool; it basically does not cover the current sets.

## Verdict
- .pt files: unusable (no mapping) -> discard.
- pkl: valid and keyed, but covers 3/155 SLE and 4/372 controls -> recompute.
- Recompute: facebook/esm2_t33_650M_UR50D (if same model wanted), ~2.6 GB weights in fp32 (pytorch_model.bin ~2.6 GB; size from memory, not verified, no download done). esm2_t30_150M ~0.6 GB, esm2_t12_35M ~0.14 GB are lighter options. Needs torch + transformers added to pixi.

---

## Sequence coverage and the truncation limit (22 Dec 2026)

Sequences fetched from UniProt for the interaction set: **4,071 of 4,078** accessions.

**Missing (7), affecting 30 of 8,433 dataset rows (0.36%).** Five are obsolete or deleted
(`O95766`, `P01892`, `P08107`, `P62158`, `Q6NXR2`). Two are malformed —
`P06886-PRO_0000035619` and `P9WQP3-PRO_0000000214` are UniProt *feature* identifiers for mature
chains, not entry accessions, and are an upstream parsing artefact in the IntAct extraction. Rows
touching a missing sequence should be dropped rather than given a zero vector.

**Truncation is the larger issue.** ESM-2 t33 takes 1,024 token positions, leaving 1,022 residues.

| | |
|---|---|
| Median protein length | 450 aa |
| Mean | 614 aa |
| Longest | 8,797 aa (`Q8NF91`), then 7,388, 5,890, 5,635, 5,537 |
| Proteins exceeding 1,022 aa | **523 of 4,071 (12.8%)** |
| **Dataset rows with at least one truncated protein** | **2,259 of 8,433 (26.8%)** |

So roughly a quarter of the training data involves a protein whose embedding is computed from its
first 1,022 residues only. For an 8,797-residue protein that is 12% of the sequence. This has to be
stated as a limitation of any result, not discovered afterwards.

Chunk-and-average over windows would cover the full sequence and is the obvious improvement; it is
not done here, and the truncated form is what the reported numbers use.
