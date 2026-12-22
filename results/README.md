# Versioned result artefacts

These are small outputs of the pipeline, committed so that the figures and the web app regenerate
from a clean checkout. `work/` holds the full intermediate search output (~515 MB) and is gitignored.

| File | Produced by |
|---|---|
| `enrichment_plddt_strict.txt` | `enrich.py` on the pLDDT-matched 1:3 control set (the primary analysis) |
| `enrichment_plddt_relaxed.txt` | `enrich.py` on the relaxed 1:1–3 control set |
| `enrichment_gut.txt` | `enrich.py` with `GUT_ONLY=1` |
| `enrichment_unselected.txt` | `enrich.py` on the exclusion-free control set |
| `insulin_sp.m8` | Foldseek search of human insulin `P01308`, the negative control |
