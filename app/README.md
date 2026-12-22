# Commensal mimicry screen - results viewer

A Streamlit app presenting the completed Foldseek screen described in `../README.md` and
`../RESULT.md`. It reports stored measurements. It does **not** train, score, predict or run any
search, and makes no network calls.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r app/requirements.txt   # from the repo root
.venv/bin/streamlit run app/app.py
.venv/bin/python -m unittest app/test_data.py                           # self-check
```

The raw search tables live in `work/` and `data/` (gitignored, large); the app needs them on disk
because it reads the primary enrichment outputs and the insulin search directly. If any input is
missing the page shows the error; nothing is caught or substituted.

`python app/build_index.py` regenerates `app/data/*.tsv` (a filter/sort of the two raw `.m8` files,
keeping the lowest-E bacterial hits per protein). The test re-scans the raw files to confirm the index agrees.

## What it shows
1. The null: primary risk difference, CI and p parsed from `work/local/enrichment_*.txt`.
2. Per-autoantigen explorer: top bacterial hits (TM-score, E-value, coverage, organism) beside the matched controls.
3. Positive controls: Ro60 -> *Deinococcus* Q9RUW8, PDC-E2, and the missed insulin control.
4. Limitations, quoted from RESULT.md (text is checked against RESULT.md at render time).

## What it does not do
No prediction or live computation. No structure viewer. No protein names beyond UniProt gene symbols.
It is not evidence about sub-domain mimicry or about gut commensals absent from Swiss-Prot.
