# webapp

The deployed app. Static: HTML, CSS and ES modules, no server and no Python at runtime.

Everything it displays is produced offline from the project's verified artifacts:

| Step | Command | Reads | Writes |
|---|---|---|---|
| Figures and tables | `pixi run python webapp/build_data.py` | `app/data/*.tsv`, `results/*.txt`, `app/compute/data/*.tsv`, `RESULT.md` | `webapp/data/{queries,hits,enrichment,robustness,ppi_audit,controls}.json` |
| Structure alignments | `pixi run python webapp/build_alignments.py` | `work/aln/hits_aln.m8` | `webapp/data/alignments.json` |

`webapp/data/*.json` is committed. `work/` is gitignored, so without the committed JSON a
clean checkout could not rebuild the app -- the same trap the pLDDT test fell into earlier.

Structures are fetched from AlphaFold DB at view time (`access-control-allow-origin: *`),
so no PDB files ship with the app.

## Checks

```
node webapp/js/superpose.test.mjs   # superposition maths, incl. a reflection control
node webapp/js/e2e.test.mjs         # real structures end to end; needs network
python3 -m http.server 8777 --directory webapp
```

`build_data.py` asserts the numbers it exports still match the record: the primary risk
difference is +0.0215, no grid cell survives Bonferroni, the audit table has 4,000 rows,
and the strings quoted on the positive-controls page are still present in `RESULT.md`.
