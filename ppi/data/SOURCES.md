# Sources (queried 2026-12-22, generic User-Agent, <=2 req/s)
Base: https://www.ebi.ac.uk/Tools/webservices/psicquic/<db>/webservices/current/search/query/
Query for all: `taxidA:9606 AND NOT taxidB:9606` (format=count, then format=tab25 paged 5000).
- IntAct (psicquic/intact): reachable. 19,171 human-vs-nonhuman rows (raw/intact_*.tsv). 4,310 retained after bacterial-taxid filter, UniProt-ID requirement and dedup -> data/experimental_ppis.tsv. Target gut genera: 0 (taxidB:817,818,853,39491,28116,239935,1678,820 each count=0).
- HPIDB: native site hpidb.igbb.msstate.edu NOT reachable (connection timeout, 3 URLs). EBI PSICQUIC mirror (psicquic/hpidb) reachable: 729 human-vs-nonhuman rows (mostly HCV/Candida/HTLV; stale); target genera 0.
- IMEX consortium (psicquic/imex): 28,485 human-vs-nonhuman rows (superset of IntAct/MINT etc.). Target genera 0. Only gut-ish bacteria by name grep: C. difficile 6, C. botulinum 2, Lactobacillus acidophilus 1 (not extracted).
- MINT 7,450 and MPIDB 8 human-vs-nonhuman rows (counts only, not downloaded).
- BioGRID: webservice.thebiogrid.org reachable but HTTP 401 without key; no key available -> skipped.
- Not queried: PHISTO, PATRIC/BV-BRC, Pathogen-Host Interaction Search Tool, VirHostNet (viral).
Evidence filter: IntAct PSI-MI detection method (col 7) and interaction type (col 12) kept; rows whose method matched predict|infer|computation|text mining|sequence/structure based would be dropped (0 matched; IntAct is curated experimental only). 818 rows dropped for lacking a UniProtKB ID.
