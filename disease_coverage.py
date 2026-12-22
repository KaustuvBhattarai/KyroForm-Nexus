#!/usr/bin/env python3
"""How much of the retained RA/T1D/MS antigen sets already has a local structure or a local search?
(Structures cannot be fetched from AFDB under this task's rules, so this bounds what could be run.)
"""
import csv, glob, os, pathlib

R = pathlib.Path(__file__).resolve().parent
W = R / "work/disease"
have_struct = {os.path.basename(f).split(".")[0] for f in glob.glob(str(R / "data/struct/*/*"))}
have_pdb = {os.path.basename(f).split(".")[0] for f in glob.glob(str(R / "data/struct/*/*.pdb"))}
searched = set()
for f in ("cases_sp2", "unsel_sp", "ctrl2_all", "ctrl_sp"):
    searched |= set(open(W / f"q_{f}.txt").read().split())
case = set(open(R / "data/sets/autoantigens_sle_clean.txt").read().split())
print(f"local structure files (any format): {len(have_struct)}; .pdb: {len(have_pdb)}; accessions with local search output: {len(searched)}")
for label, col in (("L1 n_ref>=2", "n_ref"), ("L5 n_ref>=2 non-screen", "n_ref_nonscreen")):
    print(f"\n{label}")
    for d in ("SLE", "RA", "T1D", "MS"):
        s = {r["accession"] for r in csv.DictReader(open(W / f"antigens_{d}.tsv"), delimiter="\t") if int(r[col]) >= 2}
        print(f"  {d}: {len(s):>5} antigens | local structure {len(s & have_struct):>4} | locally searched {len(s & searched):>4}"
              f" | not yet searched {len(s - searched):>5}")
