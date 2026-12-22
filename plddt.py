#!/usr/bin/env python3
"""Mean pLDDT and disorder fraction per AFDB structure, from the B-factor column of CA atoms."""
import os, sys, glob
print("accession\tn_res\tmean_plddt\tfrac_below70")
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.pdb"))):
    vals = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                vals.append(float(line[60:66]))
    if not vals:
        continue
    acc = os.path.basename(path)[:-4]
    print(f"{acc}\t{len(vals)}\t{sum(vals)/len(vals):.2f}\t{sum(v < 70 for v in vals)/len(vals):.4f}")
