#!/usr/bin/env python3
"""Define 'human gut resident' from a published catalogue instead of by hand.

Source: MGnify human-gut genome catalogue v3.0 (UHGG), genomes-all_metadata.tsv
  https://ftp.ebi.ac.uk/pub/databases/metagenomics/mgnify_genomes/human-gut/v3.0/
Every genome in it was assembled from or isolated out of a human gastrointestinal sample, so
membership is a property of the catalogue, not of my judgement. Genus level, because Foldseek
returns NCBI organism names while the catalogue is GTDB-typed and the two agree far more often
at genus than at species.

shortcut: genus-level matching, so a non-gut species in a genus that also has gut members counts
as gut; tighten to species once a GTDB->NCBI mapping is in place.
"""
import csv, hashlib, re, sys, collections

src, out = sys.argv[1], sys.argv[2]

h = hashlib.sha256()
with open(src, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)

genomes = collections.Counter()
reps = collections.defaultdict(set)
samples = collections.defaultdict(set)
mags = collections.Counter()
phylum = {}
all_samples = set()
with open(src, newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        lin = dict(p.split("__", 1) for p in row["Lineage"].split(";") if "__" in p)
        g = lin.get("g", "")
        if not g:
            continue
        # GTDB splits polyphyletic genera as Bacteroides_B, Prevotella_A ...; collapse to the NCBI name
        g = re.sub(r"_[A-Z]+$", "", g)
        genomes[g] += 1
        reps[g].add(row["Species_rep"])
        samp = row.get("Sample_accession") or ""
        if samp:
            samples[g].add(samp)
            all_samples.add(samp)
        if row.get("Genome_type") == "Isolate":
            mags[g] += 1
        phylum.setdefault(g, re.sub(r"_[A-Z]+$", "", lin.get("p", "")))

with open(out, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["genus", "phylum", "n_genomes", "n_species_reps", "n_samples", "sample_prevalence", "n_isolate_genomes"])
    for g, n in genomes.most_common():
        w.writerow([g, phylum[g], n, len(reps[g]), len(samples[g]),
                    round(len(samples[g]) / len(all_samples), 5), mags[g]])

print(f"source sha256: {h.hexdigest()}")
print(f"genera: {len(genomes)}   genomes: {sum(genomes.values())}   species reps: {len(set().union(*reps.values()))}")
assert genomes["Bacteroides"] > 0 and genomes["Prevotella"] > 0, "canonical gut genera missing"
assert "Chryseobacterium" not in genomes or genomes["Chryseobacterium"] < genomes["Bacteroides"], \
    "environmental genus outweighs Bacteroides -- wrong catalogue?"
top = [g for g, _ in genomes.most_common(15)]
print("top genera:", ", ".join(top))
print(f"distinct gut samples: {len(all_samples)}")
for thr in (0.001, 0.005, 0.01, 0.05):
    k = sum(1 for g in genomes if len(samples[g]) / len(all_samples) >= thr)
    print(f"  genera present in >={thr:.1%} of samples: {k}")
