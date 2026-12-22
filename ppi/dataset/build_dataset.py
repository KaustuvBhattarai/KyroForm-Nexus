"""Build a supervised PPI link-prediction set with degree-matched negatives.

python build_dataset.py [--seed 0] [--abs-tol 0] [--rel-tol 0.1] [--neg-ratio 1] [--organism-aware]
Writes data/ppi_dataset.tsv (or data/ppi_dataset_organism.tsv) + a .manifest.json beside it.

Matching: for each positive edge (h, m) a negative (h', m') is drawn where h' is a human protein
and m' a microbe protein whose positive-graph degree is within max(abs_tol, rel_tol*deg) of
deg(h), deg(m) respectively. Candidates are uniform among eligible nodes. The target degree of a positive is deg-1 (leave-one-out, default; --no-loo disables): under
edge holdout a test positive's endpoints lose that edge, a negative's do not, so raw-degree
matching leaves degree_pos at ~0.34 AUROC. Pairs in the positive
set (or already emitted as negatives) are never emitted.
--organism-aware: m' must belong to the same organism as the positive's microbe, and h' must have
at least one positive in that organism (i.e. was demonstrably tested in that screen).
"""
import argparse, bisect, csv, hashlib, json, os, random
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "..", "data", "experimental_ppis.tsv")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_positives(path=IN):
    """-> {(human, microbe): organism}, deduplicated (first row wins)."""
    pos = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pos.setdefault((r["human_acc"], r["microbe_acc"]), r["microbe_organism"])
    return pos


class Pool:
    """Nodes sorted by degree; range query for |d'-d| <= tol."""
    def __init__(self, nodes, deg, abs_tol, rel_tol):
        self.nodes = sorted(nodes, key=lambda n: (deg[n], n))
        self.degs = [deg[n] for n in self.nodes]
        self.abs_tol, self.rel_tol = abs_tol, rel_tol

    def draw(self, rng, d):
        t = max(self.abs_tol, self.rel_tol * d)
        lo, hi = bisect.bisect_left(self.degs, d - t), bisect.bisect_right(self.degs, d + t)
        if lo == hi:  # no node in tolerance (e.g. deg-1 target absent in a small organism): take nearest degree
            lo = min(max(bisect.bisect_left(self.degs, d), 0), len(self.degs) - 1)
            hi = bisect.bisect_right(self.degs, self.degs[lo])
        return self.nodes[rng.randrange(lo, hi)]


def build(pos, seed=0, abs_tol=0, rel_tol=0.1, neg_ratio=1, organism_aware=False, loo=True):
    rng = random.Random(seed)
    dh, dm = Counter(h for h, _ in pos), Counter(m for _, m in pos)
    m_org = {}
    for (h, m), o in pos.items():
        m_org.setdefault(m, o)
    if organism_aware:
        hs, ms = defaultdict(set), defaultdict(set)
        for (h, m), o in pos.items():
            hs[o].add(h); ms[o].add(m)
        hp = {o: Pool(s, dh, abs_tol, rel_tol) for o, s in hs.items()}
        mp = {o: Pool([m for m in s if m_org[m] == o], dm, abs_tol, rel_tol) for o, s in ms.items()}
    else:
        hp = Pool(dh, dh, abs_tol, rel_tol); mp = Pool(dm, dm, abs_tol, rel_tol)
    negs, short = set(), 0
    for (h, m), o in sorted(pos.items()):
        for _ in range(neg_ratio):
            for _try in range(500):
                H, M = (hp[o], mp[o]) if organism_aware else (hp, mp)
                k = 1 if loo else 0  # leave-one-out: a held-out positive's endpoints lose that very edge
                p = (H.draw(rng, max(dh[h] - k, 1)), M.draw(rng, max(dm[m] - k, 1)))
                if p not in pos and p not in negs:
                    negs.add(p); break
            else:
                short += 1
    return negs, short, dh, dm


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--abs-tol", type=float, default=0, help="absolute degree tolerance")
    a.add_argument("--rel-tol", type=float, default=0.1, help="relative degree tolerance (fraction of degree)")
    a.add_argument("--neg-ratio", type=int, default=1)
    a.add_argument("--no-loo", action="store_true", help="match raw degree instead of degree excluding the edge itself")
    a.add_argument("--organism-aware", action="store_true")
    a.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    a = a.parse_args()
    pos = load_positives()
    negs, short, dh, dm = build(pos, a.seed, a.abs_tol, a.rel_tol, a.neg_ratio, a.organism_aware, not a.no_loo)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "ppi_dataset_organism.tsv" if a.organism_aware else "ppi_dataset.tsv")
    rows = sorted([(h, m, 1) for h, m in pos] + [(h, m, 0) for h, m in negs])
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["human_acc", "microbe_acc", "label"]); w.writerows(rows)
    man = dict(seed=a.seed, abs_tol=a.abs_tol, rel_tol=a.rel_tol, neg_ratio=a.neg_ratio,
               organism_aware=a.organism_aware, loo=not a.no_loo, n_positive=len(pos), n_negative=len(negs),
               negatives_short=short, positive_rate=len(pos) / (len(pos) + len(negs)),
               input=os.path.relpath(IN, HERE), input_sha256=sha256(IN), output_sha256=sha256(out))
    json.dump(man, open(out[:-4] + ".manifest.json", "w"), indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
