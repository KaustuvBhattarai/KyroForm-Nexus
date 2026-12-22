"""Data loading and the two split schemes.

Leakage guard: models only ever receive a TrainSet, and a TrainSet can only be built by
`materialize(data, train_idx, test_idx)`, which copies the train rows alone. A held-out edge is
therefore absent from everything a model can see (edge list, degrees, graph), not just the loss.
"""
import csv
from dataclasses import dataclass
import numpy as np


@dataclass
class Pairs:
    human: np.ndarray    # str accessions
    microbe: np.ndarray
    label: np.ndarray    # int 0/1

    def __len__(self):
        return len(self.label)

    def take(self, idx):
        return Pairs(self.human[idx], self.microbe[idx], self.label[idx])


class TrainSet(Pairs):
    """Train edges only. Baselines' fit() demands this type; build it with materialize()."""


def load_pairs(path):
    """TSV with header human_acc, microbe_acc, label. Exact duplicate rows are dropped;
    a pair carrying both labels is an error."""
    seen, h, m, y = {}, [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k, lab = (r["human_acc"], r["microbe_acc"]), int(r["label"])
            if lab not in (0, 1):
                raise ValueError(f"label must be 0/1, got {lab} for {k}")
            if k in seen:
                if seen[k] != lab:
                    raise ValueError(f"conflicting labels for pair {k}")
                continue
            seen[k] = lab
            h.append(k[0]); m.append(k[1]); y.append(lab)
    return Pairs(np.array(h), np.array(m), np.array(y, dtype=int))


def load_features(path):
    """TSV, no header: accession <tab> float <tab> float ... -> {accession: vector}."""
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) > 1:
                out[p[0]] = np.array(p[1:], dtype=float)
    return out


def _info(scheme, seed, test_frac, data, tr, te, **extra):
    d = dict(scheme=scheme, seed=seed, test_frac=test_frac, n_total=len(data),
             n_train=len(tr), n_test=len(te),
             pos_rate_all=float(data.label.mean()),
             pos_rate_train=float(data.label[tr].mean()),
             pos_rate_test=float(data.label[te].mean()))
    d.update(extra)
    if len(set(data.label[tr])) < 2 or len(set(data.label[te])) < 2:
        raise ValueError(f"split left a fold with a single class: {d}")
    return d


def edge_split(data, test_frac=0.2, seed=0):
    """Random edge holdout, stratified by label. Returns (train_idx, test_idx, info).
    Feed the result to materialize(); never hand `data` itself to a model."""
    rng = np.random.default_rng(seed)
    test = []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(data.label == c))
        test.append(idx[: int(round(test_frac * len(idx)))])
    test = np.sort(np.concatenate(test))
    train = np.setdiff1d(np.arange(len(data)), test)
    return train, test, _info("edge", seed, test_frac, data, train, test)


def cold_start_split(data, test_frac=0.2, seed=0):
    """Hold out whole human proteins: an edge is test iff its human protein is a test protein.
    Every edge lands in exactly one fold, so none are lost, but fold sizes depend on the
    degrees of the held-out proteins (hubs make them uneven)."""
    rng = np.random.default_rng(seed)
    humans = rng.permutation(np.unique(data.human))
    test_h = humans[: int(round(test_frac * len(humans)))]
    is_test = np.isin(data.human, test_h)
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    return train, test, _info(
        "cold", seed, test_frac, data, train, test,
        n_test_humans=len(test_h), n_train_humans=len(humans) - len(test_h),
        edges_surviving_frac=1.0,
        test_microbes_unseen_in_train=int(len(set(data.microbe[test]) - set(data.microbe[train]))))


def materialize(data, train_idx, test_idx):
    """-> (TrainSet, test Pairs). The only way to make a TrainSet."""
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("train and test indices overlap")
    tr = data.take(train_idx)
    return TrainSet(tr.human, tr.microbe, tr.label), data.take(test_idx)
