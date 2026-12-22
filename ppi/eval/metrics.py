"""ROC-AUC and average precision from scratch (sklearn is not in the environment), with bootstrap CIs."""
import numpy as np


def roc_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]   # average ranks, so ties count 0.5
    p = y.sum(); n = len(y) - p
    return (rank[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def average_precision(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # one point per distinct score (tie-safe)
    tp = np.cumsum(y)[last]
    prec, rec = tp / (last + 1), tp / y.sum()
    return float(np.sum(np.diff(rec, prepend=0) * prec))


def evaluate(y, s, n_boot=1000, seed=0, alpha=0.05):
    """-> {n, pos_rate, auroc:{value,lo,hi}, auprc:{value,lo,hi}}. Percentile bootstrap over pairs.
    AUPRC's chance level is pos_rate, so read it against that."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    boots = {"auroc": [], "auprc": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        boots["auroc"].append(roc_auc(y[i], s[i]))
        boots["auprc"].append(average_precision(y[i], s[i]))
    out = {"n": int(len(y)), "pos_rate": float(y.mean())}
    for k, f in (("auroc", roc_auc), ("auprc", average_precision)):
        lo, hi = np.quantile(boots[k], [alpha / 2, 1 - alpha / 2])
        out[k] = {"value": float(f(y, s)), "lo": float(lo), "hi": float(hi)}
    return out
