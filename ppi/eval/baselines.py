"""Baselines. Common interface: fit(train: TrainSet) -> self; score(pairs: Pairs) -> np.ndarray."""
from collections import Counter
import numpy as np
from splits import TrainSet


def _need_train(train):
    if not isinstance(train, TrainSet):
        raise TypeError("fit() needs a TrainSet from splits.materialize(); passing full data would leak test edges")


class Degree:
    """Score = log(1+deg(human)) + log(1+deg(microbe)), degrees counted in the training set only.
    count='pos' counts positive edges (the graph); 'all' counts every labelled row (a pair's
    appearance rate, which can leak how negatives were sampled -- report both)."""
    def __init__(self, count="pos"):
        self.count = count
        self.name = f"degree_{count}"

    def fit(self, train):
        _need_train(train)
        keep = train.label == 1 if self.count == "pos" else np.ones(len(train), bool)
        self.dh, self.dm = Counter(train.human[keep]), Counter(train.microbe[keep])
        return self

    def score(self, pairs):
        return np.array([np.log1p(self.dh[h]) + np.log1p(self.dm[m])
                         for h, m in zip(pairs.human, pairs.microbe)])


class Random:
    name = "random"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, train):
        _need_train(train)
        return self

    def score(self, pairs):
        return np.random.default_rng(self.seed).random(len(pairs))


class LogReg:
    """L2 logistic regression (Newton/IRLS, numpy) on [human_features, microbe_features].
    Proteins missing from the feature table get a zero vector (count in .n_missing)."""
    name = "logreg"

    def __init__(self, feats, l2=1.0, iters=25):
        self.feats, self.l2, self.iters = feats, l2, iters
        self.d = len(next(iter(feats.values())))

    def _X(self, pairs):
        z = np.zeros(self.d)
        miss = sum(a not in self.feats for a in np.r_[pairs.human, pairs.microbe])
        self.n_missing = int(miss)
        return np.array([np.r_[self.feats.get(h, z), self.feats.get(m, z)]
                         for h, m in zip(pairs.human, pairs.microbe)])

    def fit(self, train):
        _need_train(train)
        X = self._X(train)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1
        X = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        y, w = train.label.astype(float), np.zeros(X.shape[1])
        reg = self.l2 * np.eye(X.shape[1]); reg[-1, -1] = 0  # don't penalise the intercept
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + reg, X.T @ (p - y) + reg @ w)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        self.w = w
        return self

    def score(self, pairs):
        X = (self._X(pairs) - self.mu) / self.sd
        return X @ self.w[:-1] + self.w[-1]
