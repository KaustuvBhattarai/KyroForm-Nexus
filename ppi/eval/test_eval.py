import json, os, tempfile, unittest
import numpy as np
import baselines, metrics, splits, run_eval
from splits import Pairs


def synth(n=4000, nh=200, nm=200, seed=1, label="noise"):
    """noise: label is a coin flip. degree: hubs are sampled 5x more often; label = both ends are hubs."""
    rng = np.random.default_rng(seed)
    hub_h, hub_m = np.arange(nh) < nh // 4, np.arange(nm) < nm // 4
    ph = np.where(hub_h, 5.0, 1.0); ph /= ph.sum()
    pm = np.where(hub_m, 5.0, 1.0); pm /= pm.sum()
    h, m = rng.choice(nh, n, p=ph), rng.choice(nm, n, p=pm)
    pairs = np.unique(np.c_[h, m], axis=0)           # unique pairs, as load_pairs guarantees
    h, m = pairs[:, 0], pairs[:, 1]
    y = rng.integers(0, 2, len(h)) if label == "noise" else (hub_h[h] & hub_m[m]).astype(int)
    return Pairs(np.array([f"H{i}" for i in h]), np.array([f"M{i}" for i in m]), y)


def feats(d, seed=2, dim=8):
    rng = np.random.default_rng(seed)
    return {a: rng.normal(size=dim) for a in set(d.human) | set(d.microbe)}


class Tests(unittest.TestCase):
    def test_edge_split_leaks_nothing(self):
        d = synth()
        tr_i, te_i, info = splits.edge_split(d, 0.2, seed=3)
        train, test = splits.materialize(d, tr_i, te_i)
        self.assertFalse(set(zip(train.human, train.microbe)) & set(zip(test.human, test.microbe)))
        self.assertEqual(len(train) + len(test), len(d))
        self.assertEqual(info["n_test"], len(test))
        for m in (baselines.Degree(), baselines.Random()):    # models refuse un-materialized data
            with self.assertRaises(TypeError):
                m.fit(d)
        again = splits.edge_split(d, 0.2, seed=3)             # reproducible
        np.testing.assert_array_equal(again[1], te_i)

    def test_cold_start_shares_no_human(self):
        d = synth()
        tr_i, te_i, info = splits.cold_start_split(d, 0.2, seed=3)
        train, test = splits.materialize(d, tr_i, te_i)
        self.assertFalse(set(train.human) & set(test.human))
        self.assertEqual(len(train) + len(test), len(d))
        self.assertEqual(info["edges_surviving_frac"], 1.0)

    def test_noise_gives_auc_half(self):
        d = synth(label="noise")
        f = feats(d)
        for scheme in ("edge", "cold"):
            tr, te, _ = (splits.edge_split if scheme == "edge" else splits.cold_start_split)(d, 0.3, 0)
            train, test = splits.materialize(d, tr, te)
            for m in (baselines.Random(0), baselines.Degree("pos"), baselines.Degree("all"), baselines.LogReg(f)):
                auc = metrics.roc_auc(test.label, m.fit(train).score(test))
                print(f"noise  {scheme:<4} {m.name:<11} AUC={auc:.3f}")
                self.assertAlmostEqual(auc, 0.5, delta=0.06, msg=f"{scheme}/{m.name}")

    def test_degree_label_gives_auc_one(self):
        d = synth(label="degree")
        tr, te, _ = splits.edge_split(d, 0.3, 0)
        train, test = splits.materialize(d, tr, te)
        for m in (baselines.Degree("pos"), baselines.Degree("all")):
            sc = m.fit(train).score(test)
            auc = metrics.roc_auc(test.label, sc)
            print(f"degree-label {m.name:<11} AUC={auc:.3f} AUPRC={metrics.average_precision(test.label, sc):.3f}")
        sc = baselines.Degree("pos").fit(train).score(test)
        self.assertGreater(metrics.roc_auc(test.label, sc), 0.97)
        self.assertGreater(metrics.average_precision(test.label, sc), 0.9)
        r = baselines.Random(0).fit(train).score(test)
        self.assertAlmostEqual(metrics.roc_auc(test.label, r), 0.5, delta=0.06)

    def test_metrics_known_values(self):
        y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])  # sklearn doc example
        self.assertAlmostEqual(metrics.roc_auc(y, s), 0.75)
        self.assertAlmostEqual(metrics.average_precision(y, s), 0.8333333, places=6)
        self.assertAlmostEqual(metrics.roc_auc(y, np.zeros(4)), 0.5)  # all ties

    def test_runner_end_to_end(self):
        d = synth(n=1500, label="degree")
        f = feats(d)
        with tempfile.TemporaryDirectory() as t:
            p, fp = os.path.join(t, "d.tsv"), os.path.join(t, "f.tsv")
            with open(p, "w") as o:
                o.write("human_acc\tmicrobe_acc\tlabel\n")
                o.writelines(f"{a}\t{b}\t{c}\n" for a, b, c in zip(d.human, d.microbe, d.label))
            with open(fp, "w") as o:
                o.writelines(a + "\t" + "\t".join(map(str, v)) + "\n" for a, v in f.items())
            r = run_eval.run(p, fp, "cold", seed=5, n_boot=100)
            run_eval.print_table(r)
            json.dumps(r)
            self.assertEqual(len(r["input_sha256"]["data"]), 64)
            self.assertEqual(set(r["results"]), {"random", "degree_pos", "degree_all", "logreg"})


if __name__ == "__main__":
    unittest.main()


class TestInvertedDegreeIsReported(unittest.TestCase):
    """A degree artefact can run either direction. The superseded dataset's ran inverted
    (AUROC 0.378 = 0.622 flipped), so a harness that only reports signed AUROC would call it
    uninformative. Separability must surface it."""

    def test_inverted_label_reports_same_separability(self):
        import numpy as np, splits, metrics
        rng = np.random.default_rng(0)
        s = rng.normal(size=400)
        y = (s > 0).astype(int)
        hi = metrics.roc_auc(y, s)
        lo = metrics.roc_auc(1 - y, s)          # same scores, flipped labels
        self.assertGreater(hi, 0.95)
        self.assertLess(lo, 0.05)
        self.assertAlmostEqual(max(hi, 1 - hi), max(lo, 1 - lo), places=6)
