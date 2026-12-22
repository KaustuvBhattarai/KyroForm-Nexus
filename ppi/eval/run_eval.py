"""python run_eval.py DATA.tsv [--features F.tsv] [--split edge|cold] [--seed 0] [--out result.json]"""
import argparse, datetime, hashlib, json
import baselines, metrics, splits


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(data_path, features_path=None, scheme="edge", seed=0, test_frac=0.2, n_boot=1000):
    data = splits.load_pairs(data_path)
    split_fn = {"edge": splits.edge_split, "cold": splits.cold_start_split}[scheme]
    tr_idx, te_idx, info = split_fn(data, test_frac, seed)
    train, test = splits.materialize(data, tr_idx, te_idx)
    models = [baselines.Random(seed), baselines.Degree("pos"), baselines.Degree("all")]
    if features_path:
        models.append(baselines.LogReg(splits.load_features(features_path)))
    results = {m.name: metrics.evaluate(test.label, m.fit(train).score(test), n_boot, seed) for m in models}
    return {"seed": seed, "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "input_sha256": {"data": sha256(data_path),
                             **({"features": sha256(features_path)} if features_path else {})},
            "split": info, "results": results}


def print_table(r):
    s = r["split"]
    print(f"split={s['scheme']} seed={r['seed']} train={s['n_train']} test={s['n_test']} "
          f"test_pos_rate={s['pos_rate_test']:.3f}  (AUPRC chance = pos rate)")
    print(f"{'baseline':<12}{'AUROC [95% CI]':<28}{'AUPRC [95% CI]':<28}{'separability':<13}")
    for name, m in r["results"].items():
        f = lambda k: f"{m[k]['value']:.3f} [{m[k]['lo']:.3f}, {m[k]['hi']:.3f}]"
        auc = m["auroc"]["value"]
        # A baseline scoring well BELOW 0.5 is not uninformative: it predicts the label with its
        # sign flipped, and carries max(auc, 1-auc) of separability. The superseded dataset in this
        # project had exactly that -- human-protein degree scored AUROC 0.378, i.e. 0.622 inverted.
        # Reporting only the signed AUROC would have hidden the confound. See ppi/DATASET_AUDIT.md.
        sep = max(auc, 1.0 - auc)
        mark = f"{sep:.3f} (inv)" if auc < 0.5 else f"{sep:.3f}"
        print(f"{name:<12}{f('auroc'):<28}{f('auprc'):<28}{mark:<13}")
    if any(m["auroc"]["value"] < 0.45 for m in r["results"].values()):
        print("  note: a baseline below 0.45 is informative inverted; treat its separability, "
              "not its AUROC, as the bar a model must clear.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("data"); a.add_argument("--features")
    a.add_argument("--split", choices=["edge", "cold"], default="edge")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--test-frac", type=float, default=0.2)
    a.add_argument("--boot", type=int, default=1000)
    a.add_argument("--out", default="eval_result.json")
    a = a.parse_args()
    r = run(a.data, a.features, a.split, a.seed, a.test_frac, a.boot)
    print_table(r)
    json.dump(r, open(a.out, "w"), indent=2)
    print("wrote", a.out)
