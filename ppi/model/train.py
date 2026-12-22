#!/usr/bin/env python3
"""Train and evaluate link predictors on the host-bacterial interaction dataset.

Reports HeteroSAGE against its own no-message-passing ablation and against the degree baseline.
The degree baseline is the bar that matters: see ppi/DATASET_AUDIT.md, which records that degree
alone reaches ~0.57 separability on this data *before* any model was trained.

Usage:
  pixi run -e ml python ppi/model/train.py \
      ppi/dataset/data/ppi_dataset_organism.tsv embed/data/esm2_650M.tsv --split edge
"""
import argparse, hashlib, json, pathlib, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "eval"))
import hgnn                      # noqa: E402
import splits, metrics, baselines  # noqa: E402


def load_features(path, accs, dim_fallback=1280):
    """Rows are: accession, then floats. Missing proteins get a zero vector, and are counted."""
    vecs = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            vecs[p[0]] = np.asarray(p[1:], dtype=np.float32)
    dim = len(next(iter(vecs.values()))) if vecs else dim_fallback
    X = np.zeros((len(accs), dim), dtype=np.float32)
    missing = 0
    for i, a in enumerate(accs):
        if a in vecs:
            X[i] = vecs[a]
        else:
            missing += 1
    return X, dim, missing


def run_model(encoder_name, X_h, X_m, tr, te, idx_h, idx_m, args, device):
    torch.manual_seed(args.seed)
    d = X_h.shape[1]
    enc = (hgnn.HeteroSAGE(d, args.hidden, args.layers, args.dropout) if encoder_name == "hgnn"
           else hgnn.MLPEncoder(d, args.hidden, args.layers, args.dropout))
    model = hgnn.LinkPredictor(enc, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    xh = torch.from_numpy(X_h).to(device)
    xm = torch.from_numpy(X_m).to(device)

    # The message-passing graph is TRAINING POSITIVES ONLY. Held-out pairs never enter it.
    tr_pos = tr.label == 1
    graph_h = torch.as_tensor(idx_h(tr.human[tr_pos]), dtype=torch.long, device=device)
    graph_m = torch.as_tensor(idx_m(tr.microbe[tr_pos]), dtype=torch.long, device=device)

    te_pairs = set(zip(idx_h(te.human).tolist(), idx_m(te.microbe).tolist()))
    assert not (set(zip(graph_h.tolist(), graph_m.tolist())) & te_pairs), \
        "a held-out pair is present in the message-passing graph"

    ph = torch.as_tensor(idx_h(tr.human), dtype=torch.long, device=device)
    pm = torch.as_tensor(idx_m(tr.microbe), dtype=torch.long, device=device)
    y = torch.as_tensor(tr.label, dtype=torch.float32, device=device)
    qh = torch.as_tensor(idx_h(te.human), dtype=torch.long, device=device)
    qm = torch.as_tensor(idx_m(te.microbe), dtype=torch.long, device=device)

    for epoch in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xh, xm, graph_h, graph_m, ph, pm), y)
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(xh, xm, graph_h, graph_m, qh, qm).cpu().numpy(), float(loss)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data"); a.add_argument("features")
    a.add_argument("--split", choices=["edge", "cold"], default="edge")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=300)
    a.add_argument("--hidden", type=int, default=128)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--lr", type=float, default=0.01)
    a.add_argument("--wd", type=float, default=5e-4)
    a.add_argument("--out", default="ppi/model/result.json")
    args = a.parse_args()

    data = splits.load_pairs(args.data)
    humans = sorted(set(data.human)); microbes = sorted(set(data.microbe))
    idx_h = {k: i for i, k in enumerate(humans)}
    idx_m = {k: i for i, k in enumerate(microbes)}
    mh = np.vectorize(idx_h.get); mm = np.vectorize(idx_m.get)

    X_h, dim, miss_h = load_features(args.features, humans)
    X_m, _, miss_m = load_features(args.features, microbes)
    print(f"nodes: {len(humans)} human, {len(microbes)} microbe | feature dim {dim} "
          f"| missing features: {miss_h} human, {miss_m} microbe")

    split_fn = splits.edge_split if args.split == "edge" else splits.cold_start_split
    tr_i, te_i, info = split_fn(data, seed=args.seed)
    tr, te = splits.materialize(data, tr_i, te_i)
    print(f"split={info['scheme']} train={info['n_train']} test={info['n_test']} "
          f"test_pos_rate={info['pos_rate_test']:.3f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}

    for name in ("degree_pos", "random"):
        b = (baselines.Degree(count="pos") if name == "degree_pos" else baselines.Random(seed=args.seed))
        s = b.fit(tr).score(te)
        results[name] = metrics.evaluate(te.label, s, seed=args.seed)

    for name in ("mlp_ablation", "hgnn"):
        t0 = time.time()
        s, loss = run_model("hgnn" if name == "hgnn" else "mlp",
                            X_h, X_m, tr, te, mh, mm, args, device)
        results[name] = metrics.evaluate(te.label, s, seed=args.seed)
        print(f"  {name}: final train loss {loss:.4f}, {time.time()-t0:.1f}s")

    print(f"\n{'model':<14}{'AUROC [95% CI]':<28}{'AUPRC [95% CI]':<28}{'separability':<12}")
    for k, m in results.items():
        f = lambda t: f"{m[t]['value']:.3f} [{m[t]['lo']:.3f}, {m[t]['hi']:.3f}]"
        auc = m["auroc"]["value"]; sep = max(auc, 1 - auc)
        print(f"{k:<14}{f('auroc'):<28}{f('auprc'):<28}"
              f"{sep:.3f}{' (inv)' if auc < 0.5 else ''}")

    bar = max(results["degree_pos"]["auroc"]["value"], 1 - results["degree_pos"]["auroc"]["value"])
    print(f"\nthe bar is the degree baseline's separability: {bar:.3f} (not 0.5)")

    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"args": vars(args), "split": info, "device": device,
               "feature_dim": dim, "missing_features": {"human": miss_h, "microbe": miss_m},
               "data_sha256": hashlib.sha256(open(args.data, "rb").read()).hexdigest(),
               "results": results, "degree_bar": bar}, open(out, "w"), indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
