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


def standardize(X_h, X_m, tr, idx_h, idx_m):
    """Z-score each feature dimension using TRAINING nodes only.

    Raw mean-pooled ESM-2 is strongly anisotropic -- mean pairwise cosine 0.876 on this set, norms
    around 7 -- and an unstandardized 1280-dim input leaves the first layer stuck at the constant
    solution (train loss ln(2) = 0.693). Statistics come from nodes appearing in the training split
    so that held-out proteins contribute nothing, even though node features carry no label.
    """
    import numpy as np
    seen_h = np.unique(idx_h(tr.human))
    seen_m = np.unique(idx_m(tr.microbe))
    pool = np.concatenate([X_h[seen_h], X_m[seen_m]], axis=0)
    mu, sd = pool.mean(0), pool.std(0)
    sd[sd < 1e-6] = 1.0
    return (X_h - mu) / sd, (X_m - mu) / sd


def run_model(encoder_name, X_h, X_m, tr, te, idx_h, idx_m, args, device, val=None):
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

    # Optional validation set for early stopping. Selecting on the test fold would turn the
    # reported number into a best-of-N maximum, which is the kind of silent optimism this project
    # exists to avoid.
    vh = vm = vy = None
    if val is not None:
        vh = torch.as_tensor(idx_h(val.human), dtype=torch.long, device=device)
        vm = torch.as_tensor(idx_m(val.microbe), dtype=torch.long, device=device)
        vy = val.label

    best = (-1.0, None, 0)
    for epoch in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xh, xm, graph_h, graph_m, ph, pm), y)
        loss.backward(); opt.step()
        if val is not None and (epoch + 1) % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                vs = model(xh, xm, graph_h, graph_m, vh, vm).cpu().numpy()
            a = metrics.roc_auc(vy, vs)
            sep = max(a, 1 - a)
            if sep > best[0]:
                best = (sep, {k: v.detach().clone() for k, v in model.state_dict().items()},
                        epoch + 1)
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    with torch.no_grad():
        return (model(xh, xm, graph_h, graph_m, qh, qm).cpu().numpy(), float(loss),
                {"val_separability": best[0], "best_epoch": best[2]})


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
    a.add_argument("--no-standardize", action="store_true")
    a.add_argument("--eval-every", type=int, default=10)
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

    # Carve a validation fold out of TRAIN for early stopping; test is touched once, at the end.
    vi_tr, vi_va, _ = splits.edge_split(tr, test_frac=0.2, seed=args.seed + 1000)
    tr_in, val = splits.materialize(tr, vi_tr, vi_va)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.no_standardize:
        X_h, X_m = standardize(X_h, X_m, tr, mh, mm)
        print("features standardized on training nodes")
    results = {}

    for name in ("degree_pos", "random"):
        b = (baselines.Degree(count="pos") if name == "degree_pos" else baselines.Random(seed=args.seed))
        s = b.fit(tr).score(te)
        results[name] = metrics.evaluate(te.label, s, seed=args.seed)

    for name in ("mlp_ablation", "hgnn"):
        t0 = time.time()
        s, loss, extra = run_model("hgnn" if name == "hgnn" else "mlp",
                                   X_h, X_m, tr_in, te, mh, mm, args, device, val=val)
        results[name] = metrics.evaluate(te.label, s, seed=args.seed)
        results[name].update(extra)
        print(f"  {name}: train loss {loss:.4f}, best epoch {extra['best_epoch']} "
              f"(val sep {extra['val_separability']:.3f}), {time.time()-t0:.1f}s")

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
