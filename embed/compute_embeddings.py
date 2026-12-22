#!/usr/bin/env python3
"""ESM-2 mean-pooled protein embeddings.

The superseded implementation in this project did:

    inputs = tokenizer(batch_seqs, padding=True, truncation=True, max_length=1024)
    emb = model(**inputs).last_hidden_state.mean(dim=1)

`.mean(dim=1)` averages over every position, including the padding added to reach the longest
sequence in the batch, and including the <cls>/<eos> special tokens. A short protein batched beside
a long one therefore takes most of its vector from padding, and its embedding depends on which
other proteins happened to share its batch. See embed/FINDINGS.md.

This implementation masks padding and special tokens, so an embedding is a function of the protein
alone. test_embeddings.py pins that property.

Usage:  pixi run -e ml python embed/compute_embeddings.py embed/data/ppi_sequences.tsv
"""
import argparse, csv, hashlib, json, os, pathlib, sys, time

MODEL = "facebook/esm2_t33_650M_UR50D"
MAX_TOKENS = 1024          # ESM-2 t33 supports 1026 positions; leave room for <cls>/<eos>


def mean_pool(hidden, attention_mask, special_mask):
    """Mean over real residue positions only: no padding, no <cls>/<eos>."""
    keep = (attention_mask.bool() & ~special_mask.bool()).unsqueeze(-1)
    counts = keep.sum(dim=1).clamp(min=1)
    return (hidden * keep).sum(dim=1) / counts


def load_model(device):
    from transformers import AutoTokenizer, AutoModel
    import torch
    tok = AutoTokenizer.from_pretrained(MODEL)
    # add_pooling_layer=False: the checkpoint has no pooler, so transformers would otherwise
    # RANDOMLY INITIALISE pooler.dense. We read last_hidden_state and never pooler_output, but a
    # randomly-initialised tensor sitting in the model is a trap for the next person to edit this.
    model = AutoModel.from_pretrained(
        MODEL, dtype=torch.float16 if device == "cuda" else torch.float32,
        add_pooling_layer=False)
    model.eval().to(device)
    return tok, model


def embed_batch(tok, model, seqs, device):
    import torch
    enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
    enc = {k: v.to(device) for k, v in enc.items()}
    special = torch.zeros_like(enc["input_ids"], dtype=torch.bool)
    for sid in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id):
        if sid is not None:
            special |= enc["input_ids"] == sid
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state
    return mean_pool(hidden.float(), enc["attention_mask"], special).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", help="TSV with columns accession, length, sequence")
    ap.add_argument("--out", default="embed/data/esm2_650M.tsv")
    ap.add_argument("--batch-tokens", type=int, default=4096,
                    help="token budget per batch; batches are built length-sorted")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = list(csv.DictReader(open(args.sequences), delimiter="\t"))
    seqs = {r["accession"]: r["sequence"] for r in rows}

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():                                   # resumable
        with open(out) as fh:
            done = {l.split("\t", 1)[0] for l in fh if l.strip()}
        print(f"resuming: {len(done)} already embedded")

    todo = [a for a in seqs if a not in done]
    # Length-sorted batching keeps padding small. Correctness does not depend on it -- the pooling
    # masks padding either way -- but it makes the run several times faster.
    todo.sort(key=lambda a: len(seqs[a]))
    tok, model = load_model(device)
    print(f"{MODEL} on {device}; {len(todo)} to embed")

    t0, n = time.time(), 0
    with open(out, "a") as fh:
        batch = []
        def flush():
            nonlocal batch, n
            if not batch:
                return
            vecs = embed_batch(tok, model, [seqs[a][:MAX_TOKENS - 2] for a in batch], device)
            for acc, v in zip(batch, vecs):
                fh.write(acc + "\t" + "\t".join(f"{x:.6f}" for x in v) + "\n")
            fh.flush()
            n += len(batch)
            batch = []
            print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s", end="\r", flush=True)

        for acc in todo:
            batch.append(acc)
            if len(batch) * min(len(seqs[batch[0]]), MAX_TOKENS) > args.batch_tokens or len(batch) >= 16:
                flush()
        flush()
    print(f"\nwrote {out}")

    meta = {"model": MODEL, "device": device, "n_embedded": n,
            "pooling": "mean over residues, padding and special tokens excluded",
            "max_tokens": MAX_TOKENS,
            "input_sha256": hashlib.sha256(open(args.sequences, "rb").read()).hexdigest()}
    json.dump(meta, open(str(out) + ".manifest.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
