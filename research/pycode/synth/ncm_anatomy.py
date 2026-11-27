"""Static anatomy of the released NCM checkpoints (ledger #66, 2026-10-30). Read-only file inspection, no inference.

For every task dir under --ckpt (tokenizer.pt + generator.pt, loaded with weights_only=True):
  params     : parameter count per group (encoder / quantizer codebooks / quantizer convs / decoder / generator ...)
  codebooks  : per level -> codes, live codes (EMA cluster size > 1% of uniform share), ever-hit codes, mean code norm,
               min / mean pairwise distance, participation ratio PR = (sum s^2)^2 / sum s^4 of the codebook
  heads      : per generator level head -> weight norm, PR, bias spread
  levels     : cosine similarity between learned level embeddings (wle)
Usage: ncm_anatomy.py --ckpt /media/llm-data/models/ncm/ckpt --out FILE.json   (CPU, GPU hidden)"""
import argparse
import json
import os
import re
from collections import defaultdict

import torch


def pr(w):
    s = torch.linalg.svdvals(w.double())
    return float((s ** 2).sum() ** 2 / (s ** 4).sum())


def group(k):
    k = re.sub(r"\.\d+\.", ".N.", k)
    for pfx in ("encoder.blocks", "encoder", "vq.embeddings", "vq.ema", "vq.codebook_hit", "vq.quant_resi",
                "vq.learned_down", "vq.learned_up", "vq", "decoder", "transformer.wte", "transformer.wle",
                "transformer.blocks", "transformer.ln_f", "lm_heads", "lm_head_l0", "l0_queries", "post_upsample",
                "ctx", "vqvae_local"):
        if k.startswith(pfx):
            return pfx
    return k.split(".")[0]


def params(sd):
    out = defaultdict(int)
    for k, v in sd.items():
        if v.is_floating_point() and not k.startswith(("attn_mask", "rope")):
            out[group(k)] += v.numel()
    return dict(out)


def codebooks(sd):
    rows = []
    i = 0
    while f"vq.embeddings.{i}.weight" in sd:
        e = sd[f"vq.embeddings.{i}.weight"].double()
        cs = sd.get(f"vq.ema_cluster_size_{i}")
        hit = sd.get(f"vq.codebook_hit_{i}")
        n = e.shape[0]
        d = torch.cdist(e, e)
        off = d[~torch.eye(n, dtype=torch.bool)]
        row = {"level": i, "codes": n, "norm_mean": round(float(e.norm(dim=1).mean()), 4),
               "dist_min": round(float(off.min()), 4), "dist_mean": round(float(off.mean()), 4),
               "pr": round(pr(e), 2), "dim": e.shape[1]}
        if cs is not None:
            share = cs / cs.sum().clamp_min(1e-12)
            row["live"] = int((share > 0.01 / n).sum())
            row["top1_share"] = round(float(share.max()), 4)
            p = share[share > 0]
            row["usage_entropy_bits"] = round(float(-(p * p.log2()).sum()), 3)
        if hit is not None:
            row["ever_hit"] = int((hit > 0).sum())
        rows.append(row)
        i += 1
    return rows


def heads(sd):
    rows = []
    i = 0
    while f"lm_heads.{i}.weight" in sd:
        w = sd[f"lm_heads.{i}.weight"]
        b = sd.get(f"lm_heads.{i}.bias")
        rows.append({"head": i, "shape": list(w.shape), "norm": round(float(w.norm()), 3), "pr": round(pr(w), 2),
                     "bias_std": round(float(b.std()), 4) if b is not None else None})
        i += 1
    return rows


def level_cos(sd):
    w = sd.get("transformer.wle.weight")
    if w is None:
        return None
    w = torch.nn.functional.normalize(w.double(), dim=1)
    return [[round(float(x), 3) for x in r] for r in (w @ w.t())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for root, _, files in sorted(os.walk(a.ckpt)):
        for f in sorted(files):
            if not f.endswith(".pt"):
                continue
            p = os.path.join(root, f)
            sd = torch.load(p, map_location="cpu", weights_only=True)["model"]
            key = os.path.relpath(p, a.ckpt)
            r = {"total": sum(v.numel() for k, v in sd.items() if v.is_floating_point()
                              and not k.startswith(("attn_mask", "rope"))), "params": params(sd)}
            if "vq.embeddings.0.weight" in sd:
                r["codebooks"] = codebooks(sd)
            if "lm_heads.0.weight" in sd:
                r["heads"] = heads(sd)
                r["level_cos"] = level_cos(sd)
            res[key] = r
            print(json.dumps({"file": key, "total": r["total"], "params": r["params"]}), flush=True)
            for row in r.get("codebooks", []):
                print("  cb", json.dumps(row), flush=True)
            for row in r.get("heads", []):
                print("  head", json.dumps(row), flush=True)
            del sd
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
