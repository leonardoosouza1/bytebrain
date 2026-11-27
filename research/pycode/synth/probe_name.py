"""Does a units.py checkpoint read the function name? (mirror measurement, no training)

For oracle functions of a split, the body loss (nats per FUNCTION, summed over the body units after the def line)
is measured twice: with the true name and with the name of another task of the same split and arity (same body)
whose header has the same length in units, so every body unit keeps its absolute position.
name_info = loss(swapped) - loss(true): ~0 means the body is written without reading the name.
Also strict pass@1 on train functions (memorised?) next to test_a (generalised?).

Usage: probe_name.py CKPT [CKPT ...] --out FILE.json
"""

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import synth2  # noqa: E402
import units as U  # noqa: E402
from synth2 import name_of, nargs, source  # noqa: E402


@torch.no_grad()
def body_loss(net, unit, pairs, ctx, dev="cuda"):
    """pairs: [(text_with_name, body_char_start)] -> summed CE over units fully inside the body, per pair."""
    out = []
    for c in range(0, len(pairs), 64):
        chunk = pairs[c:c + 64]
        enc = []
        for text, start in chunk:
            if isinstance(unit, U.Bytes):
                ids = unit.encode(text)
                w = [1 if i >= start else 0 for i in range(len(ids))]
            else:
                e = unit.tok.encode(text)
                ids = [unit.to_c[i] for i in e.ids]
                w = [1 if a >= start else 0 for a, _ in e.offsets]
            enc.append((ids[:ctx + 1], w[:ctx + 1]))
        L = max(len(i) for i, _ in enc)
        x = torch.zeros(len(enc), L, dtype=torch.long)
        wt = torch.zeros(len(enc), L - 1)
        for r, (ids, w) in enumerate(enc):
            x[r, :len(ids)] = torch.tensor(ids)
            wt[r, :len(ids) - 1] = torch.tensor(w[1:], dtype=torch.float)
        x, wt = x.to(dev), wt.to(dev)
        logits = net(x[:, :-1]).float()
        nll = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
        out += (nll * wt).sum(1).tolist()
    return out


def ulen(unit, text):
    return len(unit.encode(text)) if isinstance(unit, U.Bytes) else len(unit.tok.encode(text).ids)


def probe(path, split, n, dev="cuda", skip_pass=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    info = ck["info"]
    unit = U.make_unit(info["unit"], None)
    assert info.get("unit_sig") in (None, getattr(unit, "sig", None)), "alphabet changed since this ckpt"
    net = U.UnitGPT(info["vocab"], 256, 4, 4, info["ctx"])
    net.load_state_dict(ck["model"])
    net = net.to(dev).eval()
    shape = U.SHAPE[info["unit"]]
    res = {"ckpt": path, "unit": info["unit"], "seed": info["seed"], "step": ck.get("step")}
    r = random.Random(3)
    for sp in ["train", "test_a", "test_b"]:
        hdr = lambda name, u: f"{U.PREFIX}def {name}({'xs, k' if nargs(u) == 2 else 'xs'}):\n"  # noqa: E731
        by_key = {}
        for u, f in split[sp]:
            by_key.setdefault((nargs(u), ulen(unit, hdr(name_of(u, f), u))), []).append(name_of(u, f))
        tasks = r.sample(split[sp], min(n, len(split[sp])))
        true, swap, skipped = [], [], 0
        for u, f in tasks:
            h = hdr(name_of(u, f), u)
            pool = [x for x in by_key[(nargs(u), ulen(unit, h))] if x != name_of(u, f)]
            if not pool:
                skipped += 1
                continue
            body = source(u, f).split("\n", 1)[1] + "\n"           # corpus separator "\n\n" ends a function
            for hh, bucket in ((h, true), (hdr(r.choice(pool), u), swap)):
                bucket.append((hh + body, len(hh)))
        lt, ls = body_loss(net, unit, true, info["ctx"], dev), body_loss(net, unit, swap, info["ctx"], dev)
        res[sp] = {"n": len(lt), "skipped_no_same_length_partner": skipped, "body_nats_true": round(sum(lt) / len(lt), 3),
                   "body_nats_swapped": round(sum(ls) / len(ls), 3),
                   "name_info_nats": round((sum(ls) - sum(lt)) / len(lt), 3),
                   "true_better_share": round(sum(a < b for a, b in zip(lt, ls)) / len(lt), 3)}
    if skip_pass:                                             # CPU smoke: sampling path is GPU-only
        return res
    res["train_pass@1"] = U.evaluate(net, unit, split["train"], shape, n, 4)["pass@1"]
    res["train_greedy_pass@1"] = U.evaluate(net, unit, split["train"], shape, n, 1, temp=0)["pass@1"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mem-frac", type=float, default=0.4)
    ap.add_argument("--cpu-smoke", action="store_true", help="CPU, no pass@1, small n")
    a = ap.parse_args()
    if not a.cpu_smoke:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    split = json.load(open(f"{synth2.D}/splits.json"))
    rows = []
    for p in a.ckpts:
        rows.append(probe(p, split, a.n, "cpu" if a.cpu_smoke else "cuda", a.cpu_smoke))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
