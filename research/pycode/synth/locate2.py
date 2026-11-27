"""Verified on-policy rounds on synth2, for a units.py checkpoint of any unit (bytes, Qwen-Coder tokens, learned).

synth v1 result being carried over: propose -> keep only verified bodies -> fine-tune (+ replay) lifted unseen
3-primitive names 25.7 -> 99.8; per-line truth beat final-output truth by 11 pp; unlikelihood on the wrong line hurt.

Per-unit truth on synth2: a body is cut into unit blocks, each ending at a top-level `    xs = ...` line (every
synth2 unit ends that way; loop units keep their helper lines inside the block). Block i is checked by running the
generated head + blocks[:i+1] + `return xs` on the 40 inputs against the reference list state after the first i+1
units. Every body line must also be a canonical synth2 line and the head must equal the reference head (no prints,
comments or default arguments slipping through an output-only judge).

Arms (same optimizer, replay, task stream and budget; only what counts as an own training example changes):
  replay : no own examples (control: the effect of more fine-tuning on the training text alone)
  whole  : whole canonical bodies with strict grade 1.0 AND every unit block verified (final truth + unit truth)
  prefix : whole + for other bodies the verified canonical prefix (blocks before the first wrong or non-canonical
           one), loss on that prefix only
Own examples are deduplicated by text; whole functions end with the corpus separator "\\n\\n".

Usage:
  locate2.py check  --ckpt CKPT                            (CPU: oracle and broken bodies, weights, canonical filter)
  locate2.py train  --ckpt CKPT --arm {replay,whole,prefix} --out-dir DIR [--rounds 6 --steps 250 --seed 0]
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import synth2  # noqa: E402
import units as U  # noqa: E402
from synth2 import grade, head, name_of, reference, source  # noqa: E402
from eval_samples import cut_function  # noqa: E402

CANON = {f"    {l}" for ls in synth2.UNITS.values() for l in ls} | {f"    {l}" for l in synth2.FINAL.values()}


def blocks(src):
    """-> (unit blocks [[line]], rest [line]) of a body; rest holds what follows the last unit (the final)."""
    lines = [l for l in src.split("\n")[1:] if l.strip()]
    out, cur = [], []
    for l in lines:
        cur.append(l)
        if l.startswith("    xs =") and not l.startswith("    xs =="):
            out.append(cur)
            cur = []
    return out, cur


def canonical(src, units, final):
    """head equals the reference head and every non-blank body line is a synth2 line."""
    first, _, body = src.partition("\n")
    return first + "\n" == head(units, final) and all(l in CANON for l in body.split("\n") if l.strip())


def witnessed(units, need=20):
    """every unit leaves a non-empty list on >= need of the 40 inputs (else a skipped/wrong unit can hide)."""
    return all(sum(st != "[]" for st in reference(units[:i + 1], "")) >= need for i in range(len(units)))


def diagnose(tasks, srcs):
    """-> per task, per sample: {"ok_blocks" (leading verified unit blocks), "strict", "canon", "exact"}."""
    items, index = [], []
    for t, ((u, f), ss) in enumerate(zip(tasks, srcs)):
        for j, s in enumerate(ss):
            bl, _ = blocks(s)
            head_line = s.split("\n", 1)[0]
            for i in range(min(len(bl), len(u))):
                body = "\n".join(l for b in bl[:i + 1] for l in b)
                items.append((f"{head_line}\n{body}\n    return xs\n", name_of(u, f), synth2.nargs(u)))
                index.append((t, j, i))
    outs = []
    for c in range(0, len(items), 256):
        outs += synth2.run_many(items[c:c + 256])
    got = dict(zip(index, outs))
    strict = grade(tasks, srcs)
    res = []
    for t, ((u, f), ss) in enumerate(zip(tasks, srcs)):
        ref = [reference(u[:i + 1], "") for i in range(len(u))]
        row = []
        for j, s in enumerate(ss):
            bl, _ = blocks(s)
            ok = 0
            if s.split("\n", 1)[0] + "\n" == head(u, f):              # a later non-canonical line must not
                for i in range(min(len(bl), len(u))):                  # discard the verified prefix before it
                    if got.get((t, j, i)) != ref[i] or any(l not in CANON for l in bl[i]):
                        break
                    ok += 1
            canon = canonical(s, u, f)
            row.append({"ok_blocks": ok, "strict": strict[t][j] == 1.0, "canon": canon,
                        "exact": canon and strict[t][j] == 1.0 and ok == len(u) == len(bl)})
        res.append(row)
    return res


def encode_weighted(unit, text, w_from, w_to):
    """ids of text and a weight per id: 1 for ids lying inside [w_from, w_to) chars, else 0. None if the text holds
    a unit outside the vocabulary (a token arm sample with an unseen merge)."""
    if isinstance(unit, U.Bytes):
        try:
            ids = unit.encode(text)
        except KeyError:
            return None
        return ids, [1 if w_from <= i < w_to else 0 for i in range(len(ids))]
    enc = unit.tok.encode(text)
    if any(i not in unit.to_c for i in enc.ids):
        return None
    return [unit.to_c[i] for i in enc.ids], [1 if a >= w_from and b <= w_to else 0 for a, b in enc.offsets]


def examples(unit, tasks, srcs, dg, arm):
    """-> ([(ids, weights)] distinct own training sequences for this arm, counts)."""
    texts = {}
    for (u, f), ss, row in zip(tasks, srcs, dg):
        start = len(unit.decode(U.prompt_ids(unit, u, f)))          # the prompt is never a target (tokens may end
        for s, d in zip(ss, row):                                    # the prompt before `(`: start where it ends)
            if arm == "replay":
                break
            if d["exact"]:
                body = "".join(l + "\n" for l in s.split("\n")[1:] if l.strip())     # blank lines are not trained
                texts[U.PREFIX + s.split("\n", 1)[0] + "\n" + body + "\n"] = start  # corpus separator "\n\n" ends it
            elif arm == "prefix" and d["ok_blocks"] > 0:
                bl, _ = blocks(s)
                texts[U.PREFIX + s.split("\n", 1)[0] + "\n" +
                      "".join(l + "\n" for b in bl[:d["ok_blocks"]] for l in b)] = start
    out, skipped = [], 0
    for text, start in texts.items():
        x = encode_weighted(unit, text, start, len(text))
        if x is None:
            skipped += 1
        else:
            out.append(x)
    return out, {"distinct": len(texts), "skipped": skipped}


def batch_loss(net, seqs, ctx):
    L = min(ctx + 1, max(len(i) for i, _ in seqs))
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    w = torch.zeros(len(seqs), L - 1)
    for r, (ids, wt) in enumerate(seqs):
        ids, wt = ids[:L], wt[:L]
        x[r, :len(ids)] = torch.tensor(ids)
        w[r, :len(ids) - 1] = torch.tensor(wt[1:len(ids)], dtype=torch.float)     # weight of the TARGET unit
    dev = next(net.parameters()).device
    x, w = x.to(dev), w.to(dev)
    logits = net(x[:, :-1]).float()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
    return (nll * w.reshape(-1)).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def propose(net, unit, tasks, k, shape, temp=0.8, rng=None):
    """same generation path as units.evaluate (grouped by prompt length, early stop by the cut_function rule)."""
    prompts = [U.prompt_ids(unit, u, f) for u, f in tasks]
    srcs = [[None] * k for _ in tasks]
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    stop = U.stop_tables(unit)
    net.eval()
    for idx in by_len.values():
        for c in range(0, len(idx), 256 // k):
            part = idx[c:c + 256 // k]
            ids = torch.tensor([prompts[i] for i in part for _ in range(k)], device="cuda")
            gen = U.sample(net, ids, shape["gen"], temp, rng, stop).cpu().tolist()
            for j, i in enumerate(part):
                for r in range(k):
                    text = unit.decode(prompts[i] + gen[j * k + r])
                    srcs[i][r] = cut_function(text[len(U.PREFIX):] if text.startswith(U.PREFIX) else text)[0]
    return srcs


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    info = ck["info"]
    unit = U.make_unit(info["unit"], None)
    assert info.get("unit_sig") in (None, getattr(unit, "sig", None)), "alphabet changed since this ckpt"
    assert unit.vocab == info["vocab"], (unit.vocab, info["vocab"])
    net = U.UnitGPT(info["vocab"], 256, 4, 4, info["ctx"])
    net.load_state_dict(ck["model"])
    return net, unit, info


def check(a):
    """CPU only: oracle bodies verify fully; a body with one unit replaced by a behaviourally different one fails at
    that block; a print line is refused; weights cover exactly the text after the prompt."""
    net, unit, info = load(a.ckpt)
    split = json.load(open(f"{synth2.D}/splits.json"))
    r = random.Random(5)
    tasks = [t for t in r.sample(split["self"], 80) if witnessed(t[0])][:40]
    refs = [[source(u, f)] for u, f in tasks]
    broken, where = [], []
    for u, f in tasks:
        i = r.randrange(len(u))
        pool = [x for x in synth2.UNITS if x not in synth2.HELD and synth2.nargs(u[:i] + [x] + u[i + 1:]) == synth2.nargs(u)
                and reference(u[:i] + [x], "") != reference(u[:i + 1], "")]
        v = u[:i] + [r.choice(pool)] + u[i + 1:]
        broken.append([source(v, f).replace(name_of(v, f), name_of(u, f), 1)])
        where.append(i)
    printed = [[source(u, f).replace("\n    return", "\n    print(xs)\n    return", 1)] for u, f in tasks]
    d_ok, d_bad, d_pr = diagnose(tasks, refs), diagnose(tasks, broken), diagnose(tasks, printed)
    ex_final, c_f = examples(unit, tasks, refs, d_ok, "whole")
    ex_pre, c_p = examples(unit, tasks, broken, d_bad, "prefix")
    ex_rep, _ = examples(unit, tasks, refs, d_ok, "replay")
    ex_pr, _ = examples(unit, tasks, printed, d_pr, "prefix")      # print after the units: prefix kept, print never
    u0, f0 = tasks[0]
    ids, wt = ex_final[0]
    got = unit.decode([i for i, x in zip(ids, wt) if x])
    want = (U.PREFIX + source(u0, f0))[len(unit.decode(U.prompt_ids(unit, u0, f0))):] + "\n"
    print(json.dumps({"unit": info["unit"], "tasks": len(tasks),
                      "oracle_exact": sum(row[0]["exact"] for row in d_ok),
                      "broken_first_wrong_block_located": sum(row[0]["ok_blocks"] == i for row, i in zip(d_bad, where)),
                      "broken_still_exact": sum(row[0]["exact"] for row in d_bad),
                      "print_line_refused": sum(not row[0]["exact"] for row in d_pr),
                      "printed_prefix_kept": sum(row[0]["ok_blocks"] == len(u) for row, (u, _) in zip(d_pr, tasks)),
                      "printed_examples_with_print": sum("print" in unit.decode(i) for i, _ in ex_pr),
                      "examples_whole": len(ex_final), "examples_prefix_from_broken": len(ex_pre),
                      "examples_replay": len(ex_rep), "counts": [c_f, c_p],
                      "weighted_text_ok": got == want}), flush=True)
    if got != want:
        print(json.dumps({"got": got, "want": want}))
    loss = batch_loss(net, ex_final[:4], info["ctx"])
    print(json.dumps({"batch_loss_cpu": round(loss.item(), 4)}))


def train(a):
    net, unit, info = load(a.ckpt)
    net = net.cuda()
    shape = U.SHAPE[info["unit"]]
    split = json.load(open(f"{synth2.D}/splits.json"))
    pool = [t for t in split["self"] if witnessed(t[0])]
    torch.manual_seed(a.seed)
    brng = random.Random(a.seed + 7)                                  # batches only (arms consume it differently)
    grng = torch.Generator(device="cuda").manual_seed(a.seed + 100)
    replay = []
    for fn in open(f"{synth2.D}/train.txt").read().split("\n\n"):
        if fn.strip():
            text = U.PREFIX + fn.strip("\n") + "\n\n"
            x = encode_weighted(unit, text, len(U.PREFIX), len(text))
            if x is not None:
                replay.append(x)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"{info['unit']}_s{info['seed']}_{a.arm}_r{a.seed}"
    log = []
    t0 = time.perf_counter()
    for rd in range(a.rounds):
        tasks = random.Random(a.seed * 1000 + rd).sample(pool, a.n)  # same task stream in every arm
        tp = time.perf_counter()
        srcs = propose(net, unit, tasks, a.k, shape, rng=grng)
        tp = time.perf_counter() - tp
        dg = diagnose(tasks, srcs)
        own, counts = examples(unit, tasks, srcs, dg, a.arm)
        flat = [d for row in dg for d in row]
        st = {"round": rd, "strict": round(sum(d["strict"] for d in flat) / len(flat), 4),
              "exact": round(sum(d["exact"] for d in flat) / len(flat), 4),
              "canon": round(sum(d["canon"] for d in flat) / len(flat), 4),
              "strict_not_canon": sum(d["strict"] and not d["canon"] for d in flat),
              "mean_ok_blocks": round(sum(d["ok_blocks"] for d in flat) / len(flat), 3),
              "own": len(own), **counts, "propose_s": round(tp, 1)}
        if a.arm != "replay" and len(own) < 20:
            st["warning"] = "fewer than 20 own examples"
        net.train()
        for s in range(a.steps):
            bt = [brng.choice(own) for _ in range(a.batch // 2)] if own else []
            bt += [brng.choice(replay) for _ in range(a.batch - len(bt))]
            loss = batch_loss(net, bt, info["ctx"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        st["loss"] = round(loss.item(), 4)
        st["wall_s"] = round(time.perf_counter() - t0, 1)
        log.append(st)
        print(json.dumps(st), flush=True)
    row = {"wall_s": round(time.perf_counter() - t0, 1)}
    for sp in U.SPLITS:
        row[sp] = U.evaluate(net, unit, split[sp], shape, a.eval_n, 4)
        row[sp]["greedy_pass@1"] = U.evaluate(net, unit, split[sp], shape, a.eval_n, 1, temp=0)["pass@1"]
    print(json.dumps({k: (v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "example"})
                      for k, v in row.items()}), flush=True)
    json.dump({"ckpt": a.ckpt, "arm": a.arm, "args": vars(a), "pool": len(pool), "rounds": log, "eval": row},
              open(f"{a.out_dir}/locate2_{tag}.json", "w"), indent=1)
    torch.save({"model": net.state_dict(), "info": info, "locate2": log}, f"{a.out_dir}/ckpt_locate2_{tag}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "train"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", default="prefix", choices=["replay", "whole", "prefix"])
    ap.add_argument("--out-dir")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-frac", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "check":
        return check(a)
    if not a.out_dir:
        ap.error("train needs --out-dir")
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    train(a)


if __name__ == "__main__":
    main()
