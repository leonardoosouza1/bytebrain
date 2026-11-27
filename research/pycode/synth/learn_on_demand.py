"""Learn on demand: a writer conditioned on intent bytes vs on a symbol id, 3 held-out ops (ledger C3, design A6, CPU).

Serves his goal "aprende sob demanda" (#35). multifn.Writer = nn.Embedding(len(SYM)) -> char GRU: a learned table that
cannot fail on a seen op and cannot write an unseen op. Here the writer reads INTENT bytes instead of the symbol id.

Intent = "<K> <op>: <description>", K = D (def block) | S (dispatch line). 4 hand-written plain-English paraphrases per
op (INTENTS; no Python body text, checked at start; other op names inside each intent are listed in the JSON cue_audit).
Target = multifn.block_text("def:<op>" | "disp:<op>"), END byte appended, greedy decoding, max_len 160 (gold <= 93).
Arms (same Phase A steps, batch 64, cosine lr 3e-3, seeds and (op, kind, paraphrase) stream; params within 10%):
  id      multifn.Writer unchanged: symbol id embedding -> char GRU, d = --d-id (64). A held op's two rows exist but
          never get a gradient in Phase A (fresh rows); the id arm ignores the paraphrase.
  intent  byte embedding -> bi-GRU encoder (packed, no pad leakage) over the intent; char GRU decoder with dot
          attention over the encoder states (input feeding) + pointer-generator copy head (copies intent bytes that
          exist in multifn.CH, e.g. the op name). d = the even d in [32, 64] whose params are closest to the id arm.
Split: held ops abs (neg), pct (div, mul), fact (loop + mul); train ops = the other 12, both kinds, paraphrases 0-2.
  Paraphrase 3 of every op is held out = the test intent. id arm: no paraphrase, its test input = its train input.
Functional pass (bwrap via e2e_pipeline.Batch, ast prefilter, never exec in-process):
  def  -> module = true defs of the op's transitive deps (multifn.block_text) + the written def; <op>(a, b) on CASES
  disp -> true defs of the op and its deps + main(op, a, b=0) holding the written line; main(op, a, b) on CASES
  op passes = def and disp both equal the gold outputs (e2e_pipeline.ref_all, same CASES).
Phase A (train 12 ops): seen-op exact / functional on the held-out paraphrase, train-paraphrase exact,
  held-op zero-shot exact / functional (held-out paraphrase).
Phase B (learn on demand), per held op separately, from the Phase A weights: fresh AdamW, lr --b-lr (1e-3) after a
  linear warmup of B_WARMUP (10) steps (amendment: without it one step at N=8 cut retention exact to .33), wd 0.01, batch 32 = 8 new-op examples (2 kinds x paraphrases 0-2) + 24 replay of the 12 old ops (MIX 1:3, 25% new).
  Check after every step (step 0 = zero-shot): write the new op from the held-out paraphrase; stop at the first
  functional pass or at --b-steps (cap 300 = 2400 new-op examples). After a pass, B_HOLD (5) more steps on the same
  stream, then check again: holds_after (a pass that flickers is not learned). Report steps, N = new-op examples seen, wall s
  (train + checks) and train s at the stop; retention = seen-op exact / op_pass on the held-out paraphrase at the stop
  and when N first reaches 8 / 32 / 128 (if before the stop); pass_within_N = share of (seed, op) runs passing with
  <= N examples.
Positive control: id arm seen-op exact >= 0.99 (a lookup; lower = bug).

Usage: learn_on_demand.py --out /media/llm-data/universe-runs/bytebrain-pycode-20261022/learn_on_demand/<run>
         [--seeds 3 --steps 1500 --b-steps 300 --b-lr 1e-3 --d-id 64 --threads 1 --arms id,intent --smoke]

Registered predictions (main session, 2026-10-26 ~19:50, before the full run; reference posctl2 = id arm, 1 seed, with
  warmup+hold: seen exact 1.0, held zero-shot 0.0, abs/fact/pct pass at N 336/648/656, holds 3/3, retention 1.0):
  P1 control: id A_seen_exact >= .99 on every seed.
  P2 id zero-shot: A_held_exact = 0 and A_held_op_pass = 0 (fresh rows cannot write an op they never saw).
  P3 gate: intent A_seen_exact >= .95 on the held-out paraphrase. Below that, P4-P6 get no verdict (fit failure).
  P4 intent zero-shot: a dispatch line is the shared template + the op name, which is inside the intent and copyable ->
     held disp exact >= 2/3 (mean over seeds); a def needs a body it never saw -> held def exact = 0, A_held_op_pass = 0.
     KILL of 'intent conditioning writes what it never saw': held disp exact <= .34 (no better than chance copying).
  P5 learn speed: intent B_examples_to_pass_median <= .7 x id median (disp already free, only the body to learn).
     KILL of 'intent learns faster on demand': intent median >= id median. Pass-and-hold: id 9/9, intent >= 7/9.
  P6 retention at stop: both arms exact >= .95 (replay 1:3).
  Not comparable by construction: id is tested on its training input, intent on an unseen paraphrase (harder for
  intent). Stated, not corrected: the id arm cannot take a paraphrase.

"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["HIP_VISIBLE_DEVICES"] = ""                 # ROCm torch ignores an empty CUDA_VISIBLE_DEVICES; shell sets 0
assert os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU only: CUDA_VISIBLE_DEVICES must be empty"

import argparse  # noqa: E402
import ast  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_pipeline as E2E  # noqa: E402  (bwrap Batch + gold outputs)
import multifn as MF  # noqa: E402

OUT_ROOT = "/media/llm-data/universe-runs/bytebrain-pycode-20261022/learn_on_demand"
HELD = ["abs", "fact", "pct"]
TRAIN_OPS = [o for o in MF.OPS if o not in HELD]
KINDS = ["def", "disp"]
KB = {"def": "D", "disp": "S"}
N_PARA, TEST_PARA = 4, 3
MIX_NEW, MIX_OLD = 8, 24
MILESTONES = [8, 32, 128]
B_WARMUP, B_HOLD = 10, 5
CH, END, START = MF.CH, MF.END, MF.END + 1
C2I = {c: i for i, c in enumerate(CH)}
MAX_LEN = 160

INTENTS = {   # op -> 4 descriptions; index TEST_PARA is never trained
    "add": ["sum of a and b", "a plus b", "the total of the two numbers", "put a and b together into one total"],
    "sub": ["difference of a and b, a minus b", "take b away from a", "a reduced by b",
            "what remains of a once b is taken off"],
    "mul": ["product of a and b", "a times b", "multiply a by b", "a scaled by b"],
    "div": ["a divided by b, no value when b is zero", "quotient of a over b, nothing if b is zero",
            "split a into b equal parts, undefined for a zero b", "a shared out over b, with no result for zero b"],
    "mod": ["remainder of a divided by b, no value when b is zero", "what is left after dividing a by b, nothing for zero b",
            "a modulo b, undefined if b is zero", "the leftover once all whole copies of b are removed from a, none for zero b"],
    "maxx": ["the larger of a and b", "maximum of a and b", "pick a if it is greater than b, otherwise b",
             "whichever of the two numbers is bigger"],
    "sqrt": ["square root of a, no value for a below zero", "the root of a, nothing when a is under zero",
             "the value that times itself gives a, undefined for a below zero",
             "a to the one half, refused when a is less than zero"],
    "neg": ["the negative of a, zero minus a", "flip the sign of a", "a with its sign reversed by subtracting it from zero",
            "the opposite number of a"],
    "abs": ["absolute value of a: negate a when a is below zero", "distance of a from zero",
            "a without its sign: flip a when it is below zero, keep it otherwise",
            "magnitude of a, using its negation when a is less than zero"],
    "square": ["a squared", "a multiplied by itself", "the area of a square with side a", "the product of a with itself"],
    "pow": ["a raised to the power b", "multiply a by itself b times, starting from one", "a to the b-th power for whole b",
            "b copies of a multiplied together, one when b is zero"],
    "fact": ["factorial of a: the product of the whole numbers from 2 up to a",
             "multiply every whole number from 2 to a together, one when a is below two",
             "the number of ways to order a distinct items", "running product 2 times 3 and so on up to a, one for small a"],
    "hyp": ["hypotenuse of a right triangle with legs a and b", "square root of the sum of a squared and b squared",
            "length of the long side of a right triangle with sides a and b", "distance from the origin to the point a, b"],
    "avg": ["average of a and b", "mean of two numbers: their sum divided by two", "the midpoint between a and b",
            "add a and b, then halve the result"],
    "pct": ["a percent of b", "a per cent of b: multiply them, then divide by one hundred", "a hundredths of b",
            "the product of a and b, divided by 100"],
}


def intent(o, k, p):
    return f"{KB[k]} {o}: {INTENTS[o][p]}"


def check_intents():
    """no Python body text in any description; -> cue audit (other op names inside each intent)."""
    body = sorted({l.strip() for ls, _ in MF.DEFS.values() for l in ls}) + ["return", "==", "range(", "None"]
    assert set(INTENTS) == set(MF.OPS) and all(len(v) == N_PARA for v in INTENTS.values())
    bad = [(o, d, b) for o, ds in INTENTS.items() for d in ds for b in body if b in d]
    assert not bad, bad
    return {o: [[x for x in MF.OPS if x != o and x in d.lower()] for d in ds] for o, ds in INTENTS.items()}


IV = sorted(set("".join(intent(o, k, p) for o in MF.OPS for k in KINDS for p in range(N_PARA))))
I2I = {c: i + 1 for i, c in enumerate(IV)}                      # 0 = pad


def deps(o):
    return [s.split(":")[1] for s in MF.plan_of_grouped((o,)) if s.startswith("def:")][:-1]


def module(o, k, text):
    lib = "".join(MF.block_text(f"def:{d}") for d in deps(o))
    if k == "def":
        return lib + text
    return lib + MF.block_text(f"def:{o}") + "def main(op, a, b=0):\n" + text + "    return None\n"


_FN = {}


def grade(items):
    """[(op, kind, text)] -> [functional pass]; one bwrap pass for the uncached ones."""
    ref, todo = E2E.ref_all(), []
    for o, k, t in items:
        if (o, k, t) in _FN:
            continue
        try:
            ast.parse(module(o, k, t))
            todo.append((o, k, t))
        except (SyntaxError, ValueError):
            _FN[(o, k, t)] = False
    todo = list(dict.fromkeys(todo))
    if todo:
        b = E2E.Batch()
        hs = [b.add(module(o, k, t), [("f:" if k == "def" else "d:") + o]) for o, k, t in todo]
        b.run()
        for (o, k, t), h in zip(todo, hs):
            key = ("f:" if k == "def" else "d:") + o
            _FN[(o, k, t)] = b[h][key] is not None and b[h][key] == ref[key]
    return [_FN[x] for x in items]


class IdArm(MF.Writer):
    name = "id"

    def encode(self, ex):
        return torch.tensor([MF.SYM.index(f"{k}:{o}") for o, k, _ in ex])

    def logp(self, c, y_in):
        return F.log_softmax(self(c, y_in), -1)


class IntentArm(nn.Module):
    name = "intent"

    def __init__(self, d):
        super().__init__()
        self.byte = nn.Embedding(len(IV) + 1, d, padding_idx=0)
        self.enc = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.ch = nn.Embedding(len(CH) + 2, d)
        self.cell = nn.GRUCell(2 * d, d)
        self.q = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(2 * d, len(CH) + 1)
        self.gen = nn.Linear(2 * d, 1)
        V = len(CH) + 1                                          # copy target id; V = dump (pad / byte not in CH)
        self.register_buffer("copy_id", torch.tensor([V] + [C2I.get(c, V) for c in IV]), persistent=False)

    def encode(self, ex):
        xs = [[I2I[c] for c in intent(o, k, p)] for o, k, p in ex]
        L = max(map(len, xs))
        return torch.tensor([x + [0] * (L - len(x)) for x in xs])

    def _start(self, x):
        m = x > 0
        pk = nn.utils.rnn.pack_padded_sequence(self.byte(x), m.sum(1), batch_first=True, enforce_sorted=False)
        H = nn.utils.rnn.pad_packed_sequence(self.enc(pk)[0], batch_first=True, total_length=x.shape[1])[0]
        h = (H * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        return H, m, self.copy_id[x], h, h

    def _step(self, H, m, cid, prev, h, ctx):
        h = self.cell(torch.cat([self.ch(prev), ctx], 1), h)
        a = (torch.einsum("bld,bd->bl", H, self.q(h)) / math.sqrt(H.shape[2])).masked_fill(~m, -1e9).softmax(-1)
        ctx = torch.einsum("bl,bld->bd", a, H)
        hc = torch.cat([h, ctx], 1)
        g = torch.sigmoid(self.gen(hc))
        V = self.out.out_features
        cp = torch.zeros(h.shape[0], V + 1).scatter_add(1, cid, a)[:, :V]
        return h, ctx, torch.log(g * self.out(hc).softmax(-1) + (1 - g) * cp + 1e-9)

    def logp(self, x, y_in):
        H, m, cid, h, ctx = self._start(x)
        outs = []
        for t in range(y_in.shape[1]):
            h, ctx, lp = self._step(H, m, cid, y_in[:, t], h, ctx)
            outs.append(lp)
        return torch.stack(outs, 1)

    @torch.no_grad()
    def write(self, x, max_len=MAX_LEN):
        H, m, cid, h, ctx = self._start(x)
        prev, out = torch.full((x.shape[0],), START), []
        for _ in range(max_len):
            h, ctx, lp = self._step(H, m, cid, prev, h, ctx)
            prev = lp.argmax(-1)
            out.append(prev)
        res = []
        for row in torch.stack(out, 1).tolist():
            row = row[:row.index(END)] if END in row else row
            res.append("".join(CH[i] for i in row))
        return res


def make(arm, d):
    return IdArm(d) if arm == "id" else IntentArm(d)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def train_step(net, opt, ex):
    ys = [[C2I[c] for c in MF.block_text(f"{k}:{o}")] + [END] for o, k, _ in ex]
    T = max(map(len, ys))
    y = torch.tensor([v + [-100] * (T - len(v)) for v in ys])
    y_in = torch.cat([torch.full((len(ex), 1), START), y[:, :-1].clamp(min=0)], 1)
    loss = F.nll_loss(net.logp(net.encode(ex), y_in).transpose(1, 2), y, ignore_index=-100)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss.item()


OLD_POOL = [(o, k, p) for o in TRAIN_OPS for k in KINDS for p in range(N_PARA) if p != TEST_PARA]


def write(net, ex):
    return net.write(net.encode(ex), max_len=MAX_LEN)


def eval_ops(net, ops, p, keep_texts=False):
    ex = [(o, k, p) for o in ops for k in KINDS]
    texts = write(net, ex)
    fn = grade([(o, k, t) for (o, k, _), t in zip(ex, texts)])
    per, n_ex = {}, 0
    for (o, k, _), t, f in zip(ex, texts, fn):
        ok = t == MF.block_text(f"{k}:{o}")
        n_ex += ok
        per.setdefault(o, {})[k] = {"exact": ok, "func": f, **({"text": t} if keep_texts or not ok else {})}
    return {"exact": round(n_ex / len(ex), 4), "func_block": round(sum(fn) / len(ex), 4),
            "op_pass": round(sum(per[o]["def"]["func"] and per[o]["disp"]["func"] for o in ops) / len(ops), 4),
            "per_op": per}


def phase_a(arm, d, seed, steps, batch=64):
    torch.manual_seed(seed)
    net = make(arm, d)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    r, t0, loss = random.Random(seed), time.perf_counter(), None
    for s in range(steps):
        MF.cosine_lr(opt, 3e-3, s, steps)
        loss = train_step(net, opt, [OLD_POOL[r.randrange(len(OLD_POOL))] for _ in range(batch)])
    wall = time.perf_counter() - t0
    tr = write(net, OLD_POOL)
    res = {"train_s": round(wall, 1), "loss": round(loss, 5) if loss is not None else None,
           "train_para_exact": round(sum(t == MF.block_text(f"{k}:{o}") for (o, k, _), t in zip(OLD_POOL, tr))
                                     / len(OLD_POOL), 4),
           "seen": eval_ops(net, TRAIN_OPS, TEST_PARA), "held": eval_ops(net, HELD, TEST_PARA, keep_texts=True)}
    return net, res


def retention(net, base):
    e = eval_ops(net, TRAIN_OPS, TEST_PARA)
    return {"exact": e["exact"], "op_pass": e["op_pass"], "d_exact": round(e["exact"] - base["exact"], 4),
            "d_op_pass": round(e["op_pass"] - base["op_pass"], 4),
            "broken": {o: v for o, v in e["per_op"].items() if not (v["def"]["exact"] and v["disp"]["exact"])}}


def phase_b(net0, op, seed, cap, lr, base):
    net = copy.deepcopy(net0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    r = random.Random(1000 * seed + MF.OPS.index(op))              # same stream for every arm
    new = [(op, k, p) for k in KINDS for p in range(N_PARA) if p != TEST_PARA]
    test = [(op, k, TEST_PARA) for k in KINDS]
    t0, train_s, s, n_new, mile = time.perf_counter(), 0.0, 0, 0, {}

    def check():
        texts = write(net, test)
        return all(grade([(o, k, t) for (o, k, _), t in zip(test, texts)])), texts
    def step():
        nonlocal train_s
        for gp in opt.param_groups:
            gp["lr"] = lr * min(1.0, (s + 1) / B_WARMUP)
        ex = [new[r.randrange(len(new))] for _ in range(MIX_NEW)] + [OLD_POOL[r.randrange(len(OLD_POOL))]
                                                                     for _ in range(MIX_OLD)]
        t1 = time.perf_counter()
        train_step(net, opt, ex)
        train_s += time.perf_counter() - t1
    ok, texts = check()
    while not ok and s < cap:
        step()
        s, n_new = s + 1, n_new + MIX_NEW
        ok, texts = check()
        for N in MILESTONES:
            if n_new >= N and N not in mile and not ok:
                mile[N] = {"step": s, "examples": n_new, "retention": retention(net, base)}
    wall = time.perf_counter() - t0
    res = {"passed": ok, "steps": s, "examples": n_new, "wall_s": round(wall, 2), "train_s": round(train_s, 2),
           "steps_to_pass": s if ok else None, "examples_to_pass": n_new if ok else None,
           "exact_at_stop": [t == MF.block_text(f"{k}:{o}") for (o, k, _), t in zip(test, texts)],
           "texts_at_stop": texts, "retention_at_stop": retention(net, base),
           "retention_at_N_before_stop": mile}
    if ok:                                       # a pass that flickers is not learned: same stream, B_HOLD more steps
        for _ in range(B_HOLD):
            step()
            s += 1
        res["holds_after"] = check()[0]
        res["retention_after_hold"] = retention(net, base)
    return res


def pick_d_intent(d_id):
    target = n_params(make("id", d_id))
    d = min(range(32, 65, 2), key=lambda d: abs(n_params(make("intent", d)) - target))
    ratio = n_params(make("intent", d)) / target
    assert abs(ratio - 1) <= 0.10, (d, ratio)
    return d


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(runs, arms):
    S = {}
    for arm in arms:
        A = [r[arm]["A"] for r in runs]
        B = [(r[arm]["B"][o]) for r in runs for o in HELD if o in r[arm]["B"]]
        S[arm] = {"A_seen_exact": mean([a["seen"]["exact"] for a in A]),
                  "A_seen_op_pass": mean([a["seen"]["op_pass"] for a in A]),
                  "A_train_para_exact": mean([a["train_para_exact"] for a in A]),
                  "A_held_exact": mean([a["held"]["exact"] for a in A]),
                  "A_held_func_block": mean([a["held"]["func_block"] for a in A]),
                  "A_held_op_pass": mean([a["held"]["op_pass"] for a in A]),
                  "B_pass_rate": mean([b["passed"] for b in B]),
                  "B_pass_and_hold_rate": mean([b["passed"] and b.get("holds_after", False) for b in B]),
                  "B_pass_within_N": {N: mean([b["passed"] and b["examples"] <= N for b in B]) for N in MILESTONES},
                  "B_examples_to_pass_median": (lambda v: sorted(v)[len(v) // 2] if v else None)(
                      [b["examples_to_pass"] for b in B if b["passed"]]),
                  "B_by_op": {o: {k: [r[arm]["B"][o].get(k) for r in runs if o in r[arm]["B"]]
                                  for k in ("passed", "holds_after", "steps_to_pass", "examples_to_pass", "wall_s")}
                              | {"retention_exact_at_stop": [r[arm]["B"][o]["retention_at_stop"]["exact"]
                                                             for r in runs if o in r[arm]["B"]],
                                 "retention_op_pass_at_stop": [r[arm]["B"][o]["retention_at_stop"]["op_pass"]
                                                               for r in runs if o in r[arm]["B"]]}
                              for o in HELD},
                  "B_retention_exact_at_stop": mean([b["retention_at_stop"]["exact"] for b in B]),
                  "B_retention_op_pass_at_stop": mean([b["retention_at_stop"]["op_pass"] for b in B])}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--b-steps", type=int, default=300)
    ap.add_argument("--b-lr", type=float, default=1e-3)
    ap.add_argument("--d-id", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--arms", default="id,intent")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = os.path.realpath(a.out)
    assert out == OUT_ROOT or out.startswith(OUT_ROOT + "/"), f"--out must be under {OUT_ROOT}"
    torch.set_num_threads(a.threads)
    assert torch.cuda.device_count() == 0, "CPU only: a GPU is visible (set HIP_VISIBLE_DEVICES=)"
    if a.smoke:
        a.seeds, a.steps, a.b_steps = 1, min(a.steps, 150), min(a.b_steps, 3)
    arms = a.arms.split(",")
    assert set(arms) <= {"id", "intent"}
    os.makedirs(out, exist_ok=True)
    t_all = time.perf_counter()
    cue = check_intents()
    assert max(len(MF.block_text(s)) for s in MF.SYM[3:]) < MAX_LEN
    ref = E2E.ref_all()
    gold_ok = grade([(o, k, MF.block_text(f"{k}:{o}")) for o in MF.OPS for k in KINDS])
    assert all(gold_ok), "functional grader rejects the gold texts"
    d = {"id": a.d_id, "intent": pick_d_intent(a.d_id)}
    cfg = {"arms": arms, "d": d, "params": {k: n_params(make(k, d[k])) for k in ("id", "intent")},
           "seeds": a.seeds, "steps": a.steps, "batch": 64, "lr": "cosine 3e-3, warmup 50, floor 0.1x, AdamW wd 0.01",
           "b_steps_cap": a.b_steps, "b_lr": a.b_lr, "b_warmup": B_WARMUP, "b_hold": B_HOLD, "b_batch": MIX_NEW + MIX_OLD,
           "mix_new_old": f"{MIX_NEW}:{MIX_OLD} (1:3, 25% new)", "milestones_N": MILESTONES, "held": HELD,
           "train_ops": TRAIN_OPS, "test_paraphrase": TEST_PARA, "n_cases": len(MF.CASES), "max_len": MAX_LEN,
           "threads": a.threads, "smoke": a.smoke, "torch": torch.__version__, "intent_bytes": len(IV),
           "intents": {o: [intent(o, "def", p) for p in range(N_PARA)] for o in MF.OPS}, "cue_audit": cue,
           "gold_ref_keys": len(ref)}
    print(json.dumps({k: v for k, v in cfg.items() if k not in ("intents", "cue_audit")}), flush=True)
    runs = []
    for seed in range(a.seeds):
        row = {"seed": seed}
        for arm in arms:
            net, A = phase_a(arm, d[arm], seed, a.steps)
            print(f"seed {seed} {arm} A {A['train_s']}s loss {A['loss']} seen exact {A['seen']['exact']} "
                  f"op_pass {A['seen']['op_pass']} train_para {A['train_para_exact']} | held exact "
                  f"{A['held']['exact']} op_pass {A['held']['op_pass']}", flush=True)
            B = {}
            for o in HELD:
                B[o] = phase_b(net, o, seed, a.b_steps, a.b_lr, A["seen"])
                b = B[o]
                print(f"seed {seed} {arm} B {o}: passed {b['passed']} steps {b['steps']} N {b['examples']} "
                      f"{b['wall_s']}s retention exact {b['retention_at_stop']['exact']} "
                      f"op_pass {b['retention_at_stop']['op_pass']}", flush=True)
            row[arm] = {"A": A, "B": B}
        runs.append(row)
    S = summarize(runs, arms)
    pc = [r["id"]["A"]["seen"]["exact"] for r in runs] if "id" in arms else []
    res = {"config": cfg, "summary": S, "positive_control": {"id_seen_exact": pc, "pass": bool(pc) and min(pc) >= 0.99},
           "runs": runs, "wall_s": round(time.perf_counter() - t_all, 1)}
    assert not torch.cuda.is_initialized()
    print(json.dumps({"summary": {k: {m: v for m, v in s.items() if m != "B_by_op"} for k, s in S.items()},
                      "positive_control": res["positive_control"], "wall_s": res["wall_s"]}), flush=True)
    tag = ("smoke" if a.smoke else "full") + "_" + "+".join(arms)
    path = f"{out}/learn_on_demand_{tag}.json"
    json.dump(res, open(path, "w"), indent=1)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
