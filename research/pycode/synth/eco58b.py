"""eco58b: ledger #58 ecosystem loop, FAILED-ADAPT rerun after the own-bug check of eco58 (imports eco58, edits nothing).

HIS IDEA (#58, unchanged): "o ecosistema precisa é fazer tudo junto, aprendo junto, erra e afins" -- every module learns
in the same round from the judges' blame. Belt, judges, RULE, fix gate, sets, seeds 0/5/6, K=4, steps, batch sizes, lr
schedule, eval and the PASS rule are eco58's own functions, imported and called unchanged.

DIAGNOSIS OF THE eco58 NEGATIVE (2026-10-29, from the artefacts in eco58/; numbers re-derivable with the commands in
the eco58b report):
 D1 writer guard. judge_retrain57.Guard57 (judge_retrain57.py:573-596) snapshots only when the set of guard items
    right is a SUPERSET of the block-start set, checked every GUARD_EVERY=25 steps (4 checks per 100-step block), on
    the 50 training-pool chain blocks (J.train_block_ok57, behavioural via bwrap). The ternary d32 writer flips one
    marginal block at every check, so writer_chain kept_step=0 (block discarded) in ECO 6/12, SEP 7/12, N 7/12 blocks
    (state/*/log.json; raw_lost=1 in 33/36 blocks). Every other module moved in 36/36 blocks (understander guard 48/48,
    planners 300/300 and 2170/2170, writer_calc 30/30 -- all at ceiling on their own train data).
    Deeper cause (CPU re-check of the saved nets, no training): the writer's held-out failures are ONLY 2-3 blocks of the
    training pool itself -- cumsum, dedup_adjacent, running_max (the multi-line loop blocks; + keep_lt_2 in B s0).
    0 of 1379 held-out chain block uses are outside the 50-block pool. After 4 blocks the ECO writer has the SAME wrong
    blocks as B in s5/s6 (s0: keep_lt_2 fixed, also in N). So the writer is a FIT problem on blocks it already trains on.
 D2 signal volume. eco58 gives rows 25% of the batch, but rows = success self-labels + fixes, drawn uniformly:
    writer_chain fix rows 1-4 of 36-53 (every success row is a pool block with its gold text = an exact duplicate of
    replay, 47/47), understander 1-8 of 27-150, planner_chain 5-17 of 24-108, calc modules 0 fixes. Expected fix rows
    per optimizer step: writer 16 x 3/44 ~= 1.1 of 64 (1.7%), understander 4 x 1/33 ~= 0.12 of 16, i.e. ~4 fix-row
    exposures in a 30-step understander block. Every writer fix row targets a pool block (9/9) and 6/9 have the gold
    text: the loop found the right blocks but added ~+30% weight to a block already seen ~once per batch.
 D3 budgets. N, ECO, SEP have identical steps per module per block (log "steps") and batch sizes; seed keys equal.
 D4 targets. calc_long ~.50 in every arm is 100% understander on HOLD frames; the pool uses train templates by design,
    so no calc fix can ever exist in the loop (calc fixes 0 in all 12 round files). chain_long writer failures are the
    pool blocks above, which ECO did target (fix rows on running_max, cumsum, dedup_adjacent, keep_lt_2).

CHANGES (each from the diagnosis; pre-registered numbers):
 C1 (D1) writer_chain guard = CountGuard: same 50 training-pool blocks, same behavioural score, checked every 10 steps;
    [amended 2026-10-30 10:39, review MAJOR1] snapshot only when the right-set is a SUPERSET of the block-start set or has MORE
    blocks than the last accepted snapshot (real net gain), and never fewer than the last accepted count; a 1-for-1
    swap is REJECTED (the 10-29 version accepted it: selftest swapped cumsum, block 16, 32 held-out uses, for
    keep_lt_2, block 25). The latest accepted snapshot is kept. Training data only, never held-out/gold. Every check is
    logged (step, count, lost, gained). All other modules keep Guard57/LoraGuard unchanged (they never froze), now with
    a check trace. Same guard for every arm.
 C2 (D2) batch = 50% original / 25% rows / 25% FIX rows, for every module that has fix rows (ROW_MIX=FIX_MIX=0.25).
    ECO: rows = success self-labels, fix = accepted fixes (cumulative, dedup, as eco58). SEP: rows = generator gold,
    fix = the SAME accepted fixes (eco58 sep_rows). A slot group whose source is empty falls back to original data.
    N: 100% original, the same steps and batch sizes. RNG: original-item draws, row draws and fix draws are three
    separate streams consumed identically in every arm, so N's original slots are ECO's original slots.
 C3 everything else identical: eco58 sets.json, U0, judges, RULE, fix gate, steps (understander 30 bs16, chain nets
    100 bs48/64, calc nets 50), lr, K=4, seeds 0/5/6, eval and PASS rule (ECO>SEP and ECO>N on PRIMARY, paired
    bootstrap CI low > 0, same sign 3/3 seeds).
REUSED (phase `reuse`, checked before copy, manifest eco58b/reuse_manifest.json): sets.json, u0/, round-0 belt/gold/
 qwen/final files, eval_B_s*. Round 0 is a function of U0 + base nets + pool[0] only (state_paths(r=0) = u0 + no
 nets.pt) and none of C1-C2 runs before the round-0 train; arm B is U0 + base nets with zero steps. Checks: the 10 code
 files md5 == the md5s logged by the eco58 run that made round 0 (gpuq/done/05_eco58.part1_1027.log); belt r0 ids and
 texts == sets.json pool[0]; mtimes u0 < belt r0 < qwen r0 < final r0 and base/ckpt nets < belt r0; no .incomplete
 final; eval_B newer than sets.json and its item ids == the current held-out + A/B ids. Rounds 1-3, all training, the
 SEP/N arms and the ECO/SEP/N eval are rerun.

PREDICTIONS (written 2026-10-29 14:55, before any eco58b run; PRIMARY pass@1, mean of 3 seeds):
 Q1 writer movement: with C1, ECO writer_chain kept_step > 0 in >= 3 of 4 blocks per seed (eco58: 2/4, 2/4, 0/4).
 Q2 writer fit: at least 1 of the 2-3 failing pool blocks becomes right in >= 2 of 3 ECO seeds (pool behavioural
    count +1 vs B); uncertain -- the d32 ternary net never fitted them in 1500 base steps; 25% fix share = ~5 failing-block
    samples per batch instead of ~1.
 Q3 ECO - N: +0..+6 pp (point +2). Each fixed loop block is ~2.3% of chain block uses (~+3-5 pp on chain_long).
 Q4 ECO - SEP: -3..+3 pp (point 0): SEP receives the SAME fix rows with the SAME share, so the writer/planner benefit
    is shared; ECO's only exclusive rows are success self-labels. PASS needs ECO > SEP: likely FAIL on that leg.
 Q5 calc_long within +-3 pp of eco58 in every arm (no calc fix can exist, D4). A/B within -2 pp of B (P5 of eco58).
 NO VERDICT if, for any ECO seed, writer_chain kept_step > 0 in fewer than 2 of 4 blocks, or the writer received 0
 fix-slot exposures in all blocks (the adaptation did not reach the module it targets). Then report that, not a sign.

AMENDMENT (2026-10-30 10:39, after the independent Opus review, BEFORE any eco58b GPU run; Q2-Q5 and the PASS rule unchanged):
 A1 (MAJOR2) "moved" = the writer's kept pool count > its block-start count, OR kept_gained non-empty
    (eco58b.writer_moved). kept_step > 0 alone no longer counts: an equal-set snapshot sets it with zero gain.
    Q1 is replaced by: ECO writer_chain moved in >= 1 of 4 blocks in >= 2 of 3 seeds (uncertain: needs a real fit of
    cumsum / dedup_adjacent / running_max, see Q2). NO VERDICT is replaced by: for any ECO seed, writer moved in fewer
    than 2 of 4 blocks, or 0 writer fix-slot exposures. Known edge: a writer that fits every failing block in one
    block and then holds them counts 1 moved block and gives NO VERDICT -- reported with writer_kept, not hidden.
 A2 (MAJOR3) DEV-SET DECLARATION: C1/C2 were chosen by reading eco58's held-out writer failures (D1), so the eco58
    held-out sets (PRIMARY = chain_long, chain_short, chainB, calc_long) are partly a DEV set for eco58b. The PASS
    rule stays on PRIMARY, and a FRESH confirmation set chain_long_fresh is reported next to it for every arm:
    generator seed 5890, the same construction as chain_long (5x60 + 6x60 tasks, held frame/connector, chain_req),
    names disjoint from every name in sets.json, golds disjoint from the train side, s5 pairs, A/B and all held sets
    (phase `fresh`, eco58b/fresh.json; eval phase `evalfresh`). Prediction for it: same sign as PRIMARY ECO-N, and
    |ECO-N on fresh - ECO-N on chain_long| <= 4 pp; a PASS on PRIMARY with ECO-N <= 0 on the fresh set is reported
    as "PASS not confirmed".
 A3 (MINOR) the phase `fresh` also re-derives u0, und_replay, pool, sep, held and chainB_src from the eco58 seeds and
    asserts equality with the 10-29 rewritten sets.json (U0 LoRA was trained on 10-27 from the pre-rewrite file).
Usage: eco58b.py <phase> [--out DIR --device cuda|cpu --smoke --seeds 0,5,6 --round r ...]
 phases: reuse fresh selftest p0 belt qwen sonnet train arms eval evalfresh report
"""

import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eco58 as E8  # noqa: E402
import judge_retrain57 as J  # noqa: E402
import bytewriter as BW  # noqa: E402
import student_understander as SU  # noqa: E402
import synth2 as S2  # noqa: E402
from bridge_cpu import blocks_of  # noqa: E402

ROOT = E8.ROOT
OUT = f"{ROOT}/eco58b"
SRC = E8.OUT
ROW_MIX, FIX_MIX = 0.25, 0.25
WRITER_GUARD_EVERY = 10
# md5 of the code that produced eco58 round 0 (gpuq/done/05_eco58.part1_1027.log lines 1-10, run of 10-27 18:32)
PINS = {"eco58.py": "0ae59592197961f85329891a6b2ed230", "judge_retrain57.py": "87cc314cc259a9ac4fb75bcaff285d3b",
        "e2e_pipeline.py": "743dec53b19385f2a49527c5b105f493", "student_understander.py": "a460a19358ff502f421f7bcb637389ad",
        "blockaddr.py": "817c7005fa4414e03f724b9cc6bf4e2c", "bytewriter.py": "bbe271fee55cb4feb0bccc8c932c6fe5",
        "multifn.py": "3f2153b4aeee88f25987617b805776df", "compose.py": "698be0a6c47e125a345232a4bd55ccd4",
        "synth2.py": "5d992713b013638130363d4469fc9b14", "bridge_cpu.py": "d2c4e3fe385621d633c2c40c58a241e8",
        "synth.py": "6c4f00f19454b28d73777e4e779b2e9b"}   # synth.py: imported by synth2, unchanged since 10-26 19:39
HERE = os.path.dirname(os.path.abspath(__file__))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

# ------------------------------------------------------------------ batch composition (C2)


def writer_moved(lg):
    """review fix MAJOR2: a block 'moved' the writer only on a real gain -- kept count > block-start count, or a
    non-empty kept_gained. kept_step > 0 alone is NOT movement (an equal-set snapshot sets it with zero gain)."""
    return lg["train_ok_kept"] > lg["train_ok_base"] or bool(lg["kept_gained"])


def compose(n, rows, fixes, rx, rf):
    """-> {slot: row}. Last nr slots from rows, the nf slots before them from fixes; both RNG streams are ALWAYS
    consumed (same count in every arm), so the original-data slots and draws are paired across arms."""
    nr, nf = round(n * ROW_MIX), round(n * FIX_MIX)
    ur = [rx.random() for _ in range(nr)]
    uf = [rf.random() for _ in range(nf)]
    out = {}
    if rows:
        for j, u in enumerate(ur):
            out[n - nr + j] = rows[int(u * len(rows))]
    if fixes:
        for j, u in enumerate(uf):
            out[n - nr - nf + j] = fixes[int(u * len(fixes))]
    return out


def slot_counts(n, rows, fixes):
    nr, nf = round(n * ROW_MIX) if rows else 0, round(n * FIX_MIX) if fixes else 0
    return [n - nr - nf, nr, nf]

# ------------------------------------------------------------------ guards (C1 + traces)


class CountGuard:
    """writer_chain guard (review fix MAJOR1, no swaps): snapshot only when the right-set v is a SUPERSET of the
    block-start set, or holds MORE blocks than the last accepted snapshot (real net gain); never below the last
    accepted count. A 1-for-1 swap (lose one base block, gain another) is rejected. Training-pool blocks only."""

    def __init__(self, net, score, every):
        self.net, self.score, self.every = net, score, every
        self.base = score()
        self.best, self.step, self.last, self.trace = copy.deepcopy(net.state_dict()), 0, self.base, []

    def check(self, step):
        if step % self.every:
            return
        v = self.score()
        ok = len(v) >= len(self.last) and (v >= self.base or len(v) > len(self.last))
        self.trace.append([step, len(v), sorted(self.base - v), sorted(v - self.base), ok])
        if ok:
            self.best, self.step, self.last = copy.deepcopy(self.net.state_dict()), step, v

    def finish(self, loss):
        raw = self.score()
        self.net.load_state_dict(self.best)
        return {"loss": loss, "guard": f"count/{self.every}", "train_ok_base": len(self.base),
                "train_ok_raw": len(raw), "raw_lost": len(self.base - raw), "train_ok_kept": len(self.last),
                "kept_step": self.step, "kept_lost": sorted(self.base - self.last),
                "kept_gained": sorted(self.last - self.base), "trace": self.trace}


class TraceGuard57(J.Guard57):
    """J.Guard57 with the same decision rule, plus a per-check trace."""

    def __init__(self, net, score):
        super().__init__(net, score)
        self.trace = []

    def check(self, step):
        if step % J.GUARD_EVERY == 0:
            v = self.score()
            ok = v >= self.base
            self.trace.append([step, len(v), sorted(self.base - v)[:8], ok])
            if ok:
                self.best, self.step, self.last = copy.deepcopy(self.net.state_dict()), step, v

    def finish(self, loss):
        return {**super().finish(loss), "guard": "superset/25", "trace": self.trace}


class TraceLoraGuard(E8.LoraGuard):
    def __init__(self, model, score, every):
        super().__init__(model, score, every)
        self.trace = []

    def check(self, step):
        if step % self.every == 0:
            v = self.score()
            ok = v >= self.base
            self.trace.append([step, len(v), sorted(self.base - v)[:8], ok])
            if ok:
                self.best, self.step, self.last = self.snap(), step, v

    def finish(self, loss):
        return {**super().finish(loss), "guard": f"superset/{self.every}", "trace": self.trace}

# ------------------------------------------------------------------ per-module continuation (eco58 copies + C1/C2)


def opt_step(opt, params, loss):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()


def cont_planner_chain(net, train, rows, fixes, seed, steps, lr):
    """J.cont_planner with C2 composition (batch 48, seeds 11/12 + fix stream 13)."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    ro, rx, rf = (random.Random(seed * 1000 + k) for k in (11, 12, 13))
    g = TraceGuard57(net, lambda: J.train_plan_ok57(net, train))
    loss = torch.tensor(0.0)
    for s in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = J.lr_at(lr, s, steps)
        bo = [train[ro.randrange(len(train))] for _ in range(48)]
        names, syms = [S2.name_of(*t) for t in bo], [blocks_of(*t) for t in bo]
        for i, r in compose(48, rows, fixes, rx, rf).items():
            names[i], syms[i] = r["name"], r["syms"]
        y_in, y = J.plan_targets(syms)
        loss = F.cross_entropy(net(J.name_tensor(names), y_in).transpose(1, 2), y, ignore_index=0)
        opt_step(opt, net.parameters(), loss)
        g.check(s + 1)
    return g.finish(round(loss.item(), 5))


def cont_writer_chain(net, pool, rows, fixes, seed, steps, lr):
    """J.cont_writer with C1 guard and C2 composition (batch 64, seeds 21/22 + fix stream 23)."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    ro, rx, rf = (random.Random(seed * 1000 + k) for k in (21, 22, 23))
    g = CountGuard(net, lambda: J.train_block_ok57(net, pool), WRITER_GUARD_EVERY)
    loss = torch.tensor(0.0)
    for s in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = J.lr_at(lr, s, steps)
        bo = [pool[ro.randrange(len(pool))] for _ in range(64)]
        keys, txt = [BW.block_key(*b) for b in bo], [BW.block_text(*b) for b in bo]
        for i, r in compose(64, rows, fixes, rx, rf).items():
            keys[i], txt[i] = (r["op"], r["dig"]), r["text"]
        ys = [[BW.C2I[c] for c in t] + [BW.END] for t in txt]
        T = max(map(len, ys))
        y = torch.tensor([v + [-100] * (T - len(v)) for v in ys])
        y_in = torch.cat([torch.full((64, 1), len(BW.CH) + 1), y[:, :-1].clamp(min=0)], 1)
        lo = net(torch.tensor([k[0] for k in keys]), torch.tensor([k[1] for k in keys]), y_in)
        loss = F.cross_entropy(lo.transpose(1, 2), y, ignore_index=-100)
        opt_step(opt, net.parameters(), loss)
        g.check(s + 1)
    return g.finish(round(loss.item(), 5))


def cont_planner_calc(net, w, train, guard_specs, rows, fixes, seed, steps, lr):
    """eco58.cont_planner_calc with C2 composition (batch 48, seeds 41/42 + fix stream 43)."""
    E8.set_world(w)
    name_fn, plan_fn, sym, _ = E8.CALC[w]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    ro, rx, rf = (random.Random(seed * 1000 + k) for k in (41, 42, 43))
    g = TraceGuard57(net, lambda: E8.calc_plan_ok(net, w, guard_specs))
    E8.set_world(w)
    loss = torch.tensor(0.0)
    for s in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = J.lr_at(lr, s, steps)
        bo = [train[ro.randrange(len(train))] for _ in range(48)]
        names, syms = [name_fn(t) for t in bo], [plan_fn(t) for t in bo]
        for i, r in compose(48, rows, fixes, rx, rf).items():
            names[i], syms[i] = r["name"], r["syms"]
        y_in, y = E8.gen_targets(syms, sym)
        loss = F.cross_entropy(net(J.name_tensor(names), y_in).transpose(1, 2), y, ignore_index=0)
        opt_step(opt, net.parameters(), loss)
        g.check(s + 1)
        E8.set_world(w)
    return g.finish(round(loss.item(), 5))


def cont_writer_calc(net, pool, rows, fixes, seed, steps, lr):
    """eco58.cont_writer_calc with C2 composition (batch 64, seeds 51/52 + fix stream 53)."""
    MF = E8.MF
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    ro, rx, rf = (random.Random(seed * 1000 + k) for k in (51, 52, 53))
    g = TraceGuard57(net, lambda: E8.calc_block_ok(net, pool))
    loss = torch.tensor(0.0)
    for s in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = J.lr_at(lr, s, steps)
        bo = [pool[ro.randrange(len(pool))] for _ in range(64)]
        keys, txt = list(bo), [MF.block_text(b) for b in bo]
        for i, r in compose(64, rows, fixes, rx, rf).items():
            keys[i], txt[i] = r["sym"], r["text"]
        ys = [[MF.CH.index(c) for c in t] + [MF.END] for t in txt]
        T = max(map(len, ys))
        y = torch.tensor([v + [-100] * (T - len(v)) for v in ys])
        y_in = torch.cat([torch.full((64, 1), len(MF.CH) + 1), y[:, :-1].clamp(min=0)], 1)
        loss = F.cross_entropy(net(torch.tensor([MF.SYM.index(k) for k in keys]), y_in).transpose(1, 2), y,
                               ignore_index=-100)
        opt_step(opt, net.parameters(), loss)
        g.check(s + 1)
    return g.finish(round(loss.item(), 5))


def train_understander(model, tok, rows, fixes, replay, guard_items, seed, steps, lr, batch, micro, dev, guard_every):
    """eco58.train_understander with C2 composition (seeds 31/32 + fix stream 33)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ro, rx, rf = (random.Random(seed * 1000 + k) for k in (31, 32, 33))

    def score():
        raws = E8.gen_specs(model, tok, [t for t, _ in guard_items], dev, bs=32, max_new=160)
        return frozenset(i for i, (r, (_, g)) in enumerate(zip(raws, guard_items)) if E8.spec_equal(r, g))
    g = TraceLoraGuard(model, score, guard_every)
    model.train()
    loss = torch.tensor(0.0)
    for s in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = J.lr_at(lr, s, steps)
        bo = [replay[ro.randrange(len(replay))] for _ in range(batch)]
        for i, r in compose(batch, rows, fixes, rx, rf).items():
            bo[i] = (r["text"], r["spec"])
        enc = [SU.encode(tok, t, sp) for t, sp in bo]
        opt.zero_grad()
        tot = 0.0
        for j in range(0, batch, micro):
            ids, lab, am = (x.to(dev) for x in SU.collate(enc[j:j + micro], tok.pad_token_id))
            part = SU.loss_of(model, ids, lab, am) * (len(enc[j:j + micro]) / batch)
            part.backward()
            tot += part.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss = tot
        g.check(s + 1)
    return g.finish(round(float(loss), 5))


BATCH = {"planner_chain": 48, "writer_chain": 64, "planner_dispatch": 48, "planner_expr": 48, "writer_calc": 64}


def train_block_b(a, arm, s, r, rows, orig, seed_key):
    """eco58.train_block with C1/C2: rows split into fix (src == fix) and the rest (success / gold)."""
    d_out = E8.state_dir(a, arm, s, r + 1)
    if os.path.exists(f"{d_out}/log.json"):
        print(f"{arm} s{s} block {r} cached", flush=True)
        return json.load(open(f"{d_out}/log.json"))
    lora_in, nets_in = E8.state_paths(a, arm, s, r)
    os.makedirs(d_out, exist_ok=True)
    st, t0 = E8.steps_of(a), time.time()
    nets = E8.load_nets(s, nets_in, a.device)
    fx = {m: [x for x in rows if x["module"] == m and x["src"] == "fix"] for m in E8.MODS}
    rw = {m: [x for x in rows if x["module"] == m and x["src"] != "fix"] for m in E8.MODS}
    bs = {**BATCH, "understander": a.u_batch}
    slots = {m: slot_counts(bs[m], rw[m], fx[m]) for m in E8.MODS}
    log = {"arm": arm, "seed": s, "block": r, "n_rows": {m: len(rw[m]) + len(fx[m]) for m in E8.MODS},
           "n_fix": {m: len(fx[m]) for m in E8.MODS}, "steps": st, "batch": bs, "slots_orig_rows_fix": slots,
           "fix_exposures": {m: slots[m][2] * st[m] for m in E8.MODS}, "mix": [ROW_MIX, FIX_MIX]}
    E8.set_world("chain")
    log["planner_chain"] = cont_planner_chain(nets["planner_chain"], orig.chain_train, rw["planner_chain"],
                                              fx["planner_chain"], seed_key, st["planner_chain"], a.lr)
    log["writer_chain"] = cont_writer_chain(nets["writer_chain"], orig.chain_pool_w, rw["writer_chain"],
                                            fx["writer_chain"], seed_key, st["writer_chain"], a.lr)
    for w, tr, gd in (("dispatch", orig.disp_train, orig.disp_guard), ("expr", orig.expr_train, orig.expr_guard)):
        m = f"planner_{w}"
        log[m] = cont_planner_calc(nets[m], w, tr, gd, rw[m], fx[m], seed_key, st[m], a.lr)
    log["writer_calc"] = cont_writer_calc(nets["writer_calc"], orig.calc_pool_w, rw["writer_calc"], fx["writer_calc"],
                                          seed_key, st["writer_calc"], a.lr)
    torch.save({k: v.state_dict() for k, v in nets.items()}, f"{d_out}/nets.pt")
    model, tok = E8.load_understander(lora_in, a.device, trainable=True)
    log["understander"] = train_understander(model, tok, rw["understander"], fx["understander"], orig.und_replay,
                                             orig.und_guard, seed_key, st["understander"], a.u_lr, a.u_batch,
                                             a.u_micro, a.device, 2 if a.smoke else 10)
    model.save_pretrained(f"{d_out}/lora")
    log["train_s"] = round(time.time() - t0, 1)
    if a.device == "cuda":
        log["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    del model
    E8.jdump(log, f"{d_out}/log.json")
    if r >= 1:
        prev = E8.state_dir(a, arm, s, r)
        if os.path.isdir(f"{prev}/lora"):
            shutil.rmtree(f"{prev}/lora")
    print(json.dumps({k: v for k, v in log.items() if k not in E8.MODS}), flush=True)
    print(json.dumps({m: {k: log[m][k] for k in ("kept_step", "train_ok_base", "train_ok_kept", "raw_lost")}
                      for m in E8.MODS}), flush=True)
    return log


E8.train_block = train_block_b                         # cmd_train / cmd_arms look it up at call time

# ------------------------------------------------------------------ reuse of eco58 round 0 and arm B (with proof)


def cmd_reuse(a):
    src = f"{SRC}/smoke" if a.smoke else SRC
    man = f"{a.out}/reuse_manifest.json"
    if os.path.exists(man):                               # review MINOR: re-verify every copied file on every call
        chk = json.load(open(man))
        bad = [f for f, h in chk["files"].items() if not os.path.exists(f"{a.out}/{f}") or md5(f"{a.out}/{f}") != h]
        assert not bad, f"reused files changed since the manifest: {bad}"
        print(json.dumps({"reuse": "manifest re-verified", "files_md5_ok": len(chk["files"])}), flush=True)
        return
    chk = {}
    if not a.smoke:                                       # the smoke source was made by an older eco58.py
        chk["code_md5"] = {f: md5(f"{HERE}/{f}") for f in PINS}
        bad = [f for f, h in PINS.items() if chk["code_md5"][f] != h]
        assert not bad, f"code changed since eco58 round 0: {bad}"
    sets = json.load(open(f"{src}/sets.json"))
    mt = (lambda p: os.path.getmtime(p))
    nets_files = [E8.CHAIN_BASE.format(s) for s in a.seeds] + [f"{E8.CKPT}/{x}" for x in
                                                               ("planner_dispatch.pt", "planner_expr.pt", "writer.pt")]
    files = ["sets.json", "u0/log.json"] + [f"u0/lora/{x}" for x in sorted(os.listdir(f"{src}/u0/lora"))]
    for s in a.seeds:
        b, q, fi = f"{src}/belt_s{s}_r0.json", f"{src}/qwen_s{s}_r0.jsonl", f"{src}/final_s{s}_r0.jsonl"
        assert not os.path.exists(fi + ".incomplete"), fi
        recs = json.load(open(b))
        pool0 = sets["pool"][0]
        assert [x["id"].split("_", 2)[2] for x in recs] == [x["id"] for x in pool0], f"belt r0 ids != pool[0] s{s}"
        assert [x["text"] for x in recs] == [x["text"] for x in pool0], f"belt r0 texts != pool[0] s{s}"
        fin = {x["id"] for x in E8.jl(fi)}
        assert {x["id"] for x in recs} <= fin, f"final r0 incomplete s{s}"
        assert mt(f"{src}/u0/log.json") < mt(b) < mt(q) < mt(fi), f"r0 file order s{s}"
        assert all(mt(n) < mt(b) for n in nets_files), "a base/ckpt net is newer than belt r0"
        ev = f"{src}/eval_B_s{s}.json"
        e = json.load(open(ev))
        assert mt(ev) > mt(f"{src}/sets.json"), f"eval_B s{s} older than sets.json"
        want = [q_["id"] + "@" + q_["split"] for k in sets["held"] for q_ in sets["held"][k]]
        assert set(want) <= set(e["raws"]), f"eval_B s{s} items != current held-out"
        assert list(e["eval"]) == list(sets["held"]) + ["A", "B"], f"eval_B s{s} set list"
        files += [os.path.basename(p) for p in (b, q, fi, ev)] + [f"gold_s{s}_r0.json"]
    chk["files"] = {}
    for f in files:
        os.makedirs(os.path.dirname(f"{a.out}/{f}"), exist_ok=True)
        shutil.copy2(f"{src}/{f}", f"{a.out}/{f}")
        h0, h1 = md5(f"{src}/{f}"), md5(f"{a.out}/{f}")
        assert h0 == h1, f
        chk["files"][f] = h0
    chk["source"] = src
    chk["checks"] = ["code md5 == eco58 round-0 run" if not a.smoke else "code md5 skipped (smoke)",
                     "belt r0 ids/texts == sets pool[0]", "mtime u0 < belt r0 < qwen r0 < final r0",
                     "base/ckpt nets older than belt r0", "no .incomplete final r0", "eval_B newer than sets.json",
                     "eval_B items == current held-out + A/B"]
    E8.jdump(chk, man)
    print(json.dumps({"reused": len(files), "source": src}), flush=True)

# ------------------------------------------------------------------ train-side rebuild check + fresh confirmation set


FRESH_SEED = 5890                                         # new generator seed (eco58 uses 5801-5804, 5850-5880)


def rebuild_sets(a):
    """re-derive every generator-made part of eco58 sets.json from its seeds: a verbatim copy of eco58.cmd_build
    (eco58.py:1068-1102) minus the Sonnet chainB rewrite. Returns (sets_view, names, calc_ex, s5_pairs, A, B)."""
    A = json.load(open(E8.REQS["A"]))
    B = json.load(open(E8.REQS["B"]))
    s5_pairs, _ = SU.train_pairs("s5", 1, A)
    known_names = set()
    for v in json.load(open(f"{S2.D}/splits.json")).values():
        known_names |= {S2.name_of(*t) for t in v}
    for v in E8.ChainData().sets.values():
        known_names |= {S2.name_of(*t) for t in v}
    calc_ex = {E8.gkey(q["gold"]) for q in A + B} | {E8.gkey(g) for _, g in s5_pairs}
    sm = a.smoke
    rh = random.Random(E8.HELD_SEED)
    names = set(known_names)
    held = {}
    held["chain_long"] = [E8.chain_req(t, rh, True, "chain_long", f"hl{i:04d}") for i, t in
                          enumerate(E8.gen_chain(rh, [5] * (2 if sm else 60) + [6] * (2 if sm else 60), names))]
    held["chain_short"] = [E8.chain_req(t, rh, True, "chain_short", f"hs{i:04d}") for i, t in
                           enumerate(E8.gen_chain(rh, [2, 3, 4] * (1 if sm else 20), names))]
    braw = [E8.chain_req(t, rh, True, "chainB", f"hb{i:04d}") for i, t in
            enumerate(E8.gen_chain(rh, [3, 4, 5, 6] * (1 if sm else 18), names))]
    kinds = [("dispatch", rh.choice([5, 6, 7])) for _ in range(2 if sm else 30)] + \
            [("expr", rh.choice([5, 6])) for _ in range(2 if sm else 30)]
    held["calc_long"] = E8.gen_calc(rh, kinds, calc_ex, True, "calc_long", "hc")
    ru = random.Random(E8.U0_SEED)
    u0 = [E8.chain_req(t, ru, False, "u0", f"u{i:05d}") for i, t in
          enumerate(E8.gen_chain(ru, [ru.choice([2, 2, 3, 3, 4, 4]) for _ in range(40 if sm else 1500)], names))]
    pool = []
    for r in range(a.rounds):
        rp = random.Random(E8.POOL_SEED + r)
        nch, nca = (4, 2) if sm else (a.pool_chain, a.pool_calc)
        lens, ck = E8.pool_kinds(nch, nca, rp)
        items = [E8.chain_req(t, rp, False, "pool", f"p{r}c{i:03d}") for i, t in enumerate(E8.gen_chain(rp, lens, names))]
        items += E8.gen_calc(rp, ck, calc_ex, False, "pool", f"p{r}x")
        rp.shuffle(items)
        pool.append(items)
    rs = random.Random(E8.SEP_SEED)
    nch, nca = (8, 4) if sm else (a.rounds * a.pool_chain, a.rounds * a.pool_calc)
    lens, ck = E8.pool_kinds(nch, nca, rs)
    sep = [E8.chain_req(t, rs, False, "sep", f"g{i:04d}") for i, t in enumerate(E8.gen_chain(rs, lens, names))]
    sep += E8.gen_calc(rs, ck, calc_ex, False, "sep", "gx")
    rs.shuffle(sep)
    und_replay = [(t, g) for t, g in s5_pairs] + [(q["text"], q["gold"]) for q in u0]
    view = {"held": held, "chainB_src": braw, "u0": u0, "pool": pool, "sep": sep, "und_replay": und_replay}
    return view, names, calc_ex, s5_pairs, A, B


def cmd_fresh(a):
    """(1) review MINOR: u0 + und_replay (and every other generator part) re-derive identically from the seeds and
    equal the rewritten sets.json; (2) review MAJOR3: build chain_long_fresh -- same construction and disjointness as
    chain_long (eco58.py:1080-1081, 1104-1112), new seed, names disjoint from EVERY name already used by sets.json."""
    f = f"{a.out}/fresh.json"
    if os.path.exists(f):
        fr = json.load(open(f))
        assert md5(f"{a.out}/sets.json") == fr["sets_md5"], "sets.json changed after fresh.json was built"
        print(json.dumps({"fresh": "cached", "n": len(fr["items"])}), flush=True)
        return
    sets = json.load(open(f"{a.out}/sets.json"))
    view, names, calc_ex, s5_pairs, A, B = rebuild_sets(a)
    canon = (lambda x: json.dumps(x, sort_keys=True))
    same = {"held." + k: canon(view["held"][k]) == canon(sets["held"][k]) for k in view["held"]}
    for k in ("chainB_src", "u0", "pool", "sep", "und_replay"):
        same[k] = canon(view[k]) == canon(sets[k])
    same["chainB_subset_of_src"] = all({kk: q[kk] for kk in q if kk != "orig_text"} | {"text": q["orig_text"]} in
                                       sets["chainB_src"] for q in sets["held"]["chainB"])
    assert all(same.values()), f"sets.json does not re-derive from its seeds: {same}"
    rf = random.Random(FRESH_SEED)
    n_before = len(names)
    lens = [5] * (2 if a.smoke else 60) + [6] * (2 if a.smoke else 60)
    items = [E8.chain_req(t, rf, True, "chain_long_fresh", f"hf{i:04d}") for i, t in
             enumerate(E8.gen_chain(rf, lens, names))]
    # disjointness (provenance), as eco58 cmd_build: fresh golds vs train side, s5 pairs, A/B, and every held set
    hn = {E8.gkey(q["gold"]) for q in items}
    tr_all = sets["u0"] + [q for p in sets["pool"] for q in p] + sets["sep"]
    held_all = [q for v in sets["held"].values() for q in v] + sets["chainB_src"]
    assert len(hn) == len(items)
    assert not hn & {E8.gkey(q["gold"]) for q in tr_all}, "fresh gold in train side"
    assert not hn & {E8.gkey(g) for _, g in s5_pairs}, "fresh gold in s5 pairs"
    assert not hn & {E8.gkey(q["gold"]) for q in A + B}, "fresh gold in A/B"
    assert not hn & {E8.gkey(q["gold"]) for q in held_all}, "fresh gold in an eco58 held-out set"
    assert all(q["text"].startswith(E8.FRAMES_HELD[0].split("{")[0]) for q in items), "fresh not on the held frame"
    used = {S2.name_of(*q["task"]) for q in tr_all + held_all if q.get("world") == "chain"}
    assert not {S2.name_of(*q["task"]) for q in items} & used
    out = {"seed": FRESH_SEED, "sets_md5": md5(f"{a.out}/sets.json"), "rederive": same,
           "names_excluded": n_before, "items": items,
           "note": "confirmation set; built 2026-10-30 after the eco58 result, never looked at by any eco58b choice"}
    E8.jdump(out, f)
    print(json.dumps({"fresh": len(items), "rederive_all_equal": all(same.values()), "names_excluded": n_before}),
          flush=True)


def cmd_evalfresh(a):
    """every arm x seed on chain_long_fresh: the same nets/LoRA choice, gen_specs, belt and grade as eco58.cmd_eval."""
    E8.setup(a)
    fr = json.load(open(f"{a.out}/fresh.json"))
    assert md5(f"{a.out}/sets.json") == fr["sets_md5"]
    items = fr["items"]
    for arm in a.arms.split(","):
        for s in a.seeds:
            f = f"{a.out}/evalfresh_{arm}_s{s}.json"
            if os.path.exists(f):
                print(f"evalfresh {arm} s{s} cached", flush=True)
                continue
            r = 0 if arm == "B" else a.rounds
            lora, nets_p = E8.state_paths(a, arm, s, r)
            nets = E8.load_nets(s, nets_p, a.device)
            model, tok = E8.load_understander(lora, a.device, merge=True)
            t0 = time.time()
            raws = E8.gen_specs(model, tok, [q["text"] for q in items], a.device)
            del model
            recs = E8.belt(nets, items, raws)
            g = E8.grade(nets, items, raws, recs)
            rt = [x["root"] for x in g if not x["pass"]]
            res = {"arm": arm, "seed": s, "lora": lora, "nets": nets_p, "eval": {"chain_long_fresh": [x["pass"] for x in g]},
                   "roots": {"chain_long_fresh": {z: rt.count(z) for z in sorted(set(map(str, rt)))}},
                   "raws": {q["id"] + "@" + q["split"]: rw for q, rw in zip(items, raws)},
                   "eval_s": round(time.time() - t0, 1)}
            res["eval_mean"] = {"chain_long_fresh": round(sum(res["eval"]["chain_long_fresh"]) / len(items), 4)}
            E8.jdump(res, f)
            print(json.dumps({"arm": arm, "seed": s, "eval_mean": res["eval_mean"], "roots": res["roots"],
                              "s": res["eval_s"]}), flush=True)

# ------------------------------------------------------------------ selftest (CPU, path only, never a verdict)


def cmd_selftest(a):
    """composition counts/pairing and the CountGuard rule on synthetic inputs; tiny CPU writer pass on the real pool."""
    out = {}
    rows, fixes = [{"k": "r"}] * 3, [{"k": "f"}] * 2
    for n in (16, 48, 64):
        rx, rf = random.Random(1), random.Random(2)
        c = compose(n, rows, fixes, rx, rf)
        assert sum(v["k"] == "r" for v in c.values()) == round(n * ROW_MIX)
        assert sum(v["k"] == "f" for v in c.values()) == round(n * FIX_MIX)
        assert min(c) == n - round(n * ROW_MIX) - round(n * FIX_MIX) and max(c) == n - 1
        assert compose(n, [], [], random.Random(1), random.Random(2)) == {}
        assert slot_counts(n, rows, fixes)[0] == n - len(c) and slot_counts(n, [], []) == [n, 0, 0]
        out[f"compose_{n}"] = slot_counts(n, rows, fixes)
    # pairing: after compose, the three streams sit at the same state whatever rows/fixes exist
    s1 = [random.Random(5), random.Random(6)]
    s2 = [random.Random(5), random.Random(6)]
    compose(64, rows, fixes, *s1)
    compose(64, [], [], *s2)
    assert [r.random() for r in s1] == [r.random() for r in s2]
    out["pairing"] = "ok"

    class Fake:                                           # CountGuard decision rule on a scripted score sequence
        def __init__(self):
            self.v = 0

        def state_dict(self):
            return {"v": self.v}

        def load_state_dict(self, d):
            self.v = d["v"]
    def run(scores):                                      # scores[0] = block start, then one score per check
        f = Fake()
        it = iter(list(scores) + [scores[-1]])
        g = CountGuard(f, lambda: next(it), 1)
        for st_ in range(1, len(scores)):
            f.v = st_
            g.check(st_)
        r_ = g.finish(0.0)
        return r_, f.v
    S_ = frozenset
    cases = {   # name: (score sequence, expected kept_step, expected kept count)
        "swap_rejected": ([S_({1, 2, 3}), S_({1, 2, 4})], 0, 3),                      # the MAJOR1 bug: 1-for-1 swap
        "loss_rejected": ([S_({1, 2, 3}), S_({1, 2})], 0, 3),
        "equal_superset": ([S_({1, 2, 3}), S_({1, 2, 3})], 1, 3),                     # accepted, but zero gain
        "superset_gain": ([S_({1, 2, 3}), S_({1, 2, 3, 6})], 1, 4),
        "net_gain_with_loss": ([S_({1, 2, 3}), S_({1, 2}), S_({1, 2, 4}), S_({1, 2, 4, 5}), S_({1, 3})], 3, 4),
        "no_drop_below_last": ([S_({1, 2, 3}), S_({1, 2, 3, 6, 7}), S_({1, 2, 3})], 1, 5),
        "swap_after_gain": ([S_({1, 2, 3}), S_({1, 2, 3, 6}), S_({1, 2, 4, 6})], 1, 4)}
    out["countguard"] = {}
    for name, (sq, ks, kc) in cases.items():
        r_, fv = run(sq)
        assert r_["kept_step"] == ks and r_["train_ok_kept"] == kc and fv == ks, (name, r_)
        out["countguard"][name] = {k: r_[k] for k in ("kept_step", "train_ok_base", "train_ok_kept", "kept_lost",
                                                       "kept_gained")} | {"moved": writer_moved(r_)}
    assert not out["countguard"]["equal_superset"]["moved"] and not out["countguard"]["swap_rejected"]["moved"]
    assert out["countguard"]["net_gain_with_loss"]["moved"] and out["countguard"]["superset_gain"]["moved"]
    # real-pool path: writer_chain s0 base, synthetic fix rows = gold text of the base's wrong pool blocks, 20 steps
    orig_pool = sorted({b for t in E8.ChainData().sets["train"] for b in BW.blocks_of_task(t)})
    nets = E8.load_nets(0, None, "cpu")
    wrong = [orig_pool[i] for i in range(len(orig_pool)) if i not in J.train_block_ok57(nets["writer_chain"], orig_pool)]
    fx = []
    for b in wrong:
        op, dg = BW.block_key(*b)
        fx.append({"module": "writer_chain", "op": op, "dig": dg, "text": BW.block_text(*b), "block": list(b),
                   "src": "fix"})
    t0 = time.time()
    lg = cont_writer_chain(nets["writer_chain"], orig_pool, [], fx, 0, 20, a.lr)
    acc = [t for t in lg["trace"] if t[4]]                 # every accepted check: no loss, or a strict net gain
    assert all(t[1] >= lg["train_ok_base"] and (not t[2] or t[1] > lg["train_ok_base"]) for t in acc), acc
    assert lg["train_ok_kept"] >= lg["train_ok_base"] and (not lg["kept_lost"] or lg["train_ok_kept"] > lg["train_ok_base"])
    out["writer_path"] = {"wrong_base": [b[0] for b in wrong], "trace": lg["trace"], "kept_step": lg["kept_step"],
                          "kept_lost": lg["kept_lost"], "kept_gained": lg["kept_gained"], "moved": writer_moved(lg),
                          "s": round(time.time() - t0, 1), "note": "20 CPU steps: code path only, not a result"}
    E8.jdump(out, f"{a.out}/selftest.json")
    print("SELFTEST OK " + json.dumps(out), flush=True)

# ------------------------------------------------------------------ report (eco58 report + C1/C2 evidence + NO VERDICT)


def cmd_report_b(a):
    E8.cmd_report(a)
    v = json.load(open(f"{a.out}/verdict.json"))
    pool = sorted({b for t in E8.ChainData().sets["train"] for b in BW.blocks_of_task(t)})
    ext = {"writer_moved_blocks": {}, "fix_exposures": {}, "writer_pool_ok_final": {}, "writer_kept": {},
           "writer_trace": {}}
    for arm in ("ECO", "SEP", "N"):
        for s in a.seeds:
            k = f"{arm}_s{s}"
            mv, ex = 0, {}
            for r in range(a.rounds):
                lf = f"{E8.state_dir(a, arm, s, r + 1)}/log.json"
                if not os.path.exists(lf):
                    continue
                lg = json.load(open(lf))
                w = lg["writer_chain"]
                mv += writer_moved(w)                            # MAJOR2: real gain, not kept_step > 0
                for m in E8.MODS:
                    ex[m] = ex.get(m, 0) + lg["fix_exposures"][m]
                ext["writer_kept"][f"{k}_r{r}"] = {"base": w["train_ok_base"], "kept": w["train_ok_kept"],
                                                   "kept_step": w["kept_step"], "kept_lost": w["kept_lost"],
                                                   "kept_gained": w["kept_gained"], "moved": writer_moved(w)}
                ext["writer_trace"][f"{k}_r{r}"] = [[t[0], t[1], t[4]] for t in w["trace"]]
            ext["writer_moved_blocks"][k], ext["fix_exposures"][k] = mv, ex
            p = E8.state_paths(a, arm, s, a.rounds)[1]
            if os.path.exists(p):
                ext["writer_pool_ok_final"][k] = len(J.train_block_ok57(E8.load_nets(s, p, "cpu")["writer_chain"], pool))
    for s in a.seeds:
        ext["writer_pool_ok_final"][f"B_s{s}"] = len(J.train_block_ok57(E8.load_nets(s, None, "cpu")["writer_chain"],
                                                                      pool))
    # MAJOR3: confirmation on the fresh set (PASS rule unchanged; this is reported next to PRIMARY, not gated)
    fres = {arm: {s: json.load(open(f"{a.out}/evalfresh_{arm}_s{s}.json"))["eval"]["chain_long_fresh"] for s in a.seeds
                  if os.path.exists(f"{a.out}/evalfresh_{arm}_s{s}.json")} for arm in ["B"] + E8.ARMS}
    conf = {"means": {arm: round(sum(sum(x) / len(x) for x in by.values()) / len(by), 4) for arm, by in fres.items() if by},
            "diffs": {}}
    full = (lambda x: len(fres.get(x, {})) == len(a.seeds))
    for x, y in (("ECO", "SEP"), ("ECO", "N"), ("SEP", "N"), ("ECO", "B"), ("SEP", "B"), ("N", "B")):
        if full(x) and full(y):
            conf["diffs"][f"{x}-{y}"] = J.boot_diff(fres[x], fres[y])
    ext["confirmation_chain_long_fresh"] = conf
    ext["primary_means"] = {arm: v.get("arms", {}).get(arm, {}).get("PRIMARY") for arm in ["B"] + E8.ARMS}
    ext["dev_note"] = ("eco58 held-out (chain_long/chain_short/chainB/calc_long) chose C1/C2 (D1 read its writer "
                       "failures): PRIMARY is partly a DEV set for eco58b; chain_long_fresh is the untouched check")
    nv = [f"ECO_s{s}" for s in a.seeds if ext["writer_moved_blocks"].get(f"ECO_s{s}", 0) < min(2, a.rounds)
          or ext["fix_exposures"].get(f"ECO_s{s}", {}).get("writer_chain", 0) == 0]
    base = v.get("verdict", {})
    ext["verdict"] = {"rule": "ECO > SEP and ECO > N on PRIMARY, CI low > 0, same sign in every seed (eco58 rule)",
                      "ECO-SEP": base.get("ECO-SEP"), "ECO-N": base.get("ECO-N"),
                      "PASS": base.get("PASS") if not nv else "NO VERDICT: writer made no real gain (kept > base) in "
                      ">= 2 blocks / got no fixes: " + ",".join(nv),
                      "confirmation_fresh_ECO-SEP": conf["diffs"].get("ECO-SEP"),
                      "confirmation_fresh_ECO-N": conf["diffs"].get("ECO-N")}
    v["eco58b"] = ext
    E8.jdump(v, f"{a.out}/verdict.json")
    print(json.dumps({k: ext[k] for k in ("writer_moved_blocks", "fix_exposures", "writer_pool_ok_final",
                                          "primary_means")}), flush=True)
    print("WRITER_KEPT " + json.dumps({k: [x["base"], x["kept"], x["kept_lost"], x["kept_gained"]]
                                       for k, x in ext["writer_kept"].items()}), flush=True)
    print("CONFIRM_FRESH " + json.dumps(conf), flush=True)
    print("VERDICT58B " + json.dumps(ext["verdict"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["reuse", "fresh", "selftest", "p0", "belt", "qwen", "sonnet", "train", "arms",
                                      "eval", "evalfresh", "report"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seeds", default="0,5,6")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--pool-chain", type=int, default=32)
    ap.add_argument("--pool-calc", type=int, default=16)
    ap.add_argument("--arms", default="B,ECO,SEP,N")
    ap.add_argument("--no-model", action="store_true", help="p0: only the cached-raw and chain module controls")
    ap.add_argument("--qwen-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--qwen-batch", type=int, default=8)
    ap.add_argument("--qwen-max-new", type=int, default=400)
    ap.add_argument("--mem-frac", type=float, default=0.8)
    ap.add_argument("--max-sonnet-calls", type=int, default=150)
    ap.add_argument("--batch", type=int, default=6, help="items per Sonnet call")
    ap.add_argument("--net-steps", type=int, default=100)
    ap.add_argument("--u-steps", type=int, default=30)
    ap.add_argument("--u0-steps", type=int, default=150)
    ap.add_argument("--u-batch", type=int, default=16)
    ap.add_argument("--u-micro", type=int, default=4)
    ap.add_argument("--u-lr", type=float, default=5e-5)
    ap.add_argument("--mix", type=float, default=0.25, help="unused by eco58b training (ROW_MIX/FIX_MIX are fixed)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    assert a.mem_frac <= 0.8
    a.seeds = [int(x) for x in a.seeds.split(",")]
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if a.phase == "train" and a.round == 0:
        for s in a.seeds:                                 # round 0 must come from the verified reuse
            assert os.path.exists(f"{a.out}/reuse_manifest.json"), "run `reuse` first"
    {"reuse": cmd_reuse, "selftest": cmd_selftest, "p0": E8.cmd_p0, "belt": E8.cmd_belt, "qwen": E8.cmd_qwen,
     "sonnet": E8.cmd_sonnet, "train": E8.cmd_train, "arms": E8.cmd_arms, "eval": E8.cmd_eval,
     "fresh": cmd_fresh, "evalfresh": cmd_evalfresh, "report": cmd_report_b}[a.phase](a)


if __name__ == "__main__":
    main()
