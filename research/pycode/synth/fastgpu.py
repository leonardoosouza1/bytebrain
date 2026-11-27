"""Ledger #61 (Leonardo, verbatim): "vale a pena rever o que foi feito na gpu para desfazer e fazer corretamente, pois
acho que vc capou tanto a gpu que ficou fraca, por isso demora tanto" / "então vc já achou o problema e não resolve? no
saci trader a gente fez kernels de gpu e rodava em 99% da placa a 200w, então vc pode avaliar e fazer o mesmo...".

Stacked-ensemble trainer for liquid13 (cells gru, cfc). S seeds x A learning rates of ONE cell type train as ONE
batched model in one process; every member is mathematically an independent liquid13 `run`:
  init    member j = torch.manual_seed(seed_j); liquid13.Planner(arm, size) (the exact constructor call of
          liquid13.train), its parameters copied into row j of one flat [M, P] leaf (no re-init).
  data    member j draws its batches with random.Random(seed_j + 100), 48 x randrange per step, in liquid13's order.
          Batches are gathered on the device from the train set encoded once; the original per-batch padding is
          reproduced exactly: bytes beyond the member's batch length are ZERO for both convs (= conv zero padding in
          the original), decoder steps beyond its batch length have target <pad> (ignored by the loss).
  loss    per-member mean CE (ignore <pad>), summed over members: parameters are disjoint, so each member's
          gradient is its own loss's gradient.
  clip    per-member global grad-norm clip 1.0 (torch clip_grad_norm_ formula: g * min(1, 1 / (||g|| + 1e-6))).
  AdamW   per-member lr (warmup 50 + cosine to 10%, liquid13.train), betas .9/.999, eps 1e-8, wd .01 on every
          parameter, torch's single-tensor update order; per-member scalars computed in double on the host, as torch.
  eval    unchanged liquid13 code (evaluate, saturation, e2e, boundaries) on each member unstacked into a real
          liquid13.Planner; greedy decoding of the eval splits is done once for all members by the stacked model and
          served to liquid13's graders through a per-member cache (--eval stacked, default) or by the member net
          itself (--eval single).
Where the speed comes from (FASTGPU.md has the arithmetic): (1) M members per kernel launch instead of 1 (the
liquid13 step is ~500 tiny launches, launch/Python-bound); (2) --mode graph: the whole train step (forward,
backward, clip, AdamW) captured once as a HIP/CUDA graph and replayed (no Python, no autograd bookkeeping per step);
(3) no per-step loss.item() sync; (4) convs as im2col + bmm (no MIOpen call: graph-capturable); (5) cfc: f|g|h in one
GEMM + the fused Triton mix (fastgpu_kernels.py, from saci-trader fused_cfc.py) with --cfc-kernel triton.

Usage (synth/ dir; GPU hidden for CPU work: HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=):
  fastgpu.py run --world synth2 --arm gru --seeds 0,1,2,3,4,5,6 --lrs 1e-3,3e-3,1e-2 --out DIR --device cuda
             [--mode eager|graph] [--cfc-kernel torch|triton] [--eval stacked|single] [--steps N] [--no-e2e]
             -> DIR/<world>/<arm>_lr<lr>_s<seed>.json, the same file/fields as liquid13 run (+ "trainer" fields)
  fastgpu.py parity --world synth2 --arms gru,cfc --seeds 0,1 --lrs 3e-3 --steps 200 --device cpu --out FILE.json
             (+ isolation checks a/b/c per arm: isolation_checks, FASTGPU.md section 4 item 8)
  fastgpu.py kerneltest            (run with TRITON_INTERPRET=1 on CPU, or on the GPU)
  fastgpu.py unitsbench --unit addrrk --steps 300 --batch 48 [--bf16] --threads 2 --out FILE.json   (GPU only)
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import blockaddr as BA  # noqa: E402
import fastgpu_kernels as FK  # noqa: E402
import liquid13 as L13  # noqa: E402

BATCH = 48
BETA1, BETA2, EPS, WD = 0.9, 0.999, 1e-8, 0.01


def lr_at(lr, s, steps):
    """liquid13.train schedule, in double exactly as written there."""
    return lr * min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))


def lecun_tanh(x):
    return 1.7159 * torch.tanh(0.666 * x)


class Stacked:
    """M liquid13 Planners (gru or cfc) as one batched model; parameters = rows of one flat [M, P] leaf."""

    def __init__(self, arm, size, members, dev, cfc_kernel="torch"):
        assert arm in ("gru", "cfc"), arm
        self.arm, self.size, self.members, self.dev, self.kernel = arm, size, members, dev, cfc_kernel
        refs = []
        for seed, _ in members:
            torch.manual_seed(seed)                       # == liquid13.train: manual_seed(seed); Planner(arm, size)
            refs.append(L13.Planner(arm, size))
        named = list(refs[0].named_parameters())
        self.names = [n for n, _ in named]
        self.shapes = [tuple(p.shape) for _, p in named]
        self.sizes = [p.numel() for _, p in named]
        assert not list(refs[0].buffers()), "buffers not handled"
        flat = torch.stack([torch.cat([p.detach().reshape(-1) for p in r.parameters()]) for r in refs])
        self.flat = flat.to(dev).requires_grad_()
        self.m = torch.zeros_like(self.flat, requires_grad=False)
        self.v = torch.zeros_like(self.flat, requires_grad=False)
        self.M = len(members)
        self.H = refs[0].cell.hidden_size
        self.V = refs[0].out.out_features

    # ---------------------------------------------------------------------------------------------- parameters
    def params(self):
        M = self.M
        return {n: t.view(M, *s) for n, t, s in zip(self.names, self.flat.split(self.sizes, 1), self.shapes)}

    def member_state(self, j):
        row = self.flat.detach()[j].cpu()
        return {n: t.view(s).clone() for n, t, s in zip(self.names, row.split(self.sizes), self.shapes)}

    def member_net(self, j, dev=None):
        net = L13.Planner(self.arm, self.size)
        net.load_state_dict(self.member_state(j), strict=True)
        return net.to(dev or self.dev)

    # ---------------------------------------------------------------------------------------------- math
    @staticmethod
    def conv(e, W, b):
        """Conv1d(d, d, 5, padding=2) as im2col + bmm. e [M, B, L, d_in], W [M, out, in, 5], b [M, out]."""
        M, B, L, d = e.shape
        win = F.pad(e, (0, 0, 2, 2)).unfold(2, 5, 1)                       # [M, B, L, d, 5] (in-major, k-minor)
        out = torch.baddbmm(b[:, None, :], win.reshape(M, B * L, d * 5), W.reshape(M, W.shape[1], -1).transpose(1, 2))
        return out.view(M, B, L, -1)

    def encode(self, P, x, pv):
        """x [M, B, L] byte ids; pv [M, L] 1. for positions inside the member's own batch length, else 0. (None: all)."""
        M, B, L = x.shape
        E = P["emb.weight"]
        V, d = E.shape[1:]
        off = (torch.arange(M, device=x.device) * V).view(M, 1, 1)
        e = F.embedding(x + off, E.reshape(M * V, d))                       # [M, B, L, d]
        pm = None if pv is None else pv[:, None, :, None]
        if pm is not None:
            e = e * pm
        h = F.gelu(self.conv(e, P["c1.weight"], P["c1.bias"]))
        if pm is not None:
            h = h * pm
        h = h + F.gelu(self.conv(h, P["c2.weight"], P["c2.bias"]))
        m = x > 0
        h = h * m[..., None]
        g = torch.sigmoid(torch.matmul(h, P["gate.weight"].transpose(1, 2)[:, None]) + P["gate.bias"][:, None, None])
        a = (g[..., 0] * m).cumsum(-1)
        return h, a, m

    def weights(self, P):
        """per-forward views/concats used by every decoder step."""
        M = self.M
        Vs, d = P["sym.weight"].shape[1:]
        W = {"s2": (P["log_s"].exp() ** 2).view(M, 1, 1),
             "sym": P["sym.weight"].reshape(M * Vs, d), "offS": (torch.arange(M, device=self.dev) * Vs).view(M, 1),
             "outw": P["out.weight"].transpose(1, 2), "outb": P["out.bias"][:, None, :],
             "advw": P["adv.weight"].transpose(1, 2), "advb": P["adv.bias"][:, None, :]}
        if self.arm == "gru":
            W.update(ihw=P["cell.weight_ih"].transpose(1, 2), ihb=P["cell.bias_ih"][:, None, :],
                     hhw=P["cell.weight_hh"].transpose(1, 2), hhb=P["cell.bias_hh"][:, None, :])
        else:
            W.update(h0w=P["cell.heads.hs.0.weight"].transpose(1, 2), h0b=P["cell.heads.hs.0.bias"][:, None, :],
                     h1w=P["cell.heads.hs.1.weight"].transpose(1, 2), h1b=P["cell.heads.hs.1.bias"][:, None, :],
                     fghw=torch.cat([P["cell.f.weight"], P["cell.g_.weight"] if "cell.g_.weight" in P else P["cell.g.weight"],
                                     P["cell.h.weight"]], 1).transpose(1, 2),
                     fghb=torch.cat([P["cell.f.bias"], P["cell.g_.bias"] if "cell.g_.bias" in P else P["cell.g.bias"],
                                     P["cell.h.bias"]], 1)[:, None, :])
        return W

    def step(self, W, h, a, m, c, prev, st):
        w = -(a - c[..., None]) ** 2 / W["s2"]
        w = torch.softmax(w.masked_fill(~m, -1e9), -1)
        r = torch.matmul(w.unsqueeze(-2), h).squeeze(-2)                    # [M, B, d]
        y = F.embedding(prev + W["offS"], W["sym"])                         # [M, B, d]
        if self.arm == "gru":                                               # torch GRUCell math, its op order
            gi = torch.baddbmm(W["ihb"], torch.cat([r, y], -1), W["ihw"])
            gh = torch.baddbmm(W["hhb"], st, W["hhw"])
            ir, iz, in_ = gi.chunk(3, -1)
            hr, hz, hn = gh.chunk(3, -1)
            rg = torch.sigmoid(hr + ir)
            z = torch.sigmoid(hz + iz)
            n = torch.tanh(in_ + hn * rg)
            st = (st - n) * z + n
        else:                                                               # liquid13.CfCCell, f|g|h in one GEMM
            b0 = lecun_tanh(torch.baddbmm(W["h0b"], torch.cat([r, st], -1), W["h0w"]))
            b1 = lecun_tanh(torch.baddbmm(W["h1b"], torch.cat([y, st], -1), W["h1w"]))
            fgh = torch.baddbmm(W["fghb"], torch.cat([b0, b1], -1), W["fghw"])
            st = FK.cfc_mix(fgh, self.H, self.kernel)
        lo = torch.baddbmm(W["outb"], st, W["outw"])
        p = torch.sigmoid(torch.baddbmm(W["advb"], st, W["advw"]))[..., 0]
        return lo, p, st

    def forward(self, P, x, y_in, pv):
        h, a, m = self.encode(P, x, pv)
        W = self.weights(P)
        M, B = x.shape[:2]
        c = torch.zeros(M, B, device=x.device)
        st = torch.zeros(M, B, self.H, device=x.device)
        outs = []
        for t in range(y_in.shape[2]):
            lo, p, st = self.step(W, h, a, m, c, y_in[:, :, t], st)
            outs.append(lo)
            c = c + p
        return torch.stack(outs, 2)                                         # [M, B, T, V]

    @torch.no_grad()
    def greedy(self, x):
        """x [B, L] (one eval chunk, shared by every member) -> [M, B, MAX_OUT] on cpu (liquid13.Planner.greedy)."""
        P = self.params()
        x = x.to(self.dev)[None].expand(self.M, -1, -1)
        h, a, m = self.encode(P, x, None)
        W = self.weights(P)
        M, B = x.shape[:2]
        c = torch.zeros(M, B, device=self.dev)
        st = torch.zeros(M, B, self.H, device=self.dev)
        prev, out = torch.full((M, B), BA.START, device=self.dev), []
        for _ in range(BA.MAX_OUT):
            lo, p, st = self.step(W, h, a, m, c, prev, st)
            prev = lo.argmax(-1)
            out.append(prev)
            c = c + p
        return torch.stack(out, 2).cpu()

    # ---------------------------------------------------------------------------------------------- train step
    # Split in three so cmd_parity's isolation/gradient checks exercise the SAME code the trainer runs.
    def loss_grad(self, x, y_in, y, pv):
        """-> per-member mean CE lm [M], raw (pre-clip) gradient g [M, P] of sum_j lm_j (disjoint rows)."""
        P = self.params()
        lo = self.forward(P, x, y_in, pv)
        M, B, T, V = lo.shape
        ce = F.cross_entropy(lo.reshape(-1, V), y.reshape(-1), ignore_index=0, reduction="none").view(M, -1)
        lm = ce.sum(1) / (y != 0).view(M, -1).sum(1)
        (g,) = torch.autograd.grad(lm.sum(), self.flat)
        return lm, g

    @staticmethod
    def clip_(g):
        """per-member clip_grad_norm_(1.0), in place, no grad."""
        nrm = torch.linalg.vector_norm(g, dim=1)
        g.mul_(torch.clamp(1.0 / (nrm + 1e-6), max=1.0)[:, None])

    def adamw_(self, g, coef):
        """per-member AdamW update, in place, no grad. coef [M, 3] = (1 - lr wd, -lr / bc1, sqrt(bc2))."""
        self.flat.mul_(coef[:, 0:1])                                        # decoupled weight decay
        self.m.lerp_(g, 1 - BETA1)
        self.v.mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
        denom = (self.v.sqrt() / coef[:, 2:3]).add_(EPS)
        self.flat.add_(torch.mul(self.m, coef[:, 1:2]).div_(denom))

    def train_step(self, x, y_in, y, pv, coef):
        """one AdamW step for every member. Returns losses [M]."""
        lm, g = self.loss_grad(x, y_in, y, pv)
        with torch.no_grad():
            self.clip_(g)
            self.adamw_(g, coef)
        return lm.detach()


# -------------------------------------------------------------------------------------------------- data
class Streams:
    """per-member batch indices (liquid13 order), train set encoded once, per-step lengths."""

    def __init__(self, data, nb, tg, members, steps, dev):
        tr = data.sets["train"]
        self.X = nb(tr)                                                     # [N, Lg]
        self.Yin, self.Y = tg(tr)                                           # [N, Tg]
        self.lx = torch.tensor([nb([t]).shape[1] for t in tr])
        self.ly = torch.tensor([tg([t])[1].shape[1] for t in tr])
        idx = torch.empty(steps, len(members), BATCH, dtype=torch.long)
        for j, (seed, _) in enumerate(members):
            r = random.Random(seed + 100)
            idx[:, j] = torch.tensor([[r.randrange(len(tr)) for _ in range(BATCH)] for _ in range(steps)])
        self.idx = idx
        self.Lb = self.lx[idx].max(-1).values                               # [steps, M] member batch lengths
        self.Tb = self.ly[idx].max(-1).values
        coef = torch.empty(steps, len(members), 3, dtype=torch.float64)
        for s in range(steps):
            bc1, bc2 = 1 - BETA1 ** (s + 1), 1 - BETA2 ** (s + 1)
            for j, (_, lr) in enumerate(members):
                l = lr_at(lr, s, steps)
                coef[s, j] = torch.tensor([1 - l * WD, -(l / bc1), bc2 ** 0.5], dtype=torch.float64)
        self.coef = coef.float().to(dev)
        self.Xd, self.Yind, self.Yd = self.X.to(dev), self.Yin.to(dev), self.Y.to(dev)
        self.Lbd, self.idxd = self.Lb.to(dev), idx.to(dev)
        self.arL = torch.arange(self.X.shape[1], device=dev)
        self.tr, self.nb, self.tg = tr, nb, tg

    def batch(self, s, crop=True, idx=None, Lb=None):
        """device batch for step s; crop=True trims to the max length over members (host-known), else global max."""
        idx = self.idxd[s] if idx is None else idx
        Lb = self.Lbd[s] if Lb is None else Lb
        x, yin, y = self.Xd[idx], self.Yind[idx], self.Yd[idx]
        pv = (self.arL[None] < Lb[:, None]).float()
        if crop:
            L, T = int(self.Lb[s].max()), int(self.Tb[s].max())
            x, pv, yin, y = x[..., :L], pv[:, :L], yin[..., :T], y[..., :T]
        return x, yin, y, pv

    def check_step(self, s):
        """the device batch of member j equals liquid13's nb(ts), tg(ts) at step s (cropped to its own lengths)."""
        ok = True
        for j in range(self.idx.shape[1]):
            ts = [self.tr[i] for i in self.idx[s, j].tolist()]
            x0, (yi0, y0) = self.nb(ts), self.tg(ts)
            L, T = x0.shape[1], y0.shape[1]
            ok &= L == int(self.Lb[s, j]) and T == int(self.Tb[s, j])
            ok &= torch.equal(self.X[self.idx[s, j]][:, :L], x0) and torch.equal(self.Yin[self.idx[s, j]][:, :T], yi0) \
                and torch.equal(self.Y[self.idx[s, j]][:, :T], y0)
        return bool(ok)


def train_stacked(S, st, steps, mode="eager", log=None):
    """-> losses [steps, M] (cpu), wall seconds. mode graph = whole step captured as one CUDA/HIP graph."""
    dev = S.dev
    losses = torch.zeros(steps, S.M, device=dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    if mode == "eager":
        for s in range(steps):
            x, yin, y, pv = st.batch(s, crop=True)
            losses[s] = S.train_step(x, yin, y, pv, st.coef[s])
            if log and (s + 1) % 250 == 0:
                log(s + 1, losses)
    else:
        assert dev.type == "cuda", "graph mode needs the GPU"
        I_s = st.idxd[0].clone()
        L_s = st.Lbd[0].clone()
        C_s = st.coef[0].clone()
        out = torch.zeros(S.M, device=dev)

        def fn():
            x, yin, y, pv = st.batch(0, crop=False, idx=I_s, Lb=L_s)
            out.copy_(S.train_step(x, yin, y, pv, C_s))
        backup = [S.flat.detach().clone(), S.m.clone(), S.v.clone()]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):                                              # warmup (state restored below)
                fn()
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            S.flat.copy_(backup[0]), S.m.copy_(backup[1]), S.v.copy_(backup[2])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        sync()
        t0 = time.perf_counter()                                            # capture time excluded, reported apart
        for s in range(steps):
            I_s.copy_(st.idxd[s])
            L_s.copy_(st.Lbd[s])
            C_s.copy_(st.coef[s])
            graph.replay()
            losses[s].copy_(out)
            if log and (s + 1) % 250 == 0:
                log(s + 1, losses)
    sync()
    return losses.cpu(), time.perf_counter() - t0


# -------------------------------------------------------------------------------------------------- eval
def _key(x):
    return (tuple(x.shape), x.cpu().numpy().tobytes())


def greedy_cache(S, world, data, nb):
    """stacked greedy on every chunk liquid13's graders will request (evaluate splits; e2e uses the same chunks)."""
    caches = [{} for _ in range(S.M)]
    for k in L13.NAMES[world]:
        tasks = data.sets[k]
        for i in range(0, len(tasks), 256):
            x = nb(tasks[i:i + 256])
            g = S.greedy(x)
            for j in range(S.M):
                caches[j][_key(x)] = g[j]
    return caches


class cached_greedy:
    """context: net.greedy served from the stacked cache (falls back to the net's own greedy on a miss)."""

    def __init__(self, net, cache):
        self.net, self.cache, self.miss = net, cache, 0

    def __enter__(self):
        orig = type(self.net).greedy.__get__(self.net)

        def g(x):
            v = self.cache.get(_key(x)) if self.cache is not None else None
            if v is None:
                self.miss += 1
                return orig(x)
            return v.clone()
        self.net.greedy = g
        return self

    def __exit__(self, *exc):
        del self.net.greedy


def eval_member(world, net, data, nb, tables, cache):
    with cached_greedy(net, cache) as cg:
        ev = L13.evaluate(world, net, data)
    sat = L13.saturation(world, net, data, nb)                             # needs the real greedy (cell.stat)
    res = {"eval": ev, "sat": sat, "greedy_cache_miss": cg.miss}
    if tables is not None:
        t1 = time.perf_counter()
        with cached_greedy(net, cache):
            res["e2e"] = L13.e2e(net, data, tables)
        res["e2e_pass1_mean"] = {k: round(sum(res["e2e"][w][k]["pass1"] for w in res["e2e"]) / len(res["e2e"]), 4)
                                 for k in L13.E2E_SPLITS}
        res["e2e_wall_s"] = round(time.perf_counter() - t1, 1)
        net.eval()
    return res


def setup(world, arm):
    data, nb, tg = L13.setup_world(world)
    torch.manual_seed(0)
    target = L13.n_params(BA.Net("addr", gate_bias=-4.0))                 # == liquid13.cmd_run
    return data, nb, tg, target, L13.matched(arm, target)


# -------------------------------------------------------------------------------------------------- commands
def cmd_run(a):
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    data, nb, tg, target, size = setup(a.world, a.arm)
    steps = a.steps or L13.WORLDS[a.world]
    out = os.path.join(a.out, a.world)
    os.makedirs(out, exist_ok=True)
    members = [(int(s), float(l)) for l in a.lrs.split(",") for s in a.seeds.split(",")]
    fname = lambda sd, lr: os.path.join(out, f"{a.arm}_lr{lr:g}_s{sd}.json")  # noqa: E731
    members = [m for m in members if a.force or not os.path.exists(fname(*m))]
    if not members:
        print(json.dumps({"skip": "all members exist"}))
        return
    t_all = time.perf_counter()
    tables = L13.writer_tables(a.out, data) if a.world == "synth2" and not a.no_e2e else None
    S = Stacked(a.arm, size, members, dev, a.cfc_kernel)
    st = Streams(data, nb, tg, members, steps, dev)
    assert st.check_step(0), "step-0 batches differ from liquid13's"
    logs = {m: open(fname(*m)[:-5] + ".log", "w") for m in members}

    def log(s, losses):
        lv = losses[s - 100:s].mean(0).tolist()
        for j, m in enumerate(members):
            logs[m].write(json.dumps({"step": s, "loss": round(lv[j], 4)}) + "\n")
            logs[m].flush()
        print(json.dumps({"step": s, "loss_mean_members": round(sum(lv) / len(lv), 4),
                          "wall": round(time.perf_counter() - t_all, 1)}), flush=True)
    losses, tw = train_stacked(S, st, steps, a.mode, log)
    t_ev = time.perf_counter()
    caches = greedy_cache(S, a.world, data, nb) if a.eval == "stacked" else [None] * S.M
    greedy_wall = time.perf_counter() - t_ev
    for j, (seed, lr) in enumerate(members):
        t1 = time.perf_counter()
        net = S.member_net(j)
        net.eval()
        res = {"world": a.world, "arm": a.arm, "seed": seed, "lr": lr, "steps": steps, "size": size,
               "params": L13.n_params(net), "gru_params": target, "device": str(dev), "threads": a.threads,
               "train_wall_s": round(tw / S.M, 2), "final_loss": round(losses[-100:, j].mean().item(), 5),
               "trainer": "fastgpu.stacked", "mode": a.mode, "cfc_kernel": a.cfc_kernel, "eval_greedy": a.eval,
               "stack_members": S.M, "stack_train_wall_s": round(tw, 1), "stack_greedy_wall_s": round(greedy_wall, 1)}
        res.update(eval_member(a.world, net, data, nb, tables, caches[j]))
        res["total_wall_s"] = round(tw / S.M + greedy_wall / S.M + time.perf_counter() - t1, 1)
        res["max_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if dev.type == "cuda" else None
        if a.world == "synth2":
            res["gate_examples"] = [BA.boundaries(net.cpu(), data, t) for t in data.sets["len4"][:3]]
        ev = res["eval"]
        logs[(seed, lr)].write(json.dumps({"result": {k: (v.get("pass1"), v.get("plan_exact", v.get("block_exact")))
                                                      for k, v in ev.items()}, "wall": res["total_wall_s"]}) + "\n")
        logs[(seed, lr)].close()
        json.dump(res, open(fname(seed, lr), "w"), indent=1)
    print(json.dumps({"done": len(members), "train_wall_s": round(tw, 1), "greedy_wall_s": round(greedy_wall, 1),
                      "total_wall_s": round(time.perf_counter() - t_all, 1),
                      "ms_per_step": round(1000 * tw / steps, 2), "ms_per_member_step": round(1000 * tw / steps / S.M, 3),
                      "max_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if dev.type == "cuda" else None}),
          flush=True)


def _ev_flat(ev):
    return {f"{k}/{m}": v[m] for k, v in ev.items() for m in ("pass1", "block_exact") if m in v}


ISO_STEPS, ISO_LR_A, ISO_REL_TOL, GRAD_REL_TOL = 30, 3e-3, 1e-6, 1e-6


def _max_rel(a, b):
    """max |a - b| / max |b| (0 if b == 0 everywhere and a == b)."""
    den = b.abs().max().item()
    num = (a - b).abs().max().item()
    return num / den if den > 0 else (0.0 if num == 0 else float("inf"))


def isolation_checks(arm, size, data, nb, tg, dev, mode="eager", kernel="torch"):
    """Exact checks that a member does not see the rest of the stack (review MAJOR 1). Uses Stacked.loss_grad /
    clip_ / adamw_, i.e. the trainer's own code, so a cross-member clip or a mean over the stack is caught.
      a  member A = (seed 0, lr 3e-3) beside B = (seed 0, lr 0), and in a second run beside B = (seed 0, lr 1e-2):
         after 30 steps A's weights and per-step losses are bit-identical (torch.equal). Same seed for A and B =>
         same batches and same crop length, so only cross-member leakage can change A. On cuda, if not bitwise, a
         fallback max rel diff <= 1e-6 (|a-b|_inf / |b|_inf for weights, elementwise for losses) is accepted and
         recorded as such.
      b  the lr-0 member (run 1) is bit-equal to its init (liquid13 constructor under manual_seed(0)).
      c  step-0 gradient of each member of a 2-member stack (seeds 0, 1) vs a single liquid13-style run on the same
         batch: raw gradient and gradient after clip, rel L2 <= 1e-6 each."""
    res = {"steps": ISO_STEPS, "mode": mode, "cfc_kernel": kernel}
    runs = []
    for lr_b in (0.0, 1e-2):
        members = [(0, ISO_LR_A), (0, lr_b)]
        S = Stacked(arm, size, members, dev, kernel)
        st = Streams(data, nb, tg, members, ISO_STEPS, dev)
        sl, _ = train_stacked(S, st, ISO_STEPS, mode)
        runs.append((S.flat.detach()[0].cpu().clone(), sl[:, 0].clone(), S.flat.detach()[1].cpu().clone()))
    (w0, l0, b0), (w1, l1, _) = runs
    bit = torch.equal(w0, w1) and torch.equal(l0, l1)
    rel_w, rel_l = _max_rel(w1, w0), max(((l1 - l0).abs() / l0.abs()).tolist())
    if bit:
        how, ok = "bitwise", True
    elif dev.type == "cuda" and rel_w <= ISO_REL_TOL and rel_l <= ISO_REL_TOL:
        how, ok = f"fallback_rel<={ISO_REL_TOL:g}", True
    else:
        how, ok = "none", False
    res["a_isolation"] = {"pass": ok, "applied": how, "A_weights_bitequal": torch.equal(w0, w1),
                          "A_losses_bitequal": torch.equal(l0, l1), "A_weights_max_rel": rel_w, "A_losses_max_rel": rel_l,
                          "A_weights_max_abs": (w1 - w0).abs().max().item()}
    torch.manual_seed(0)
    init = torch.cat([p.detach().reshape(-1) for p in L13.Planner(arm, size).parameters()])
    res["b_lr0_frozen"] = {"pass": torch.equal(b0, init), "max_abs": (b0 - init).abs().max().item()}
    members = [(0, ISO_LR_A), (1, 1e-2)]
    S = Stacked(arm, size, members, dev, kernel)
    st = Streams(data, nb, tg, members, 1, dev)
    x, yin, y, pv = st.batch(0)
    _, g = S.loss_grad(x, yin, y, pv)
    g = g.detach()
    gc = g.clone()
    with torch.no_grad():
        S.clip_(gc)
    gr, ok_c = {}, True
    tr = data.sets["train"]
    for j, (seed, _) in enumerate(members):
        torch.manual_seed(seed)                                             # == liquid13.train, its loss and clip
        net = L13.Planner(arm, size).to(dev)
        r = random.Random(seed + 100)
        ts = [tr[r.randrange(len(tr))] for _ in range(BATCH)]
        y_in, yy = tg(ts)
        loss = F.cross_entropy(net(nb(ts), y_in).transpose(1, 2), yy.to(dev), ignore_index=0)
        loss.backward()
        ref = torch.cat([p.grad.reshape(-1) for p in net.parameters()]).detach().clone()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        refc = torch.cat([p.grad.reshape(-1) for p in net.parameters()]).detach()
        rr = ((g[j] - ref).norm() / ref.norm()).item()
        rc = ((gc[j] - refc).norm() / refc.norm()).item()
        gr[f"s{seed}"] = {"rel_l2_raw": rr, "rel_l2_clipped": rc, "ref_norm": ref.norm().item()}
        ok_c &= rr <= GRAD_REL_TOL and rc <= GRAD_REL_TOL
    res["c_grad_step0"] = {"pass": bool(ok_c), "tol": GRAD_REL_TOL, "members": gr}
    res["pass"] = bool(res["a_isolation"]["pass"] and res["b_lr0_frozen"]["pass"] and res["c_grad_step0"]["pass"])
    return res


def print_isolation(arm, iso):
    for k in ("a_isolation", "b_lr0_frozen", "c_grad_step0"):
        v = iso[k]
        extra = {x: y for x, y in v.items() if x != "pass"}
        print(f"ISOLATION {arm} {k} {'PASS' if v['pass'] else 'FAIL'} {json.dumps(extra)}", flush=True)


def cmd_parity(a):
    """stacked members vs liquid13.train single runs with the same seeds/lrs, same device and thread count."""
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rep = {"world": a.world, "steps": a.steps, "device": a.device, "threads": a.threads, "mode": a.mode,
           "cfc_kernel": a.cfc_kernel, "arms": {}}
    for arm in a.arms.split(","):
        data, nb, tg, target, size = setup(a.world, arm)
        members = [(int(s), float(l)) for l in a.lrs.split(",") for s in a.seeds.split(",")]
        S = Stacked(arm, size, members, dev, a.cfc_kernel if arm == "cfc" else "torch")
        init_eq = []
        for j, (seed, _) in enumerate(members):
            torch.manual_seed(seed)
            ref = L13.Planner(arm, size)
            init_eq.append(all(torch.equal(p, q) for p, q in zip(ref.state_dict().values(), S.member_state(j).values())))
        st = Streams(data, nb, tg, members, a.steps, dev)
        batch_eq = [st.check_step(s) for s in (0, 1, a.steps // 2, a.steps - 1)]
        sl, tw = train_stacked(S, st, a.steps, a.mode)
        caches = greedy_cache(S, a.world, data, nb)
        arm_rep = {"init_equal": init_eq, "batches_equal_steps_0_1_mid_last": batch_eq, "stack_wall_s": round(tw, 2),
                   "members": {}}
        for j, (seed, lr) in enumerate(members):
            t0 = time.perf_counter()
            net, rl = L13.train(a.world, arm, size, data, nb, tg, seed, a.steps, lr, dev)
            rwall = time.perf_counter() - t0
            rl = torch.tensor(rl)
            rel = ((sl[:, j] - rl).abs() / rl.abs()).tolist()
            net.eval()
            ev_ref = _ev_flat(L13.evaluate(a.world, net, data))
            mine = S.member_net(j)
            mine.eval()
            ev_single = _ev_flat(L13.evaluate(a.world, mine, data))            # stacked weights, liquid13 greedy
            with cached_greedy(mine, caches[j]):
                ev_stk = _ev_flat(L13.evaluate(a.world, mine, data))           # stacked weights, stacked greedy
            fl_s, fl_r = sl[-100:, j].mean().item(), rl[-100:].mean().item()
            wdiff = max((p.detach().cpu() - q).abs().max().item() for p, q in zip(net.state_dict().values(), S.member_state(j).values()))
            arm_rep["members"][f"s{seed}_lr{lr:g}"] = {
                "ref_wall_s": round(rwall, 2),
                "loss_step0": [sl[0, j].item(), rl[0].item()], "rel_diff_step0": rel[0],
                "max_rel_diff_steps_0_9": max(rel[:10]), "max_rel_diff_all_steps": max(rel),
                "first_step_rel_diff_gt_1e-4": next((i for i, v in enumerate(rel) if v > 1e-4), None),
                "final_loss_stacked": fl_s, "final_loss_ref": fl_r, "final_loss_rel_diff": abs(fl_s - fl_r) / abs(fl_r),
                "max_abs_weight_diff_final": wdiff,
                "eval_ref": ev_ref, "eval_stacked_weights_single_greedy": ev_single,
                "eval_stacked_weights_stacked_greedy": ev_stk,
                "eval_max_abs_diff_vs_ref": max(abs(ev_stk[k] - ev_ref[k]) for k in ev_ref),
                "eval_stacked_greedy_vs_single_greedy_equal": ev_stk == ev_single}
        if a.control_threads:
            seed, lr = members[0]
            torch.set_num_threads(a.control_threads)
            _, c1 = L13.train(a.world, arm, size, data, nb, tg, seed, a.steps, lr, dev)
            torch.set_num_threads(a.threads)
            _, c0 = L13.train(a.world, arm, size, data, nb, tg, seed, a.steps, lr, dev)
            c0, c1 = torch.tensor(c0), torch.tensor(c1)
            rel = ((c1 - c0).abs() / c0.abs()).tolist()
            arm_rep["control_ref_vs_ref"] = {
                "what": f"liquid13.train s{seed} lr{lr:g}: threads {a.control_threads} vs {a.threads} (same code, "
                        "only float reduction order differs)" if a.device == "cpu" else "liquid13.train run twice",
                "rel_diff_step0": rel[0], "max_rel_diff_steps_0_9": max(rel[:10]), "max_rel_diff_all_steps": max(rel),
                "final_loss_rel_diff": abs(c1[-100:].mean().item() - c0[-100:].mean().item()) / c0[-100:].mean().item()}
        arm_rep["isolation"] = isolation_checks(arm, size, data, nb, tg, dev, a.mode,
                                                a.cfc_kernel if arm == "cfc" else "torch")
        print_isolation(arm, arm_rep["isolation"])
        rep["arms"][arm] = arm_rep
        print(json.dumps({arm: {k: v for k, v in arm_rep.items() if k not in ("members", "isolation")}}), flush=True)
        for k, v in arm_rep["members"].items():
            print(arm, k, json.dumps({x: y for x, y in v.items() if not x.startswith("eval_") or x.endswith(("diff_vs_ref", "equal"))}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)


def cmd_kerneltest(a):
    """fused cfc mix vs the torch op sequence: forward and all three input gradients."""
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    g = torch.Generator().manual_seed(0)
    res = {}
    for shape in [(3, 48, 128), (21, 48, 128), (1, 5, 7)]:
        H = shape[-1]
        x = (torch.randn(*shape[:-1], 3 * H, generator=g) * 3).to(dev)
        do = torch.randn(*shape, generator=g).to(dev)
        xa = x.clone().requires_grad_()
        ya = FK.cfc_mix_torch(xa, H)
        ya.backward(do)
        xb = x.clone().requires_grad_()
        yb = FK.cfc_mix(xb, H, "triton")
        yb.backward(do)
        res[str(shape)] = {"fwd_max_abs": (ya - yb).abs().max().item(), "bwd_max_abs": (xa.grad - xb.grad).abs().max().item()}
    ok = all(v["fwd_max_abs"] < 1e-5 and v["bwd_max_abs"] < 1e-4 for v in res.values())
    print(json.dumps({"kerneltest": res, "pass": ok}), flush=True)
    sys.exit(0 if ok else 1)


def cmd_unitsbench(a):
    """units.py q12 train loop (read-only import), N steps, train only: batch override + optional bf16 autocast.
    Throughput bench, NOT a recipe change: batch != 48 changes the experiment and needs its own registration."""
    import units as U
    import synth2
    torch.set_num_threads(a.threads)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    split = json.load(open(f"{synth2.D}/splits.json"))
    unit = U.make_unit(a.unit, split)
    shape = dict(U.SHAPE[a.unit])
    shape["batch"] = a.batch
    dev = torch.device(a.device)
    data = U.corpus(unit).to(dev)
    torch.manual_seed(a.seed)
    addr = a.unit.startswith("addr")
    net = (U.AddrGPT(unit.vocab, 256, 4, 4, shape["ctx"], a.unit) if addr else U.UnitGPT(unit.vocab, 256, 4, 4, shape["ctx"])).to(dev)
    adata = U.corpus_addr(a.unit, a.seed).to(dev) if addr else None
    n_nonemb = sum(p.numel() for nm, p in net.named_parameters()
                   if not nm.startswith(("tok.", "head.", "pos.", "a_row.", "a_col.", "a_seg.")))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler(dev.type, enabled=a.fp16)                          # fp16 needs loss scaling
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    losses, t_first = [], None
    sync()
    t0 = time.perf_counter()
    for s in range(1, a.steps + 1):
        for g_ in opt.param_groups:
            g_["lr"] = 3e-4 * min(1.0, s / 300)
        st = torch.randint(0, len(data) - shape["ctx"] - 1, (shape["batch"],), device=dev)
        ix = st[:, None] + torch.arange(shape["ctx"] + 1, device=dev)[None]
        w = data[ix]
        with torch.autocast(dev.type, dtype=torch.float16 if a.fp16 else torch.bfloat16, enabled=a.bf16 or a.fp16):
            out = net(w[:, :-1], adata[ix[:, :-1]]) if addr else net(w[:, :-1])
            loss = F.cross_entropy(out.reshape(-1, unit.vocab).float(), w[:, 1:].reshape(-1))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
        if s == 10:
            sync()
            t_first = time.perf_counter()
    sync()
    wall = time.perf_counter() - t0
    steady = time.perf_counter() - t_first if t_first else wall
    units_per_step = shape["ctx"] * shape["batch"]
    flops_step = (6 * n_nonemb + 6 * 4 * shape["ctx"] * 256) * units_per_step       # units.py flops_with_attn
    res = {"unit": a.unit, "batch": a.batch, "bf16": a.bf16, "fp16": a.fp16, "threads": a.threads, "steps": a.steps, "device": str(dev),
           "wall_s": round(wall, 2), "steady_s_per_step": round(steady / max(1, a.steps - 10), 4),
           "units_per_s": round(units_per_step * (a.steps - 10) / steady, 1),
           "tflops": round(flops_step * (a.steps - 10) / steady / 1e12, 3),
           "loss_first10": round(torch.stack(losses[:10]).mean().item(), 4),
           "loss_last10": round(torch.stack(losses[-10:]).mean().item(), 4),
           "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None}
    print(json.dumps(res), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "parity", "kerneltest", "unitsbench"])
    ap.add_argument("--world", default="synth2", choices=list(L13.WORLDS))
    ap.add_argument("--arm", default="gru", choices=["gru", "cfc"])
    ap.add_argument("--arms", default="gru,cfc")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--lrs", default="3e-3")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mem-frac", type=float, default=0.3)
    ap.add_argument("--mode", default="eager", choices=["eager", "graph"])
    ap.add_argument("--cfc-kernel", default="torch", choices=["torch", "triton"])
    ap.add_argument("--eval", default="stacked", choices=["stacked", "single"])
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--control-threads", type=int, default=0)
    ap.add_argument("--unit", default="addrrk")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "parity" and not a.steps:
        a.steps = 200
    {"run": cmd_run, "parity": cmd_parity, "kerneltest": cmd_kerneltest, "unitsbench": cmd_unitsbench}[a.cmd](a)


if __name__ == "__main__":
    main()
