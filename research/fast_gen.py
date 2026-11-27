"""Geração com cache KV — o lever que destrava medição em massa.

Hoje a geração recomputa os 512 bytes de contexto a cada byte novo: 41 GFLOP por byte,
837 s para 131 KB. Com cache, o passo incremental atende sobre K,V já calculados e custa
~1 posição em vez de 512.

Detalhe que complica: o `ByteGPT` usa **janela deslizante** (`ctx[:, -512:]`), então a cada
passo TODAS as posições mudam de índice posicional — o que invalida o cache. Solução aqui:
**janela com reinício** (chunked). Gera até encher a janela usando cache puro; ao encher,
mantém os últimos `keep` bytes, refaz o prefill deles e segue. Custo amortizado:

    1 posição/passo (incremental) + keep/keep = ~2 posições/passo   vs   512 hoje

≈ 250× mais barato, com um prefill a cada `ctx-keep` passos.

⚠️ NÃO é bit-idêntico à geração deslizante: ali o modelo sempre vê 512 bytes de contexto;
aqui, logo após um reinício, vê `keep`. É a mesma aproximação que qualquer geração com
janela; o `--validate` mede o desvio DENTRO da primeira janela (onde tem que ser idêntico).

Uso:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python -u research/fast_gen.py --validate
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery_knowing import ByteLM  # noqa: E402


def _block_cached(blk, x, kc, vc, causal: bool):
    """Um Block com cache. Espelha Block.forward, sem dropout (eval)."""
    B, L, D = x.shape
    h = blk.ln1(x)
    q, k, v = blk.qkv(h).view(B, L, 3, blk.n_heads, D // blk.n_heads).permute(2, 0, 3, 1, 4)
    if kc is not None:
        k = torch.cat([kc, k], dim=2)
        v = torch.cat([vc, v], dim=2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    x = x + blk.proj(a.transpose(1, 2).reshape(B, L, D))
    return x + blk.mlp(blk.ln2(x)), k, v


class CachedGen:
    """Gerador com cache KV e janela por reinício."""

    def __init__(self, m: ByteLM, keep_frac: float = 0.5):
        self.m = m
        self.net = m.model
        self.ctx = m.ctx
        self.keep = max(1, int(self.ctx * keep_frac))
        self.reset()

    def reset(self):
        self.kc = [None] * len(self.net.blocks)
        self.vc = [None] * len(self.net.blocks)
        self.pos = 0
        self.hist = None          # (B, T) bytes já emitidos na janela atual

    @torch.no_grad()
    def _forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, L). Consome a partir de self.pos, atualiza cache, devolve logits finais."""
        B, L = ids.shape
        p = torch.arange(self.pos, self.pos + L, device=ids.device)
        h = self.net.tok(ids) + self.net.pos(p)[None]
        causal = L > 1
        for i, blk in enumerate(self.net.blocks):
            h, k, v = _block_cached(blk, h, self.kc[i], self.vc[i], causal)
            self.kc[i], self.vc[i] = k, v
        self.pos += L
        return self.net.head(self.net.lnf(h))[:, -1]

    @torch.no_grad()
    def generate(self, prompt: bytes, n_seq: int, n_bytes: int, temp: float = 1.0,
                 greedy: bool = False, log_every: int = 0) -> torch.Tensor:
        dev = self.m.device
        self.reset()
        ids = torch.tensor([list(prompt)], dtype=torch.long, device=dev).repeat(n_seq, 1)
        self.hist = ids.clone()
        logits = self._forward(ids)
        out = torch.zeros(n_seq, n_bytes, dtype=torch.uint8, device=dev)
        t0 = time.time()

        for i in range(n_bytes):
            nxt = (logits.argmax(-1) if greedy else
                   torch.multinomial(torch.softmax(logits.float() / temp, -1), 1).squeeze(-1))
            out[:, i] = nxt.to(torch.uint8)
            self.hist = torch.cat([self.hist, nxt[:, None]], 1)

            if self.pos >= self.ctx:                       # janela cheia -> reinicia
                tail = self.hist[:, -self.keep:]
                self.reset()
                self.hist = tail
                logits = self._forward(tail)
            else:
                logits = self._forward(nxt[:, None])

            if log_every and (i + 1) % log_every == 0:
                el = time.time() - t0
                print(f"    {i+1}/{n_bytes} | {el:.0f}s | eta {el/(i+1)*(n_bytes-i-1):.0f}s",
                      flush=True)
        return out


@torch.no_grad()
def validate(m: ByteLM, n: int = 120):
    """Dentro da PRIMEIRA janela o cache tem que dar exatamente o mesmo que o forward cheio."""
    dev = m.device
    prompt = "O município de ".encode("utf-8")
    g = CachedGen(m)
    g.reset()
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=dev)
    lc = g._forward(ids)
    lf = m.model(ids)[:, -1]
    d0 = float((lc - lf).abs().max())

    seq = list(prompt)
    maxd = d0
    for _ in range(n):
        nb = int(lc.argmax(-1))
        seq.append(nb)
        lc = g._forward(torch.tensor([[nb]], device=dev))
        lf = m.model(torch.tensor([seq], device=dev))[:, -1]
        maxd = max(maxd, float((lc - lf).abs().max()))
    return maxd, bytes(seq[len(prompt):]).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--len", type=int, default=256)
    args = ap.parse_args()

    torch.manual_seed(0)
    m = ByteLM(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"modelo 40M | ctx {m.ctx} | {m.device}\n")

    if args.validate:
        d, txt = validate(m)
        print(f"VALIDAÇÃO (1ª janela, cache vs forward cheio)")
        print(f"  desvio máximo nos logits: {d:.3e}")
        print(f"  {'OK — equivalente' if d < 1e-2 else 'FALHOU — cache diverge'}")
        print(f"  texto: {txt[:70]!r}\n")

    if args.bench:
        print(f"BENCH  {args.seqs} seq × {args.len} bytes")
        g = CachedGen(m)
        t0 = time.time()
        g.generate("O município de ".encode("utf-8"), args.seqs, args.len)
        tc = time.time() - t0

        t0 = time.time()
        ids = torch.tensor([list("O município de ".encode("utf-8"))],
                           dtype=torch.long, device=m.device).repeat(args.seqs, 1)
        with torch.no_grad():
            for _ in range(args.len):
                lo = m.model(ids[:, -m.ctx:])[:, -1].float()
                nx = torch.multinomial(torch.softmax(lo, -1), 1)
                ids = torch.cat([ids, nx], 1)
        tn = time.time() - t0

        tot = args.seqs * args.len
        print(f"  sem cache : {tn:7.1f}s   {tot/tn:9.0f} bytes/s")
        print(f"  com cache : {tc:7.1f}s   {tot/tc:9.0f} bytes/s")
        print(f"  ganho     : {tn/tc:7.2f}×")


if __name__ == "__main__":
    main()
