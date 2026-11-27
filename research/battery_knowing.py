"""Bateria: o ByteBrain sabe que não sabe? E se a gente contar o fato na hora?

Roda sobre o checkpoint REAL (ckpt_best.pt, 40M, dim 640, 8 camadas, ctx 512).
Todas as medidas saem da distribuicao de proximo-byte — sem gabarito externo,
sem vocabulario. Ver [[project_bytebrain_fact_exposure]] para por que os probes
antigos eram injustos.

  B1  PROFUNDIDADE EFETIVA DE CONTEXTO
      D_KL( p(.|prompt inteiro) || p(.|ultimos k bytes) ). O menor k onde a
      divergencia some = ate onde o prompt realmente importa. Se profundidade <<
      len(prompt), o modelo responde a um fragmento generico, nao a pergunta.
      Este e o portao "nao sei" nativo. (No oraculo do corpus a medida era
      circular; aqui, num transformer que ve os 512 bytes, ela e legitima.)

  B2  PROBE JUSTO vs INJUSTO
      Mesma pergunta em fraseado que o corpus USA vs fraseado que inventamos.
      Se o justo acerta e o injusto nao, o problema era o prompt.

  B3  BYTESMODULACAO (ideia do Leonardo)
      O fato e verdadeiro — entao conta pra ele na hora, em vez de retreinar.
      Tres vias, da mais barata a mais invasiva:
        (a) contexto   — o fato como texto antes da pergunta (in-context puro)
        (b) embedding  — o fato injetado via inputs_embeds (soft prompt)
        (c) mistura    — p_final = (1-g)*p_modelo + g*p_fato, com g vindo da
                         PROPRIA incerteza do modelo (alta entropia -> confia no
                         fato; baixa -> confia em si). E neuromodulacao: um sinal
                         externo modula o ganho, sem tocar em peso.
      Mede se o modelo USA o fato e se a modulacao por incerteza acerta a hora.

Uso:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python research/battery_knowing.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import ByteGPT  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from byte_knowing import entropy_bits, kl, knowing_score  # noqa: E402


# --------------------------------------------------------------- o modelo ---

class ByteLM:
    """Adaptador: expoe .next_dist(bytes) -> [256] e permite modulacao."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.cfg, self.step = cfg, ck.get("step")
        self.best_val = ck.get("best_val")
        self.model = ByteGPT(dim=cfg["dim"], n_layers=cfg["layers"],
                             n_heads=cfg["heads"], context=cfg["ctx"])
        sd = ck["model"]
        sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
              for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"  aviso: missing={len(missing)} unexpected={len(unexpected)}")
        self.model.eval().to(device)
        self.device = device
        self.ctx = cfg["ctx"]

    @torch.no_grad()
    def logits(self, ctx: bytes) -> torch.Tensor:
        b = ctx[-self.ctx:]
        x = torch.tensor([list(b)], dtype=torch.long, device=self.device)
        return self.model(x)[0, -1]

    def next_dist(self, ctx: bytes) -> np.ndarray:
        return torch.softmax(self.logits(ctx).float(), -1).cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def generate(self, prompt: str, n: int = 60, temp: float = 0.0,
                 fact_dist=None, gate=None) -> dict:
        """Gera n bytes. Se `fact_dist` for dado, mistura por ganho `gate(p)`."""
        ctx = prompt.encode("utf-8")
        out, ents, gates = bytearray(), [], []
        for _ in range(n):
            p = self.next_dist(ctx)
            h = entropy_bits(p)
            g = 0.0
            if fact_dist is not None and gate is not None:
                g = float(gate(h))
                p = (1 - g) * p + g * fact_dist(ctx)
                p = p / p.sum()
            ents.append(h); gates.append(g)
            nb = int(np.argmax(p)) if temp <= 0 else int(
                np.random.choice(256, p=(p ** (1 / temp)) / (p ** (1 / temp)).sum()))
            out.append(nb); ctx += bytes([nb])
        return dict(texto=bytes(out).decode("utf-8", "replace"),
                    H_media=round(float(np.mean(ents)), 3),
                    H_max=round(float(np.max(ents)), 3),
                    gate_medio=round(float(np.mean(gates)), 3))


# ------------------------------------------------------------ B1 medidas ---

def context_depth(model, prompt: str, tol: float = 0.05) -> dict:
    pb = prompt.encode("utf-8")
    full = model.next_dist(pb)
    depth, curve = len(pb), []
    for k in range(1, len(pb) + 1):
        d = kl(full, model.next_dist(pb[-k:]))
        curve.append(round(d, 4))
        if d < tol and depth == len(pb):
            depth = k
    return dict(bytes=len(pb), profundidade=depth,
                fracao=round(depth / len(pb), 3), kl=curve)


# ------------------------------------------------------------- os probes ---

# (rotulo, prompt INJUSTO (inventado), prompt JUSTO (fraseado do corpus), resposta)
PARES = [
    ("brasil",   "A capital do Brasil é",     "Brasília é a capital federal d", "o Brasil"),
    ("franca",   "A capital da França é",     "Paris é a capital d",            "a França"),
    ("portugal", "A capital de Portugal é",   "Lisboa é a capital d",           "e Portugal"),
    ("italia",   "A capital da Itália é",     "Roma é a capital d",             "a Itália"),
]

# controles: fraseados que o corpus usa muito (o modelo DEVE ir bem)
CONTROLES = [
    "O município de", "Ele nasceu em", "A cidade fica localizada",
    "Segundo o censo de",
]

FATOS = {
    "brasil":   "Brasília é a capital do Brasil. ",
    "franca":   "Paris é a capital da França. ",
    "portugal": "Lisboa é a capital de Portugal. ",
    "italia":   "Roma é a capital da Itália. ",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--out", default="research/battery_knowing.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    m = ByteLM(args.ckpt, dev)
    print(f"modelo: {m.model.n_params:,} params | dim {m.cfg['dim']} | "
          f"{m.cfg['layers']} camadas | ctx {m.cfg['ctx']}")
    print(f"step {m.step:,} | best_val {m.best_val:.4f} | device {dev}\n")

    R = {}

    # ---------------- B1 -------------------------------------------------
    print("=" * 84)
    print("B1  PROFUNDIDADE EFETIVA DE CONTEXTO — o modelo usa a pergunta inteira?")
    print("=" * 84)
    print(f"{'prompt':<34} {'bytes':>6} {'prof':>5} {'frac':>6}  {'H':>5}  veredito")
    b1 = []
    todos = [p for _, p, _, _ in PARES] + [j for _, _, j, _ in PARES] + CONTROLES
    for p in todos:
        d = context_depth(m, p)
        h = entropy_bits(m.next_dist(p.encode("utf-8")))
        v = "responde a fragmento" if d["fracao"] < 0.5 else "usa a pergunta"
        print(f"{p:<34} {d['bytes']:>6} {d['profundidade']:>5} {d['fracao']:>6.2f} "
              f"{h:>5.2f}  {v}")
        b1.append(dict(prompt=p, entropia=round(h, 3), **d))
    R["B1_profundidade"] = b1

    # ---------------- B2 -------------------------------------------------
    print("\n" + "=" * 84)
    print("B2  PROBE INJUSTO vs JUSTO — o problema era o prompt?")
    print("=" * 84)
    b2 = []
    for tag, injusto, justo, esperado in PARES:
        gi = m.generate(injusto, args.steps)
        gj = m.generate(justo, args.steps)
        ok_i = esperado.strip()[:5].lower() in gi["texto"].lower()
        ok_j = esperado.strip()[:5].lower() in gj["texto"].lower()
        print(f"\n  [{tag}] esperado ~{esperado!r}")
        print(f"    INJUSTO {injusto!r}  H={gi['H_media']}")
        print(f"       -> {gi['texto'][:64]!r}   {'ACERTOU' if ok_i else 'errou'}")
        print(f"    JUSTO   {justo!r}  H={gj['H_media']}")
        print(f"       -> {gj['texto'][:64]!r}   {'ACERTOU' if ok_j else 'errou'}")
        b2.append(dict(tag=tag, injusto=injusto, justo=justo, esperado=esperado,
                       gen_injusto=gi, gen_justo=gj, ok_injusto=ok_i, ok_justo=ok_j))
    R["B2_prompt"] = b2

    # ---------------- B3 -------------------------------------------------
    print("\n" + "=" * 84)
    print("B3  BYTESMODULAÇÃO — contar o fato na hora, sem retreinar")
    print("=" * 84)
    b3 = []
    for tag, injusto, _, esperado in PARES:
        base = m.generate(injusto, args.steps)
        # (a) via contexto: o fato como texto antes da pergunta
        ctxq = FATOS[tag] + injusto
        viac = m.generate(ctxq, args.steps)
        ok_b = esperado.strip()[:5].lower() in base["texto"].lower()
        ok_c = esperado.strip()[:5].lower() in viac["texto"].lower()
        print(f"\n  [{tag}]")
        print(f"    sem fato   H={base['H_media']:>5}  -> {base['texto'][:58]!r}  "
              f"{'ACERTOU' if ok_b else 'errou'}")
        print(f"    com fato   H={viac['H_media']:>5}  -> {viac['texto'][:58]!r}  "
              f"{'ACERTOU' if ok_c else 'errou'}")
        b3.append(dict(tag=tag, sem_fato=base, com_fato_contexto=viac,
                       ok_sem=ok_b, ok_com=ok_c))
    R["B3_bytesmodulacao"] = b3

    Path(args.out).write_text(json.dumps(R, ensure_ascii=False, indent=2))
    print(f"\n-> {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
