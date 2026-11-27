"""O modelo reproduz a lei do contexto? — α do texto GERADO vs α do corpus.

Corrige dois defeitos da primeira tentativa:

  1) POTÊNCIA ESTATÍSTICA. Medir I(k) sobre 256 símbolos exige histograma de 65.536
     células; com ~262 k bytes gerados dá 4 amostras/célula — ruído demais para ajustar
     expoente. Aqui a medida é sobre o NIBBLE ALTO (16 símbolos, 256 células, ~1000
     amostras/célula). O nibble alto é exatamente onde moram os bits estruturais
     (bit7 UTF8, bit6 estrutural, bit5 case, bit4 grupo) — ver project_byte_spectrum_finding.

  2) PARES ENTRE SEQUÊNCIAS. Concatenar N sequências independentes cria pares espúrios
     na emenda. Aqui I(k) é calculada SÓ dentro de cada sequência.

Comparação justa: mesmo número de sequências, mesmo comprimento, mesmo estimador e o
mesmo piso embaralhado dos dois lados.

Uso:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python -u research/model_context_law.py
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery_knowing import ByteLM  # noqa: E402
from context_law import fit_loglog, fit_semilog, load_bytes  # noqa: E402

# Símbolos do estimador. O nibble alto (16) parecia resolver a potência estatística
# (256 células em vez de 65 536) mas guarda só "é letra/espaço/pontuação" — informação
# que se esgota em ~30 bytes. A estrutura de longo alcance está em QUAL byte.
# Medir no nibble mata o sinal que se quer medir. Use 256.
SYM = 256


def mi_within(seqs: np.ndarray, k: int, sym: int = SYM) -> float:
    """I(X_t ; X_{t+k}) usando só pares DENTRO de cada linha. Miller-Madow."""
    if k >= seqs.shape[1]:
        return 0.0
    a = seqs[:, :-k].ravel().astype(np.int64)
    b = seqs[:, k:].ravel().astype(np.int64)
    n = a.size
    J = np.bincount(a * sym + b, minlength=sym * sym).astype(np.float64).reshape(sym, sym)
    J /= n
    px, py = J.sum(1), J.sum(0)
    nz = J > 0
    mi = float((J[nz] * np.log2(J[nz] / np.outer(px, py)[nz])).sum())
    occ = int(nz.sum())
    bias = (occ - np.count_nonzero(px) - np.count_nonzero(py) + 1) / (2 * n * np.log(2))
    return mi - bias


def batch_generate(m: ByteLM, prompt: bytes, n_seq: int, n_bytes: int,
                   temp: float = 1.0, log_every: int = 256,
                   chunk: int = 128) -> np.ndarray:
    """Gerador com cache KV (validado: desvio 2.6e-05 vs forward cheio).

    Gera em lotes de `chunk` sequências — o cache KV é
    8 camadas × 2 × B × 8 cabeças × ctx × 80 × 4 B, que estoura a VRAM se B for grande.
    """
    from fast_gen import CachedGen  # noqa: PLC0415
    g = CachedGen(m)
    partes = []
    feito = 0
    while feito < n_seq:
        b = min(chunk, n_seq - feito)
        partes.append(g.generate(prompt, b, n_bytes, temp=temp,
                                 log_every=log_every).cpu().numpy())
        feito += b
        print(f"  lote {feito}/{n_seq} sequências", flush=True)
    return np.concatenate(partes, 0)


def curva(seqs_hi: np.ndarray, ks, rng) -> tuple[np.ndarray, np.ndarray]:
    sh = seqs_hi.copy()
    for r in sh:
        rng.shuffle(r)
    net, floor = [], []
    for k in ks:
        net.append(mi_within(seqs_hi, int(k)))
        floor.append(mi_within(sh, int(k)))
    return np.array(net), np.array(floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    ap.add_argument("--seqs", type=int, default=128)
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--kmax", type=int, default=512)
    ap.add_argument("--out", default="research/model_context_law.json")
    ap.add_argument("--reuse", default=None, help="npy com texto já gerado")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = ByteLM(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"modelo 40M | step {m.step:,} | best_val {m.best_val:.4f} | {m.device}")
    print(f"gerando {args.seqs} × {args.len} bytes (~{args.seqs*args.len/1e3:.0f} KB)...",
          flush=True)

    t0 = time.time()
    if args.reuse:
        gen = np.load(args.reuse)
        print(f"  reusando {args.reuse}: {gen.shape}", flush=True)
    else:
        gen = batch_generate(m, "O município de ".encode("utf-8"), args.seqs, args.len)
        print(f"  geração: {time.time()-t0:.0f}s", flush=True)

    # corpus na MESMA forma
    blob = load_bytes(Path("data/wiki_pt"), 2 + args.seqs * args.len // 1_000_000)
    need = args.seqs * args.len
    arr = np.frombuffer(blob, dtype=np.uint8)[:need].reshape(args.seqs, args.len)

    # guarda o texto gerado — a geração é a parte cara; a análise pode ser refeita de graça
    np.save("research/gen_bytes.npy", gen)
    print(f"  texto gerado salvo em research/gen_bytes.npy ({gen.nbytes/1e6:.1f} MB)", flush=True)

    gen_hi = gen if SYM == 256 else (gen >> 4).astype(np.uint8)
    cor_hi = arr if SYM == 256 else (arr >> 4).astype(np.uint8)

    ks = np.unique(np.round(np.logspace(0, np.log10(args.kmax), 24)).astype(int))
    mi_g, fl_g = curva(gen_hi, ks, rng)
    mi_c, fl_c = curva(cor_hi, ks, rng)
    net_g, net_c = mi_g - fl_g, mi_c - fl_c

    print(f"\n{'k':>5} {'I modelo':>11} {'I corpus':>11} {'piso':>10}")
    print("-" * 42)
    for i, k in enumerate(ks):
        print(f"{k:>5} {net_g[i]:>11.5f} {net_c[i]:>11.5f} {fl_c[i]:>10.5f}")

    sel = (ks >= 16) & (net_g > 0) & (net_c > 0)
    ag, r2g = fit_loglog(ks[sel], net_g[sel])
    ac, r2c = fit_loglog(ks[sel], net_c[sel])
    xg, r2xg = fit_semilog(ks[sel], net_g[sel])
    xc, r2xc = fit_semilog(ks[sel], net_c[sel])

    print("\n" + "=" * 66)
    print(f"LEI DO CONTEXTO — modelo vs corpus (k=16..{args.kmax}, nibble alto)")
    print("=" * 66)
    print(f"  corpus : α = {ac:.3f} (R² {r2c:.3f})   exponencial ξ={xc:.0f} (R² {r2xc:.3f})")
    print(f"  modelo : α = {ag:.3f} (R² {r2g:.3f})   exponencial ξ={xg:.0f} (R² {r2xg:.3f})")
    if ag and ac:
        if ag > ac:
            print(f"\n  -> o modelo esquece {ag/ac:.2f}× mais rápido que a linguagem")
        else:
            print(f"\n  -> o modelo NÃO esquece mais rápido (α {ag:.3f} <= {ac:.3f})")
    for nome, a, r2p, r2e in (("corpus", ac, r2c, r2xc), ("modelo", ag, r2g, r2xg)):
        print(f"  {nome}: vence {'POTÊNCIA' if r2p > r2e else 'EXPONENCIAL'}")

    Path(args.out).write_text(json.dumps(dict(
        seqs=args.seqs, comprimento=args.len, simbolos=SYM,
        alpha_corpus=ac, r2_corpus=r2c, alpha_modelo=ag, r2_modelo=r2g,
        xi_corpus=xc, xi_modelo=xg, r2exp_corpus=r2xc, r2exp_modelo=r2xg,
        curva=[dict(k=int(k), modelo=round(float(net_g[i]), 6),
                    corpus=round(float(net_c[i]), 6)) for i, k in enumerate(ks)],
    ), ensure_ascii=False, indent=2))
    print(f"\n-> {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
