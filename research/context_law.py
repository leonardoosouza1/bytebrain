"""Quanto contexto a linguagem exige? — medido no corpus, sem modelo, sem GPU.

Pergunta do Leonardo (2026-07-28): "como poderíamos medir contexto? como escrever uma
frase coesa longa?"

A resposta vem da INFORMACAO MUTUA a distancia k:

    I(k) = I(X_t ; X_{t+k}) = Σ_{a,b} p(a,b) · log2[ p(a,b) / (p(a)·p(b)) ]

Ela mede quanta informacao um byte carrega sobre outro k posicoes adiante. E a definicao
operacional de "contexto": se I(k) > 0, o passado a distancia k ainda importa.

O ponto teorico (Lin & Tegmark 2017): processos de Markov decaem EXPONENCIALMENTE,
I(k) ~ e^(−k/ξ); linguagem natural decai em LEI DE POTENCIA, I(k) ~ k^(−α). A diferenca
nao e detalhe: exponencial tem escala caracteristica ξ (esquece), potencia nao tem (lembra
em toda escala). Um modelo que reproduz o expoente errado escreve fluente e incoerente —
exatamente o sintoma do ByteBrain.

O que este script entrega:
  1. I(k) medido no corpus, k de 1 a 4096, com PISO DE RUIDO por corpus embaralhado
     (o estimador de MI e enviesado para cima; sem o piso, todo numero e mentira).
  2. Ajuste de lei de potencia vs exponencial (qual descreve melhor) e o expoente α.
  3. HORIZONTE DE CONTEXTO: o maior k em que I(k) ainda supera o piso. E quanto contexto
     o modelo PRECISA ter para nao perder estrutura real.
  4. A conta de quanto da estrutura cabe numa janela de N bytes:
         cobertura(N) = Σ_{k=1..N} I(k) / Σ_{k=1..∞} I(k)
     Com lei de potencia de expoente α, a cauda Σ_{k>N} k^(−α) ≈ N^(1−α)/(α−1), entao
     dobrar a janela ganha pouco se α for perto de 1 — o que explica por que ctx 512 -> 1024
     nao conserta coesao.

Uso:
  .venv-rocm/bin/python research/context_law.py --data data/wiki_pt --mb 200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def load_bytes(data_dir: Path, max_mb: int) -> bytes:
    import pyarrow.parquet as pq
    lim = max_mb * 1_000_000
    parts, tot = [], 0
    for f in sorted(data_dir.rglob("*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["text"]):
            for t in b.column("text").to_pylist():
                if not t:
                    continue
                e = t.encode("utf-8")
                parts.append(e)
                tot += len(e) + 1
                if tot >= lim:
                    return b"\n".join(parts)
    return b"\n".join(parts)


def mutual_information(arr: np.ndarray, k: int, sym: int = 256) -> float:
    """I(X_t ; X_{t+k}) em bits, com correção de viés de Miller-Madow."""
    a = arr[:-k].astype(np.int64)
    b = arr[k:].astype(np.int64)
    n = a.size
    joint = np.bincount(a * sym + b, minlength=sym * sym).astype(np.float64)
    joint /= n
    J = joint.reshape(sym, sym)
    px = J.sum(1)
    py = J.sum(0)
    nz = J > 0
    outer = np.outer(px, py)
    mi = float((J[nz] * np.log2(J[nz] / outer[nz])).sum())
    # viés de Miller-Madow: (celulas_ocupadas - linhas - colunas + 1) / (2 N ln2)
    occ = int(nz.sum())
    bias = (occ - np.count_nonzero(px) - np.count_nonzero(py) + 1) / (2 * n * np.log(2))
    return mi - bias


def fit_loglog(ks: np.ndarray, vals: np.ndarray):
    """ajusta log I = c - alpha*log k -> lei de potencia. devolve alpha, R2."""
    m = (vals > 0)
    x, y = np.log(ks[m]), np.log(vals[m])
    if x.size < 3:
        return None, None
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ sol
    ss = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return -float(sol[0]), float(ss)


def fit_semilog(ks: np.ndarray, vals: np.ndarray):
    """ajusta log I = c - k/xi -> exponencial. devolve xi, R2."""
    m = (vals > 0)
    x, y = ks[m].astype(float), np.log(vals[m])
    if x.size < 3:
        return None, None
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ sol
    ss = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    xi = -1.0 / float(sol[0]) if sol[0] < 0 else np.inf
    return xi, float(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiki_pt")
    ap.add_argument("--mb", type=int, default=200)
    ap.add_argument("--kmax", type=int, default=4096)
    ap.add_argument("--out", default="research/context_law.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"carregando ~{args.mb} MB...", flush=True)
    blob = load_bytes(Path(args.data), args.mb)
    arr = np.frombuffer(blob, dtype=np.uint8)
    print(f"  {arr.size/1e6:.1f} M bytes | {time.time()-t0:.0f}s", flush=True)

    # piso de ruído: mesmo corpus embaralhado destrói toda correlação de longo alcance
    rng = np.random.default_rng(0)
    shuf = arr.copy()
    rng.shuffle(shuf)

    ks = np.unique(np.round(np.logspace(0, np.log10(args.kmax), 34)).astype(int))
    print(f"\n{'k':>6} {'I(k) corpus':>13} {'piso':>11} {'I − piso':>11}")
    print("-" * 46)
    rows = []
    for k in ks:
        mi = mutual_information(arr, int(k))
        fl = mutual_information(shuf, int(k))
        net = mi - fl
        rows.append(dict(k=int(k), mi=round(mi, 6), floor=round(fl, 6),
                         net=round(net, 6)))
        print(f"{k:>6} {mi:>13.6f} {fl:>11.6f} {net:>11.6f}", flush=True)

    kk = np.array([r["k"] for r in rows])
    net = np.array([r["net"] for r in rows])

    # horizonte: último k cujo sinal líquido supera 3x o piso típico
    tip = float(np.median([r["floor"] for r in rows]))
    sig = net > max(3 * tip, 1e-5)
    horizonte = int(kk[sig].max()) if sig.any() else 0

    # ajustes na faixa com sinal (ignora k=1..2, que é ortografia, não contexto)
    sel = sig & (kk >= 4)
    alpha, r2p = fit_loglog(kk[sel], net[sel])
    xi, r2e = fit_semilog(kk[sel], net[sel])

    print("\n" + "=" * 60)
    print("LEI DO CONTEXTO")
    print("=" * 60)
    print(f"  horizonte de contexto (sinal > 3x piso): {horizonte:,} bytes")
    if alpha:
        print(f"  lei de potência  I(k) ~ k^(-{alpha:.3f})   R² = {r2p:.4f}")
    if xi:
        print(f"  exponencial      I(k) ~ e^(-k/{xi:.1f})    R² = {r2e:.4f}")
    if alpha and xi:
        vence = "POTÊNCIA (linguagem)" if r2p > r2e else "EXPONENCIAL (markoviano)"
        print(f"  -> vence: {vence}")

    # cobertura de uma janela de N bytes
    print(f"\n  cobertura da estrutura por janela (soma de I até N / total medido):")
    tot = net[net > 0].sum()
    for N in (128, 256, 512, 1024, 2048, 4096):
        cov = net[(kk <= N) & (net > 0)].sum() / tot if tot > 0 else 0
        marca = "  <- ctx do ByteBrain" if N == 512 else ""
        print(f"    N={N:>5}: {cov:6.1%}{marca}")

    Path(args.out).write_text(json.dumps(dict(
        megabytes=round(arr.size / 1e6, 1), horizonte=horizonte,
        alpha=alpha, r2_potencia=r2p, xi=xi, r2_exponencial=r2e,
        curva=rows), ensure_ascii=False, indent=2))
    print(f"\n-> {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
