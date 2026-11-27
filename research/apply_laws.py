"""Aplicar as duas leis ao modelo real e medir o ganho. Nada de teoria solta.

APLICAÇÃO 1 (Lei da Leitura) — decodificação por PMI, SEM lista de candidatos.
    A lei diz: log p(c|x) = log p(c) + PMI(c;x), e o prior domina a relevância 2.7x.
    Entao: amostra K continuacoes do proprio modelo, reordena por
        PMI(c;x) = [logP(c|x) - logP(c|neutro)] / |c|
    e escolhe a de maior PMI em vez da de maior verossimilhanca.
    Baseline honesto: greedy (argmax) e amostragem pura, mesmos K e mesmo custo.

APLICAÇÃO 2 (Lei do Contexto) — o modelo reproduz a lei de potencia?
    Gera texto do modelo, mede I(k) nele, e compara o expoente com o do corpus
    (alpha_corpus = 0.484 na faixa 16-4096). Se alpha_modelo >> alpha_corpus, o
    modelo esquece rapido demais: e a lacuna de coesao, quantificada.
    Controle: o MESMO numero de bytes do corpus, para o vies do estimador ser igual.

Uso:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python research/apply_laws.py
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
from context_law import fit_loglog, fit_semilog, load_bytes, mutual_information  # noqa: E402

NEUTRO = "A cidade de "

CAP = {
    "Brasil": ("do", "Brasília"), "França": ("da", "Paris"),
    "Portugal": ("de", "Lisboa"), "Itália": ("da", "Roma"),
    "Japão": ("do", "Tóquio"), "Argentina": ("da", "Buenos Aires"),
    "Espanha": ("da", "Madrid"), "Alemanha": ("da", "Berlim"),
    "Chile": ("do", "Santiago"), "Peru": ("do", "Lima"),
    "Uruguai": ("do", "Montevidéu"), "Inglaterra": ("da", "Londres"),
}


# ------------------------------------------------- geração em lote (GPU) ---

@torch.no_grad()
def batch_generate(m: ByteLM, prompt: bytes, n_seq: int, n_bytes: int,
                   temp: float = 1.0, greedy: bool = False) -> list[bytes]:
    dev = m.device
    ctx = torch.tensor([list(prompt)], dtype=torch.long, device=dev).repeat(n_seq, 1)
    out = torch.zeros(n_seq, n_bytes, dtype=torch.long, device=dev)
    for i in range(n_bytes):
        logits = m.model(ctx[:, -m.ctx:])[:, -1].float()
        if greedy:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(-1)
        out[:, i] = nxt
        ctx = torch.cat([ctx, nxt[:, None]], 1)
    return [bytes(r.tolist()) for r in out.cpu()]


@torch.no_grad()
def logp_total(m: ByteLM, prefix: bytes, cont: bytes) -> float:
    """log2 P(cont | prefix), total (não por byte)."""
    seq = (prefix + cont)[-m.ctx:]
    x = torch.tensor([list(seq)], dtype=torch.long, device=m.device)
    lp = torch.log_softmax(m.model(x)[0].float(), -1)
    n, c = len(seq), len(cont)
    idx = torch.tensor(list(seq[n - c:]), device=m.device)
    rows = torch.arange(n - c - 1, n - 1, device=m.device)
    return float(lp[rows, idx].sum()) / np.log(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    ap.add_argument("--k", type=int, default=48, help="candidatos por pergunta")
    ap.add_argument("--clen", type=int, default=16, help="bytes por candidato")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seqs", type=int, default=128, help="sequências p/ a lei do contexto")
    ap.add_argument("--sbytes", type=int, default=4096)
    ap.add_argument("--out", default="research/apply_laws.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    m = ByteLM(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"modelo 40M | step {m.step:,} | best_val {m.best_val:.4f} | {m.device}\n")
    R = {}
    t0 = time.time()

    # =================== APLICAÇÃO 1 — decodificação por PMI ==============
    print("=" * 88)
    print("APLICAÇÃO 1 — decodificar por PMI em vez de verossimilhança (sem lista)")
    print("=" * 88)
    print(f"  K={args.k} candidatos amostrados do próprio modelo, {args.clen} bytes cada\n")
    print(f"{'país':<12} {'greedy':<26} {'melhor verossim.':<26} {'melhor PMI':<26}")
    print("-" * 92)

    hits = {"greedy": 0, "lik": 0, "pmi": 0}
    linhas = []
    for pais, (art, cap) in CAP.items():
        prompt = f"A capital {art} {pais} é ".encode("utf-8")
        neutro = NEUTRO.encode("utf-8")

        g = batch_generate(m, prompt, 1, args.clen, greedy=True)[0]
        cands = batch_generate(m, prompt, args.k, args.clen, temp=args.temp)
        cands = list(dict.fromkeys(cands))

        sc = []
        for c in cands:
            lp = logp_total(m, prompt, c)
            lp0 = logp_total(m, neutro, c)
            sc.append((lp, lp - lp0, c))
        best_lik = max(sc, key=lambda t: t[0])[2]
        best_pmi = max(sc, key=lambda t: t[1])[2]

        def ok(b):
            return cap.lower()[:6] in b.decode("utf-8", "replace").lower()

        hits["greedy"] += ok(g); hits["lik"] += ok(best_lik); hits["pmi"] += ok(best_pmi)
        d = lambda b: b.decode("utf-8", "replace").replace("\n", " ")[:24]  # noqa: E731
        mk = lambda b: ("* " if ok(b) else "  ") + repr(d(b))               # noqa: E731
        print(f"{pais:<12} {mk(g):<26} {mk(best_lik):<26} {mk(best_pmi):<26}")
        linhas.append(dict(pais=pais, capital=cap, greedy=d(g),
                           melhor_verossim=d(best_lik), melhor_pmi=d(best_pmi),
                           ok_greedy=ok(g), ok_lik=ok(best_lik), ok_pmi=ok(best_pmi)))

    n = len(CAP)
    print("-" * 92)
    print(f"{'ACERTOS':<12} {hits['greedy']}/{n} = {hits['greedy']/n:<19.0%} "
          f"{hits['lik']}/{n} = {hits['lik']/n:<19.0%} "
          f"{hits['pmi']}/{n} = {hits['pmi']/n:.0%}")
    R["aplicacao1_pmi"] = dict(itens=linhas, acertos=hits, n=n)
    Path(args.out).write_text(json.dumps(R, ensure_ascii=False, indent=2))
    print(f"  [salvo parcial em {args.out}]", flush=True)

    # =================== APLICAÇÃO 2 — o modelo tem a lei? ================
    print("\n" + "=" * 88)
    print("APLICAÇÃO 2 — o modelo reproduz I(k) ~ k^(-α) do corpus?")
    print("=" * 88)
    print(f"  gerando {args.seqs} sequências × {args.sbytes} bytes...", flush=True)
    seed = "O município de ".encode("utf-8")
    gen = batch_generate(m, seed, args.seqs, args.sbytes, temp=1.0)
    blob_m = b"".join(gen)
    arr_m = np.frombuffer(blob_m, dtype=np.uint8)
    print(f"  {arr_m.size/1e6:.2f} M bytes gerados | {time.time()-t0:.0f}s", flush=True)

    # controle: MESMO nº de bytes do corpus, para o viés do estimador ser igual
    arr_c = np.frombuffer(load_bytes(Path("data/wiki_pt"), 1 + arr_m.size // 1_000_000),
                          dtype=np.uint8)[:arr_m.size]
    rng = np.random.default_rng(0)
    sh = arr_m.copy(); rng.shuffle(sh)

    ks = np.unique(np.round(np.logspace(0, np.log10(args.sbytes), 26)).astype(int))
    print(f"\n{'k':>6} {'I modelo':>11} {'I corpus':>11} {'piso':>10}")
    rows = []
    for k in ks:
        im = mutual_information(arr_m, int(k)) - mutual_information(sh, int(k))
        ic = mutual_information(arr_c, int(k)) - mutual_information(sh, int(k))
        rows.append(dict(k=int(k), modelo=round(im, 6), corpus=round(ic, 6)))
        print(f"{k:>6} {im:>11.6f} {ic:>11.6f}")

    kk = np.array([r["k"] for r in rows])
    im = np.array([r["modelo"] for r in rows])
    ic = np.array([r["corpus"] for r in rows])
    sel = (kk >= 16) & (im > 0) & (ic > 0)
    am, r2m = fit_loglog(kk[sel], im[sel])
    ac, r2c = fit_loglog(kk[sel], ic[sel])
    xm, r2xm = fit_semilog(kk[sel], im[sel])

    print("\n  faixa k=16..%d, MESMO nº de bytes nos dois:" % args.sbytes)
    print(f"    corpus : α = {ac:.3f}  (R² {r2c:.3f})")
    print(f"    modelo : α = {am:.3f}  (R² {r2m:.3f})   exponencial ξ={xm:.0f} (R² {r2xm:.3f})")
    if am and ac:
        print(f"    -> o modelo esquece {am/ac:.2f}× mais rápido que a linguagem"
              if am > ac else "    -> o modelo acompanha a lei do corpus")
    R["aplicacao2_contexto"] = dict(curva=rows, alpha_modelo=am, r2_modelo=r2m,
                                    alpha_corpus=ac, r2_corpus=r2c,
                                    xi_modelo=xm, r2_exp_modelo=r2xm,
                                    bytes=int(arr_m.size))

    Path(args.out).write_text(json.dumps(R, ensure_ascii=False, indent=2))
    print(f"\n-> {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
