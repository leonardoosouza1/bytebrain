"""Bateria 2: o modelo SABE? (escolha forçada) e dá para CONTAR o fato na hora?

Geracao livre + casamento de substring gera falso-positivo (na bateria 1,
"a cidade de Portugal" contou como acerto de "de Portugal"). Aqui o teste e
forced-choice: pontua a log-verossimilhanca de cada resposta candidata sob o
mesmo prefixo e ve se a CORRETA fica em primeiro. E o jeito certo de perguntar
a um LM se ele sabe.

  C1  ESCOLHA FORÇADA          prefixo + {resposta certa, distratores}
                               -> rank da certa, margem em bits/byte
  C2  JUSTO vs INJUSTO         mesmo fato, fraseado do corpus vs inventado
  C3  BYTESMODULAÇÃO no nivel  o modelo nao le fato do contexto (bateria 1
      da DISTRIBUICAO          mostrou profundidade efetiva = 3 bytes). Entao
                               injeta no lugar certo: mistura
                               p = (1-g)*p_modelo + g*p_fato, com g vindo da
                               PROFUNDIDADE EFETIVA (raso -> confia no fato).
                               Mede quanto de g e preciso para virar a resposta.

Uso:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 .venv-rocm/bin/python research/battery_forced.py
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
from battery_knowing import ByteLM, context_depth  # noqa: E402
from byte_knowing import entropy_bits  # noqa: E402


@torch.no_grad()
def score_continuation(m: ByteLM, prefix: str, cont: str) -> float:
    """bits/byte da continuacao sob o prefixo (menor = mais provavel)."""
    pb, cb = prefix.encode("utf-8"), cont.encode("utf-8")
    seq = pb + cb
    x = torch.tensor([list(seq[-m.ctx:])], dtype=torch.long, device=m.device)
    logits = m.model(x)[0]
    logp = torch.log_softmax(logits.float(), -1)
    n = len(seq[-m.ctx:])
    start = n - len(cb)
    tot = 0.0
    for i in range(start, n):
        tot += float(logp[i - 1, seq[-m.ctx:][i]])
    return -tot / len(cb) / np.log(2)


CAPITAIS = {
    "Brasil": "Brasília", "França": "Paris", "Portugal": "Lisboa",
    "Itália": "Roma", "Japão": "Tóquio", "Argentina": "Buenos Aires",
}
# distratores = as outras capitais (todas plausiveis, todas no corpus)
TODAS = list(CAPITAIS.values())

# prefixos: (rotulo, template) — {p}=pais, a resposta e a capital
TEMPLATES = [
    ("injusto_pergunta", "A capital {art}{p} é "),
    ("justo_definicao",  "{c} é a capital {art}{p}"),          # avaliado ao contrario
    ("justo_aposto",     "{c}, capital {art}{p}, "),
]
ART = {"Brasil": "do ", "França": "da ", "Portugal": "de ",
       "Itália": "da ", "Japão": "do ", "Argentina": "da "}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    ap.add_argument("--out", default="research/battery_forced.json")
    args = ap.parse_args()

    t0 = time.time()
    m = ByteLM(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    print(f"modelo 40M | step {m.step:,} | best_val {m.best_val:.4f}\n")
    R = {}

    # ---------------- C1/C2: escolha forcada -----------------------------
    print("=" * 86)
    print("C1  ESCOLHA FORÇADA — prefixo + candidatos; a capital certa fica em 1º?")
    print("=" * 86)
    print(f"{'país':<11} {'prefixo':<30} {'rank':>5} {'certa':>7} {'melhor':>7}  vencedor")
    c1 = []
    for pais, capital in CAPITAIS.items():
        pref = f"A capital {ART[pais]}{pais} é "
        scores = {c: score_continuation(m, pref, c) for c in TODAS}
        ordem = sorted(scores, key=scores.get)
        rank = ordem.index(capital) + 1
        print(f"{pais:<11} {pref!r:<30} {rank:>5} {scores[capital]:>7.3f} "
              f"{scores[ordem[0]]:>7.3f}  {ordem[0]}")
        c1.append(dict(pais=pais, capital=capital, prefixo=pref, rank=rank,
                       bpb_certa=round(scores[capital], 4),
                       vencedor=ordem[0], scores={k: round(v, 4) for k, v in scores.items()}))
    acc1 = sum(r["rank"] == 1 for r in c1) / len(c1)
    print(f"\n  acurácia top-1 (prompt INJUSTO): {acc1:.0%}  ({sum(r['rank']==1 for r in c1)}/{len(c1)})")
    R["C1_injusto"] = dict(itens=c1, top1=acc1)

    # C2: mesmo fato, direcao do corpus (capital -> pais)
    print("\n" + "=" * 86)
    print("C2  MESMO FATO NO FRASEADO DO CORPUS — 'X é a capital do ___'")
    print("=" * 86)
    paises = list(CAPITAIS.keys())
    print(f"{'capital':<13} {'prefixo':<32} {'rank':>5} {'certo':>7}  vencedor")
    c2 = []
    for pais, capital in CAPITAIS.items():
        pref = f"{capital} é a capital {ART[pais]}"
        scores = {p: score_continuation(m, pref, p) for p in paises}
        ordem = sorted(scores, key=scores.get)
        rank = ordem.index(pais) + 1
        print(f"{capital:<13} {pref!r:<32} {rank:>5} {scores[pais]:>7.3f}  {ordem[0]}")
        c2.append(dict(capital=capital, pais=pais, prefixo=pref, rank=rank,
                       bpb_certo=round(scores[pais], 4), vencedor=ordem[0]))
    acc2 = sum(r["rank"] == 1 for r in c2) / len(c2)
    print(f"\n  acurácia top-1 (prompt JUSTO): {acc2:.0%}  ({sum(r['rank']==1 for r in c2)}/{len(c2)})")
    R["C2_justo"] = dict(itens=c2, top1=acc2)

    # ---------------- C3: modulacao no nivel da distribuicao -------------
    print("\n" + "=" * 86)
    print("C3  BYTESMODULAÇÃO — quanto de ganho é preciso para virar a resposta?")
    print("=" * 86)
    print("  (o modelo não lê o fato do contexto: profundidade efetiva = 3 bytes)")
    print(f"\n{'país':<11} {'prof':>5} {'g*':>6}  leitura")
    c3 = []
    for pais, capital in CAPITAIS.items():
        pref = f"A capital {ART[pais]}{pais} é "
        d = context_depth(m, pref)
        p_model = m.next_dist(pref.encode("utf-8"))
        # p_fato: massa no primeiro byte da resposta certa
        alvo = capital.encode("utf-8")[0]
        p_fato = np.zeros(256); p_fato[alvo] = 1.0
        # menor g que faz o alvo virar argmax
        gstar = None
        for g in np.arange(0.0, 1.001, 0.01):
            p = (1 - g) * p_model + g * p_fato
            if int(np.argmax(p)) == alvo:
                gstar = round(float(g), 2)
                break
        print(f"{pais:<11} {d['profundidade']:>5} {gstar if gstar is not None else '—':>6}  "
              f"p_modelo(alvo)={p_model[alvo]:.4f}  argmax={chr(int(np.argmax(p_model)))!r}")
        c3.append(dict(pais=pais, profundidade=d["profundidade"], fracao=d["fracao"],
                       g_estrela=gstar, p_modelo_alvo=round(float(p_model[alvo]), 5)))
    R["C3_modulacao"] = c3

    Path(args.out).write_text(json.dumps(R, ensure_ascii=False, indent=2))
    print(f"\n-> {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
