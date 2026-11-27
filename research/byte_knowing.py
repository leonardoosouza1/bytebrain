"""Saber que não sabe — lido do espectro da distribuição de próximo-byte.

Ideia do Leonardo (2026-07-28): a IARA responde "não sei" em vez de inventar. Um LM de bytes
pode fazer o mesmo SEM verificador externo e SEM vocabulário, porque a distribuição de
próximo-byte é um sinal de 256 pontos cuja ESTRUTURA já diz o que ele decidiu.

Três medidas:

  1) ENTROPIA POR PASSO — o "espectrograma" temporal. Quem sabe colapsa a entropia no byte
     decisivo; quem confabula mantém entropia média (fluente, não-comprometido).

  2) ESPECTRO DE WALSH POR BIT — decompõe p(byte) nas 8 funções de Walsh de bit único:
         w_b = Σ_x p(x)·(−1)^bit_b(x)        ∈ [−1, 1]
     |w_b| ≈ 1  -> aquele bit está DECIDIDO;  |w_b| ≈ 0 -> indeciso.
     Permite ver "decidiu que é maiúscula (bit5) e ASCII (bit7), mas não qual letra".
     Conecta com [[project_byte_spectrum_finding]] (bit5=case, bit6=região, bit7=UTF8).

  3) PORTÃO SEI/NÃO-SEI — combina (1) e (2) num escore. Calibra em prefixos que o corpus
     COMPROVADAMENTE sustenta (medido por corpus_truth.py) contra prefixos que ele não
     sustenta. Se separar, o "não sei" é nativo.

O `model` é qualquer objeto com `.next_dist(prefix_bytes) -> np.ndarray[256]` somando 1.
Assim a mesma medida serve para o ByteBrain (Colab) e para o n-grama do corpus (validação
local da máquina — porque script não-rodado não é entrega).

Uso (validação local com n-grama do corpus real):
  .venv-rocm/bin/python research/byte_knowing.py --build-ngram data/wiki_pt --order 8
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- medidas ---

BIT_NAMES = {7: "bit7 UTF8/ASCII", 6: "bit6 estrutural", 5: "bit5 CASE",
             4: "bit4 grupo", 3: "bit3", 2: "bit2", 1: "bit1", 0: "bit0"}

_BYTES = np.arange(256)
# matriz [8, 256] com (-1)^bit_b(x) — as funções de Walsh de bit único
WALSH_1BIT = np.array([[(-1.0) ** ((x >> b) & 1) for x in _BYTES] for b in range(8)])


def entropy_bits(p: np.ndarray) -> float:
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())


def walsh_bits(p: np.ndarray) -> np.ndarray:
    """[8] — quanto cada bit está decidido. |w|≈1 decidido, ≈0 indeciso."""
    return WALSH_1BIT @ p


def top_mass(p: np.ndarray, k: int = 1) -> float:
    return float(np.sort(p)[-k:].sum())


def knowing_score(p: np.ndarray) -> dict:
    """Escore de 'eu sei' a partir só da forma da distribuição."""
    h = entropy_bits(p)
    w = walsh_bits(p)
    return dict(
        entropy=round(h, 4),
        top1=round(top_mass(p, 1), 4),
        top5=round(top_mass(p, 5), 4),
        # média de |w| nos bits estruturais (7,6,5): "decidi o TIPO do byte?"
        struct_decided=round(float(np.abs(w[[7, 6, 5]]).mean()), 4),
        # média de |w| nos bits baixos (3..0): "decidi QUAL byte?"
        ident_decided=round(float(np.abs(w[[3, 2, 1, 0]]).mean()), 4),
        walsh=[round(float(x), 4) for x in w],
    )


def kl(p: np.ndarray, q: np.ndarray, eps=1e-12) -> float:
    m = p > 0
    return float((p[m] * np.log2(p[m] / (q[m] + eps))).sum())


def context_depth(model, prompt: str, tol: float = 0.05) -> dict:
    """PROFUNDIDADE EFETIVA DE CONTEXTO — quantos bytes da pergunta realmente mudam a resposta.

    Compara p(.|prompt inteiro) com p(.|ultimos k bytes) para k crescente. O menor k cuja
    divergencia cai abaixo de `tol` bits e a profundidade efetiva: dali para tras, o prompt
    NAO influencia mais a resposta.

    Se profundidade << len(prompt), o modelo esta respondendo a um fragmento generico e nao
    a pergunta -> e confabulacao, detectavel SEM gabarito e SEM vocabulario. Este e o sinal
    de abstencao que funciona em qualquer modelo de bytes.
    """
    pb = prompt.encode("utf-8")
    full = model.next_dist(pb)
    curve = []
    depth = len(pb)
    for k in range(1, len(pb) + 1):
        d = kl(full, model.next_dist(pb[-k:]))
        curve.append(round(d, 4))
        if d < tol and depth == len(pb):
            depth = k
    return dict(prompt_bytes=len(pb), profundidade=depth,
                fracao=round(depth / len(pb), 3), kl_curve=curve)


def trajectory(model, prompt: str, n_steps: int = 48, greedy: bool = True) -> dict:
    """Gera n_steps bytes e registra o espectro em cada passo."""
    ctx = prompt.encode("utf-8")
    ent, dec_s, dec_i, top1, out = [], [], [], [], bytearray()
    walsh_grid = []
    for _ in range(n_steps):
        p = model.next_dist(ctx)
        s = knowing_score(p)
        ent.append(s["entropy"]); dec_s.append(s["struct_decided"])
        dec_i.append(s["ident_decided"]); top1.append(s["top1"])
        walsh_grid.append(s["walsh"])
        nb = int(np.argmax(p)) if greedy else int(np.random.choice(256, p=p))
        out.append(nb); ctx += bytes([nb])
    return dict(prompt=prompt, gerado=bytes(out).decode("utf-8", "replace"),
                entropy=ent, struct_decided=dec_s, ident_decided=dec_i,
                top1=top1, walsh_grid=walsh_grid,
                H_media=round(float(np.mean(ent)), 4),
                H_min=round(float(np.min(ent)), 4))


# ------------------------------------------------- n-grama do corpus real ---

class CorpusOracle:
    """A distribuição do PRÓPRIO corpus, calculada por busca direta — sem treinar nada.

    Para um contexto c, acha todas as ocorrências de c no corpus e conta o byte seguinte.
    Faz backoff (encurta c) até ter ocorrências suficientes. É o TETO honesto: nenhum
    modelo treinado neste corpus pode saber mais do que isto.
    """

    def __init__(self, blob: bytes, max_order=12, min_hits=5, cap=4000):
        self.blob = blob
        self.max_order = max_order
        self.min_hits = min_hits
        self.cap = cap
        self.unigram = np.bincount(np.frombuffer(blob, np.uint8),
                                   minlength=256).astype(np.float64)
        self._cache: dict[bytes, np.ndarray] = {}
        self.last_order = None
        self.last_hits = None

    def _counts(self, key: bytes):
        row = np.zeros(256, dtype=np.float64)
        start, hits = 0, 0
        k = len(key)
        while hits < self.cap:
            i = self.blob.find(key, start)
            if i < 0:
                break
            j = i + k
            if j < len(self.blob):
                row[self.blob[j]] += 1
                hits += 1
            start = i + 1
        return row, hits

    def next_dist(self, ctx: bytes) -> np.ndarray:
        for k in range(min(self.max_order, len(ctx)), 0, -1):
            key = bytes(ctx[-k:])
            if key in self._cache:
                row, hits = self._cache[key]
            else:
                row, hits = self._counts(key)
                self._cache[key] = (row, hits)
            if hits >= self.min_hits:
                self.last_order, self.last_hits = k, hits
                return row / row.sum()
        self.last_order, self.last_hits = 0, int(self.unigram.sum())
        return self.unigram / self.unigram.sum()


def load_corpus_bytes(data_dir: Path, max_docs: int) -> bytes:
    import pyarrow.parquet as pq
    parts, n = [], 0
    for f in sorted(data_dir.rglob("*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["text"]):
            for t in b.column("text").to_pylist():
                if not t:
                    continue
                parts.append(t.encode("utf-8"))
                n += 1
                if n >= max_docs:
                    return b"\n".join(parts)
    return b"\n".join(parts)


# ------------------------------------------------------------------- main ---

# Prefixos com suporte MEDIDO pelo corpus_truth.py (0 = corpus não sustenta)
PROBES = [
    ("A capital do Brasil é",        3),
    ("A capital da França é",        0),
    ("A capital de Portugal é",      0),
    ("Brasília é a capital do",      1),
    # controles: fraseados que o corpus USA de verdade
    ("O município de",           None),
    ("Ele nasceu em",            None),
    ("A cidade fica localizada",  None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-ngram", default=None, help="dir dos parquets do corpus")
    ap.add_argument("--order", type=int, default=8)
    ap.add_argument("--min-hits", type=int, default=200,
                    help="massa mínima para o corpus 'falar'; abaixo disso faz backoff")
    ap.add_argument("--max-docs", type=int, default=40000)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", default="research/byte_knowing.json")
    args = ap.parse_args()

    if not args.build_ngram:
        raise SystemExit("passe --build-ngram <dir> para validar a máquina localmente")

    t0 = time.time()
    print(f"carregando corpus ({args.max_docs:,} docs)...", flush=True)
    blob = load_corpus_bytes(Path(args.build_ngram), args.max_docs)
    print(f"  {len(blob)/1e6:.1f} MB | {time.time()-t0:.0f}s", flush=True)
    model = CorpusOracle(blob, max_order=args.order, min_hits=args.min_hits)
    print("oráculo do corpus pronto (busca direta, sem treino)\n", flush=True)

    res = []
    print(f"{'prefixo':<28} {'sup':>4} {'ordem':>6} {'hits':>6} "
          f"{'H_méd':>7} {'H_min':>7} {'estrut':>7} {'ident':>7}")
    print("-" * 88)
    for prompt, sup in PROBES:
        pb = prompt.encode("utf-8")
        p0 = model.next_dist(pb)
        s0 = knowing_score(p0)
        ordem, hits = model.last_order, model.last_hits
        tr = trajectory(model, prompt, args.steps)
        print(f"{prompt:<28} {str(sup) if sup is not None else '—':>4} "
              f"{ordem:>6} {hits:>6,} "
              f"{tr['H_media']:>7.2f} {tr['H_min']:>7.2f} "
              f"{s0['struct_decided']:>7.2f} {s0['ident_decided']:>7.2f}")
        print(f"      -> {tr['gerado'][:60]!r}")
        res.append(dict(suporte_corpus=sup, ordem_efetiva=ordem, hits=hits,
                        primeiro_passo=s0, **tr))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n-> {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
