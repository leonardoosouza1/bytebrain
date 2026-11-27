"""O corpus como gabarito — mede o que dá para saber ANTES de culpar o modelo.

Motivacao (Leonardo, 2026-07-28): testar recall de fatos que NOS escolhemos mistura duas
coisas — "o modelo nao aprendeu" e "o corpus mal diz isso". Este script separa as duas
usando so o dataset.

Tres medidas:

  A) SUPORTE DO PROBE   para cada prefixo de teste: quantas vezes aparece no corpus,
                        qual a distribuicao empirica de continuacoes, e a ENTROPIA dessa
                        distribuicao. Entropia alta = o corpus nao decide = prova injusta.
                        Este e o TETO: nenhum modelo bate a ambiguidade do proprio corpus.

  B) MINERACAO DE FATOS extrai triplas (entidade, relacao, valor) que o CORPUS afirma,
                        por padrao de superficie, e conta exposicoes por tripla.
                        Da a distribuicao de frequencia — quantos fatos sao vistos
                        1x, 10x, 100x, 1000x.

  C) TOP-K DO CORPUS    os fatos que o corpus MAIS repete. E a prova mais generosa
                        possivel: se o modelo erra estes, o lever e ARQUITETURA, nao dado.

Saida: research/corpus_truth.json + resumo no stdout.

Uso:
  .venv-rocm/bin/python research/corpus_truth.py --data data/wiki_pt --probe-bytes 24
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

# Os prefixos que vinhamos usando para julgar o modelo.
PROBES = [
    "A capital do Brasil é",
    "A capital da França é",
    "Brasília é a capital do",
    "O Brasil é um país localizado",
    "Portugal fica na",
    "A capital de Portugal é",
    "A capital da Itália é",
    "O maior país do mundo é",
]

# Padroes que capturam uma AFIRMACAO DE FATO em portugues.
# Cada um define (relacao, regex com 2 grupos: entidade, valor).
FACT_RE = [
    ("capital_de", re.compile(
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24}(?:\s+[a-zà-ÿ]{1,4}\s+[A-ZÀ-Ú][\wÀ-ÿ]{2,24})?)"
        r"\s+é\s+a\s+capital\s+d[eoa]s?\s+"
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24}(?:\s+[a-zà-ÿ]{1,4}\s+[A-ZÀ-Ú][\wÀ-ÿ]{2,24})?)")),
    ("capital_inv", re.compile(
        r"[Aa]\s+capital\s+d[eoa]s?\s+"
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24}(?:\s+[a-zà-ÿ]{1,4}\s+[A-ZÀ-Ú][\wÀ-ÿ]{2,24})?)"
        r"\s+é\s+"
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24})")),
    ("nasceu_em", re.compile(
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24}(?:\s+[A-ZÀ-Ú][\wÀ-ÿ]{2,24}){0,2})"
        r"\s+nasceu\s+em\s+"
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24})")),
    ("fica_em", re.compile(
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24})"
        r"\s+(?:fica|situa-se|localiza-se)\s+n[oa]s?\s+"
        r"([A-ZÀ-Ú][\wÀ-ÿ]{2,24})")),
]


def norm(s: str) -> str:
    """Normaliza para contar 'Brasília' e 'Brasilia' como o mesmo fato."""
    s = unicodedata.normalize("NFKD", s.strip())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).lower()


def iter_texts(data_dir: Path):
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        sys.exit(f"nenhum parquet em {data_dir}")
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if t:
                    yield t
        yield None  # marcador de fim de shard


def entropy(counter: Counter) -> float:
    n = sum(counter.values())
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in counter.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiki_pt")
    ap.add_argument("--probe-bytes", type=int, default=24,
                    help="quantos bytes de continuacao guardar por ocorrencia")
    ap.add_argument("--out", default="research/corpus_truth.json")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = todos")
    args = ap.parse_args()

    probes_b = {p: p.encode("utf-8") for p in PROBES}
    probe_cont: dict[str, Counter] = {p: Counter() for p in PROBES}
    facts: dict[str, Counter] = {rel: Counter() for rel, _ in FACT_RE}
    # guarda a grafia original mais comum de cada tripla normalizada
    surface: dict[tuple, Counter] = defaultdict(Counter)

    n_docs = n_bytes = n_shard = 0
    t0 = time.time()

    for text in iter_texts(Path(args.data)):
        if text is None:
            n_shard += 1
            print(f"  shard {n_shard} | {n_docs:,} docs | {n_bytes/1e9:.2f} GB "
                  f"| {time.time()-t0:.0f}s", flush=True)
            continue

        n_docs += 1
        blob = text.encode("utf-8")
        n_bytes += len(blob)

        # --- A) suporte dos probes: acha ocorrencias e guarda a continuacao
        for p, pb in probes_b.items():
            start = 0
            while True:
                i = blob.find(pb, start)
                if i < 0:
                    break
                cont = blob[i + len(pb): i + len(pb) + args.probe_bytes]
                probe_cont[p][cont.decode("utf-8", "replace")] += 1
                start = i + 1

        # --- B) mineracao de fatos
        for rel, rx in FACT_RE:
            for m in rx.finditer(text):
                a, b = m.group(1), m.group(2)
                if rel == "capital_inv":       # (pais, capital) -> (capital, pais)
                    a, b = b, a
                key = (norm(a), norm(b))
                if key[0] and key[1] and key[0] != key[1]:
                    facts[rel][key] += 1
                    surface[(rel,) + key][f"{a} | {b}"] += 1

        if args.max_docs and n_docs >= args.max_docs:
            break

    dt = time.time() - t0
    print(f"\nlido: {n_docs:,} docs | {n_bytes/1e9:.2f} GB | {dt/60:.1f} min\n")

    # ---------------- A) relatorio de suporte -----------------------------
    print("=" * 78)
    print("A) SUPORTE DO PROBE — o corpus sequer decide isso?")
    print("=" * 78)
    print(f"{'probe':<32} {'ocorr':>7} {'H(cont)':>8} {'moda%':>7}  continuacao modal")
    probe_report = {}
    for p in PROBES:
        c = probe_cont[p]
        n = sum(c.values())
        if n == 0:
            print(f"{p:<32} {0:>7} {'—':>8} {'—':>7}  (AUSENTE do corpus)")
            probe_report[p] = dict(occurrences=0, entropy=None, modal=None, modal_frac=None)
            continue
        h = entropy(c)
        top, topn = c.most_common(1)[0]
        frac = topn / n
        show = top.replace("\n", "⏎")[:34]
        print(f"{p:<32} {n:>7,} {h:>8.2f} {frac:>6.1%}  {show!r}")
        probe_report[p] = dict(occurrences=n, entropy=round(h, 3),
                               modal=top, modal_frac=round(frac, 4),
                               distinct=len(c))

    # ---------------- B) distribuicao de exposicao ------------------------
    print("\n" + "=" * 78)
    print("B) MINERACAO — quantas vezes o corpus afirma cada fato?")
    print("=" * 78)
    dist_report = {}
    BINS = [(1, 1), (2, 2), (3, 9), (10, 99), (100, 999), (1000, 10**9)]
    for rel, counter in facts.items():
        if not counter:
            continue
        bins = {f"{lo}-{hi if hi < 10**9 else '+'}": 0 for lo, hi in BINS}
        for _, c in counter.items():
            for lo, hi in BINS:
                if lo <= c <= hi:
                    bins[f"{lo}-{hi if hi < 10**9 else '+'}"] += 1
                    break
        tot = len(counter)
        once = bins["1-1"] / tot if tot else 0
        print(f"\n  {rel}: {tot:,} triplas distintas, {sum(counter.values()):,} afirmacoes")
        print("    " + " | ".join(f"{k}x: {v:,}" for k, v in bins.items()))
        print(f"    vistas UMA unica vez: {once:.1%}")
        dist_report[rel] = dict(distinct=tot, total=sum(counter.values()),
                                bins=bins, frac_once=round(once, 4))

    # ---------------- C) top-K: a prova mais generosa ---------------------
    print("\n" + "=" * 78)
    print("C) TOP-20 — os fatos que o corpus MAIS repete (a prova mais generosa)")
    print("=" * 78)
    top_report = {}
    for rel, counter in facts.items():
        if not counter:
            continue
        top = counter.most_common(20)
        top_report[rel] = [
            dict(entidade=a, valor=b, exposicoes=c,
                 grafia=surface[(rel, a, b)].most_common(1)[0][0])
            for (a, b), c in top
        ]
        print(f"\n  {rel}:")
        for (a, b), c in top[:10]:
            print(f"    {c:>6,}x  {a} -> {b}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        docs=n_docs, gigabytes=round(n_bytes / 1e9, 3), minutes=round(dt / 60, 2),
        probe_support=probe_report, exposure_distribution=dist_report, top_facts=top_report,
    ), ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
