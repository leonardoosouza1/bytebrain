"""Como o corpus REALMENTE diz o fato — e qual prompt e justo.

O `corpus_truth.py` mostrou que os prefixos que usavamos ("A capital do Brasil e") quase
nao existem no corpus. Um LM de bytes continua texto no estilo do corpus; cobrar um
fraseado que o corpus nao usa mede o NOSSO prompt, nao o conhecimento do modelo.

Este script inverte: dado um fato (entidade, valor), varre o corpus atras de janelas onde
os dois aparecem juntos, extrai o TEMPLATE de superficie (o que vem antes do valor) e
ranqueia. A saida e um conjunto de prompts JUSTOS — os que o corpus de fato ensina —
com o numero de exposicoes de cada um.

Tambem mede, para cada prompt candidato, a fracao de vezes que ele e seguido pelo valor
correto (`precisao do prompt`). Um prompt so e prova legitima se essa fracao for alta:
se "e a capital d" e seguido por 400 paises diferentes, ele nao identifica o fato.

Uso:
  .venv-rocm/bin/python research/corpus_phrasing.py --data data/wiki_pt
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

# (rotulo, entidade, valor) — fatos que queremos poder cobrar do modelo
FACTS = [
    ("brasil_capital",   "Brasil",   "Brasília"),
    ("franca_capital",   "França",   "Paris"),
    ("portugal_capital", "Portugal", "Lisboa"),
    ("italia_capital",   "Itália",   "Roma"),
    ("japao_capital",    "Japão",    "Tóquio"),
    ("argentina_capital", "Argentina", "Buenos Aires"),
]

WINDOW = 160          # bytes de contexto ao redor do valor
LEAD = 48             # quantos chars antes do valor formam o "template"


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def iter_texts(data_dir: Path):
    for f in sorted(data_dir.rglob("*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=2000, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if t:
                    yield t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wiki_pt")
    ap.add_argument("--out", default="research/corpus_phrasing.json")
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    # co-ocorrencia: janelas onde entidade e valor aparecem juntos
    templates: dict[str, Counter] = {k: Counter() for k, _, _ in FACTS}
    cooccur = Counter()
    value_only = Counter()

    # precisao de prompt: para cada template candidato, o que vem depois dele no corpus
    prompt_next: dict[str, Counter] = defaultdict(Counter)

    n_docs = 0
    t0 = time.time()

    for text in iter_texts(Path(args.data)):
        n_docs += 1
        if args.max_docs and n_docs > args.max_docs:
            break

        for key, ent, val in FACTS:
            if val not in text:
                continue
            value_only[key] += text.count(val)
            if ent not in text:
                continue

            for m in re.finditer(re.escape(val), text):
                lo = max(0, m.start() - WINDOW)
                win = text[lo:m.start()]
                if ent not in win and ent not in text[m.end(): m.end() + WINDOW]:
                    continue
                cooccur[key] += 1
                lead = win[-LEAD:].replace("\n", " ")
                lead = re.sub(r"\s+", " ", lead).strip()
                if lead:
                    templates[key][lead] += 1

        if n_docs % 100_000 == 0:
            print(f"  {n_docs:,} docs | {time.time()-t0:.0f}s", flush=True)

    # segunda passada barata: precisao dos melhores templates
    candidates = []
    for key, _, _ in FACTS:
        for lead, _ in templates[key].most_common(args.top):
            # usa o sufixo curto do template como prompt candidato
            for cut in (24, 32):
                p = lead[-cut:].strip()
                if len(p) >= 12:
                    candidates.append(p)
    candidates = list(dict.fromkeys(candidates))
    print(f"\nmedindo precisao de {len(candidates)} prompts candidatos...", flush=True)

    n2 = 0
    for text in iter_texts(Path(args.data)):
        n2 += 1
        if args.max_docs and n2 > args.max_docs:
            break
        for p in candidates:
            start = 0
            while True:
                i = text.find(p, start)
                if i < 0:
                    break
                nxt = text[i + len(p): i + len(p) + 24].split()
                prompt_next[p][nxt[0] if nxt else ""] += 1
                start = i + 1

    dt = time.time() - t0
    print(f"\nlido {n_docs:,} docs em {dt/60:.1f} min\n")

    report = {}
    for key, ent, val in FACTS:
        print("=" * 78)
        print(f"{key}   ({ent} -> {val})")
        print(f"  ocorrencias de '{val}': {value_only[key]:,} | "
              f"co-ocorrendo com '{ent}': {cooccur[key]:,}")
        print(f"  {'exp':>6}  template que ANTECEDE o valor")
        rows = []
        for lead, c in templates[key].most_common(args.top):
            print(f"  {c:>6,}  ...{lead!r}")
            rows.append(dict(template=lead, exposicoes=c))
        report[key] = dict(entidade=ent, valor=val,
                           ocorrencias_valor=value_only[key],
                           coocorrencias=cooccur[key], templates=rows)
        print()

    # ranking de prompts por precisao (o quanto ele determina UMA continuacao)
    print("=" * 78)
    print("PRECISAO DOS PROMPTS — um prompt so e prova se determina a resposta")
    print("=" * 78)
    print(f"{'ocorr':>7} {'prec':>7}  prompt -> continuacao modal")
    prec = []
    for p, c in prompt_next.items():
        n = sum(c.values())
        if n < 20:
            continue
        top, tn = c.most_common(1)[0]
        prec.append((n, tn / n, p, top))
    prec.sort(key=lambda r: -r[1] * (r[0] ** 0.5))
    for n, f, p, top in prec[:25]:
        print(f"{n:>7,} {f:>6.1%}  {p!r} -> {top!r}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        docs=n_docs, minutes=round(dt / 60, 2), facts=report,
        prompt_precision=[dict(prompt=p, ocorrencias=n, precisao=round(f, 4), modal=t)
                          for n, f, p, t in prec],
    ), ensure_ascii=False, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
