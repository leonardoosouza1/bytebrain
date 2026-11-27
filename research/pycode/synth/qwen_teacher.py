"""Teacher ceiling on synth2: does frozen Qwen2.5-Coder-0.5B write the body from the name? (CPU, light)

Few-shot raw completion: 4 fixed train functions, then `def NAME(`; greedy; cut at the first top-level line; strict
synth2 grade (output AND list state on 40 inputs). Lengths 1..5 units: len1/len2 from test_num/test_a, len3 from
test_b, len4/len5 new names of seen units (never in any split). Also per task: is the body canonical (synth2 lines)?

Usage: qwen_teacher.py --out FILE.json [--n 60 --threads 4]
       qwen_teacher.py --smoke --out FILE.json     (references through the same cut+grade path must score 1.0)
"""

import argparse
import ast
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import synth2  # noqa: E402
from synth2 import grade, name_of, source  # noqa: E402
from eval_samples import cut_function  # noqa: E402

MODEL = ("/media/llm-data/models/hf/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots/"
         "ea3f2471cf1b1f0db85067f1ef93848e38e88c25")
SHOTS = [[["times_4"], "sum"], [["cumsum"], ""], [["keep_gt_k"], "len"], [["sort", "add_3"], "max"]]
CANON = {f"    {l}" for ls in synth2.UNITS.values() for l in ls} | {f"    {l}" for l in synth2.FINAL.values()}


def tasks_by_length(split, n, r):
    seen = [u for u in synth2.UNITS if u not in synth2.HELD]
    shots = {name_of(u, f) for u, f in SHOTS}
    out = {"len1": [t for t in split["test_num"] if len(t[0]) == 1], "len2": split["test_a"], "len3": split["test_b"]}
    for k in (4, 5):
        out[f"len{k}"] = [[[r.choice(seen) for _ in range(k)], r.choice(list(synth2.FINAL))] for _ in range(n)]
    known = {name_of(u, f) for v in split.values() for u, f in v}
    for k, v in out.items():
        v = [t for t in v if name_of(*t) not in shots]
        out[k] = r.sample(v, min(n, len(v)))
        if k in ("len4", "len5"):
            assert not {name_of(*t) for t in out[k]} & known
    return out


def normalize(src):
    """the strict judge reads the list state through the name `xs`: rename the first parameter to `xs` (AST), so a
    correct body written with another variable name is not scored 0 by the state probe. Unparseable -> unchanged."""
    try:
        tree = ast.parse(src)
        fn = tree.body[0]
        old = fn.args.args[0].arg
    except (SyntaxError, ValueError, IndexError, AttributeError, RecursionError):
        return src
    if old == "xs" or any(isinstance(n, ast.Name) and n.id == "xs" for n in ast.walk(tree)):
        return src
    fn.args.args[0].arg = "xs"
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id == old:
            n.id = "xs"
    return ast.unparse(tree) + "\n"


def canonical(src):
    return all(l in CANON for l in src.split("\n")[1:] if l.strip())


@torch.no_grad()
def generate(model, tok, prompts, max_new, batch=8):
    """greedy, left padding with attention mask (HF derives positions from the mask); stops when every row has a
    top-level line after its function."""
    outs = []
    for c in range(0, len(prompts), batch):
        chunk = prompts[c:c + batch]
        enc = tok(chunk, return_tensors="pt", padding=True)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                           stop_strings=["\ndef ", "\nclass ", "\nprint", "\nif "], tokenizer=tok)
        for row in g[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    split = json.load(open(f"{synth2.D}/splits.json"))
    sets = tasks_by_length(split, a.n, random.Random(7))
    fewshot = "".join(source(u, f) + "\n" for u, f in SHOTS)
    res = {"model": MODEL, "shots": SHOTS, "n": a.n}
    if a.smoke:                                  # judge path: reference continuation must survive cut + grade
        for k, ts in sets.items():
            srcs = [[cut_function(f"def {name_of(u, f)}(" + source(u, f).split("(", 1)[1] + "\nprint(1)\n")[0]]
                    for u, f in ts]
            ys = [[normalize(s[0].replace("xs", "ys"))] for s in srcs]     # renamed variable must still score 1.0
            res[k] = {"ref": sum(s[0] == 1.0 for s in grade(ts, srcs)) / len(ts),
                      "ref_as_ys_normalized": sum(s[0] == 1.0 for s in grade(ts, ys)) / len(ts),
                      "ref_as_ys_raw": sum(s[0] == 1.0 for s in grade(ts, [[s[0].replace("xs", "ys")] for s in srcs])) / len(ts)}
        print(json.dumps(res))
        json.dump(res, open(a.out, "w"), indent=1)
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    for k, ts in sets.items():
        t0 = time.perf_counter()
        heads = [f"def {name_of(u, f)}(" for u, f in ts]
        gen = generate(model, tok, [fewshot + h for h in heads], 60 + 50 * int(k[3:]))
        raw = [cut_function(h + g)[0] for h, g in zip(heads, gen)]
        srcs = [[normalize(s)] for s in raw]
        sc, out_only = grade(ts, srcs), grade(ts, srcs, strict=False)
        res[k] = {"n": len(ts), "strict_pass": round(sum(s[0] == 1.0 for s in sc) / len(ts), 3),
                  "output_only_pass": round(sum(s[0] == 1.0 for s in out_only) / len(ts), 3),
                  "renamed_param": round(sum(a != b[0] for a, b in zip(raw, srcs)) / len(ts), 3),
                  "mean_score": round(sum(s[0] for s in sc) / len(ts), 3),
                  "canonical": round(sum(canonical(s) for s in raw) / len(ts), 3),
                  "wall_s": round(time.perf_counter() - t0, 1),
                  "fails": [s[0] for s, x in zip(srcs, sc) if x[0] < 1.0][:4]}
        print(json.dumps({k: {x: y for x, y in res[k].items() if x != "fails"}}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
