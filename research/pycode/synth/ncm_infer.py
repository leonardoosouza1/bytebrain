"""NCM Phase B2/B3 (ledger #66, 2026-10-30): run the released Sudoku checkpoints on our GPU, then look inside.

Positive control (ECOSYSTEM-PLAN Phase B gate): sudoku-hard greedy must reproduce paper Table 3 solved 86.1% +-1.5 pp
with THEIR metric (scripts/eval_merge.py exact(): decoded string == reference string, n_docs 2000).

  solve  : their eval path (scripts/eval_shard.py, sudoku branch) re-implemented with safe loading:
           prefix = puzzle ids (P=91) -> net.generate(None, prefix, T=0) -> vq.idx_to_zhats -> decoder(zl[-1]) -> argmax
           metrics: solved % (exact), cell %, valid % (row/col/box), givens kept %, blanks right %, ms per batch.
  levels : what each level carries. Decode the cumulative sum z_hat after level k (k = 0..11; the tokenizer was
           trained with fine_drop, so a truncated sum is a legal decoder input) -> cell % on blanks, solved %.
           (NOT their decode_multiscales view, which decodes per-level downsampled z_levels.)
  ablate : drop ONE level k from the sum of the generated codes (post-hoc, no regeneration) -> solved / cell drop.
           OUT-OF-DISTRIBUTION: fine_drop only ever truncates a suffix, so a big drop for a middle k may mean "decoder
           breaks on this input", not "level k carries the content". Quote ms median_rest (first = MIOpen search).

Safety: NCM clone is untrusted data. torch.load is forced to weights_only=True; the data pickles go through an
unpickler that refuses every global (B1 check: puzzles/solutions are plain int lists, no GLOBAL opcodes).
omegaconf/hydra are local shims (synth/ncm_shim). Run with python -I.
Usage: ncm_infer.py --ncm-root /media/llm-data/ext/ncm --ckpt-root /media/llm-data/models/ncm/ckpt
       --data-root /media/llm-data/models/ncm/data --tasks easy,medium,hard --out DIR [--n 2000] [--bs 128]"""
import argparse
import io
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_pickle(path):
    with open(path, "rb") as f:
        return NoGlobals(io.BytesIO(f.read())).load()


def setup(ncm_root):
    sys.path.insert(0, ncm_root)
    sys.path.insert(0, os.path.join(HERE, "ncm_shim"))
    import torch
    _load = torch.load

    def safe_load(*a, **k):
        k["weights_only"] = True
        return _load(*a, **k)
    torch.load = safe_load
    return torch


def cells(t):
    return t.replace("|", "")


def valid(g):
    if len(g) != 81 or not g.isdigit() or "0" in g:
        return False
    rows = [g[i * 9:(i + 1) * 9] for i in range(9)]
    cols = ["".join(r[j] for r in rows) for j in range(9)]
    boxes = ["".join(rows[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3))
             for br in (0, 3, 6) for bc in (0, 3, 6)]
    return all(sorted(x) == list("123456789") for x in rows + cols + boxes)


def score(hyps, refs, puzzles):
    """Their exact() metric plus givens/blank split. puzzles: decoded puzzle cell strings ('_' = blank)."""
    n = len(hyps)
    out = {"n": n, "solved": sum(h == r for h, r in zip(hyps, refs)) / n,
           "cell": sum(sum(a == b for a, b in zip(cells(h), cells(r))) / max(min(len(cells(h)), len(cells(r))), 1)
                       for h, r in zip(hyps, refs)) / n,                # eval_merge.py:73 divides by zip length
           "valid": sum(valid(cells(h)) for h in hyps) / n,
           "malformed": sum(len(cells(h)) != 81 for h in hyps) / n}
    kept = right = nb = ng = 0
    for h, r, p in zip(hyps, refs, puzzles):
        hc, rc = cells(h), cells(r)
        if len(hc) != 81:                                               # misaligned: counted in "malformed" only
            continue
        for i, ch in enumerate(p[:81]):
            if ch == "_":
                nb += 1
                right += hc[i] == rc[i]
            else:
                ng += 1
                kept += hc[i] == ch
    out["givens_kept"] = kept / max(ng, 1)
    out["blanks_right"] = right / max(nb, 1)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def zhat_levels(vq, idx, skip=()):
    """Same arithmetic as quant.py idx_to_zhats (:635-663) but returns the full-length cumulative sum after every
    level, optionally leaving levels in `skip` out of the sum."""
    import torch
    z = torch.zeros(idx.shape[0], vq.levels[-1], vq.embed_dim, device=idx.device)
    sums, acc = [], 0
    for li, L in enumerate(vq.levels):
        e = vq.embeddings[li](idx[:, acc:acc + L])
        if li != len(vq.levels) - 1:
            e = vq._up_to_full(e, li, vq.levels[-1])
        e = vq._apply_quant_resi(e, li)
        if li not in skip:
            z = z + e
        sums.append(z)
        acc += L
    return sums


def run_task(torch, a, task):
    from omegaconf import OmegaConf
    from models.next_concept import NextConceptTransformer
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    torch.cuda.reset_peak_memory_stats()

    cfg = OmegaConf.load(os.path.join(a.ncm_root, "config", "eval", f"sudoku-{task}.yaml"))
    ck = os.path.join(a.ckpt_root, "sudoku", task)
    dd = os.path.join(a.data_root, "sudoku", task)
    cfg.tokenizer.vqvae.checkpoint_path = os.path.join(ck, cfg.checkpoints.tokenizer)
    tk = VQVAETokenizer.from_config(cfg.tokenizer)
    tk.vqvae = tk.vqvae.cuda().eval()
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=cfg.model).cuda()
    net.load_state_dict(torch.load(os.path.join(ck, cfg.checkpoints.generator), map_location="cpu")["model"], strict=True)
    net.eval()
    P = int(cfg.model.prefix_len)
    G = cfg.generation
    assert float(G.get("temperature", 1.0)) == 0.0, "sudoku eval is greedy"
    n = a.n or int(cfg.eval.n_docs)
    items = load_pickle(os.path.join(dd, cfg.data.test))[:n]
    refs_raw = load_pickle(os.path.join(dd, cfg.data.test_refs))[:n]
    assert len(items) == len(refs_raw) == n, (len(items), len(refs_raw), n)
    lens = sorted({len(x) for x in items})
    assert lens[0] >= P, f"puzzle lengths {lens} < prefix_len {P} (their code would pad with pad_token_id=None)"
    items = [list(x)[:P] for x in items]                     # eval_shard.py prefix(): ids[:P]
    pre = tk.pre_tokenizer
    dec = lambda ids: pre.decode(list(ids), skip_special_tokens=True)
    refs = [r if isinstance(r, str) else dec(r) for r in refs_raw]
    puzzles = [cells(dec(x)) for x in items]
    vq = tk.vqvae.vq
    nl = len(vq.levels)
    hyps, lvl_hyps, abl_hyps, ms = [], [[] for _ in range(nl)], [[] for _ in range(nl)], []
    with torch.no_grad():
        for s in range(0, n, a.bs):
            x = torch.tensor(items[s:s + a.bs], device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = net.generate(None, x, temperature=0.0, top_k=int(G.get("top_k", 0)), top_p=float(G.get("top_p", 1.0)),
                             cfg_scale=float(G.get("cfg_scale", 0.0)), cfg_null_eos=pre.eos_token_id)
            _, zl = vq.idx_to_zhats(g, return_zlevels=True)
            ids = tk.vqvae.decoder(zl[-1]).argmax(-1)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1e3)
            hyps += [dec(r) for r in ids.tolist()]
            if s == 0:
                ref_sum = zhat_levels(vq, g)[-1]
                assert torch.allclose(ref_sum, zl[-1], atol=1e-4), "zhat_levels does not match idx_to_zhats"
            for k, z in enumerate(zhat_levels(vq, g)):
                lvl_hyps[k] += [dec(r) for r in tk.vqvae.decoder(z).argmax(-1).tolist()]
            for k in range(nl):
                z = zhat_levels(vq, g, skip=(k,))[-1]
                abl_hyps[k] += [dec(r) for r in tk.vqvae.decoder(z).argmax(-1).tolist()]
    assert lvl_hyps[-1] == hyps, "after_level[11] must equal solve"
    assert abl_hyps[-1] == lvl_hyps[-2], "drop_level[11] must equal after_level[10]"
    res = {"task": task, "levels": list(vq.levels), "solve": score(hyps, refs, puzzles),
           "ms_per_batch": {"bs": a.bs, "first": round(ms[0], 1), "median_rest": round(sorted(ms[1:])[len(ms[1:]) // 2], 1) if len(ms) > 1 else None},
           "after_level": [score(h, refs, puzzles) for h in lvl_hyps],
           "drop_level": [score(h, refs, puzzles) for h in abl_hyps],
           "samples": [{"puzzle": puzzles[i], "ref": cells(refs[i]), "hyp": cells(hyps[i])} for i in range(min(3, n))]}
    del net, tk
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncm-root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--tasks", default="easy,medium,hard")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--mem", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch = setup(a.ncm_root)
    torch.cuda.set_per_process_memory_fraction(a.mem)
    os.makedirs(a.out, exist_ok=True)
    paper = {"hard": 0.861}
    for task in a.tasks.split(","):
        r = run_task(torch, a, task)
        r["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        json.dump(r, open(os.path.join(a.out, f"sudoku_{task}.json"), "w"), indent=1)
        print(json.dumps({"task": task, **r["solve"], "ms": r["ms_per_batch"], "peak_mb": r["peak_mb"]}), flush=True)
        print("  after_level solved:", [x["solved"] for x in r["after_level"]], flush=True)
        print("  after_level blanks:", [x["blanks_right"] for x in r["after_level"]], flush=True)
        print("  drop_level solved :", [x["solved"] for x in r["drop_level"]], flush=True)
        if task in paper:
            ok = abs(r["solve"]["solved"] - paper[task]) <= 0.015
            print(f"P0 {'PASS' if ok else 'FAIL'}: sudoku-{task} solved {r['solve']['solved']} vs paper {paper[task]} +-0.015", flush=True)


if __name__ == "__main__":
    main()
