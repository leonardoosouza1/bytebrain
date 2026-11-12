# ByteBrain

**Byte-level language models trained from scratch on a consumer AMD GPU, plus a research track that turns
Portuguese requests into runnable Python with small, checkable parts.**

ByteBrain has no tokenizer. Its vocabulary is the 256 byte values, so any UTF-8 text (any language, code, or
binary data) is input without preprocessing and without out-of-vocabulary tokens. Everything here was trained
and measured on one AMD Radeon RX 6750 XT (12 GB, RDNA2).

The repository has two parts:

1. **Byte-LM** (`src/`, `train.py`, `overnight_loop.py`): a decoder-only byte transformer, its training loop,
   data pipeline, and the experiments that measure what a byte model learns.
2. **pycode** (`research/pycode/`, `research/codegen_calc/`): Python code generation, first with an own byte-LM,
   then as a "belt" of small learned stages (understander → planner → writer → sandbox), with hybrid code
   generation over a frozen Qwen2.5-Coder as the comparison.

Every number below comes from a logged run. Where a number was later corrected, the corrected one is shown.

---

## Highlights

| What | Result | Baseline / control |
|---|---|---|
| Byte vs word model under typo noise (4 classes) | accuracy 85.9 → 84.4 (−1.6 pp) | word model 81.4 → 68.3 (−13.1 pp), with 3.6× more parameters (508K vs 140K) |
| Scaling a byte transformer (10 MB, 28 languages + code) | 0.5M 3.27 → 3.4M 2.50 → 11M 2.26 → 25.6M 2.15 bits/byte | still falling, no plateau |
| Byte structure inside a trained 40M model | bits 5/6/7 sit at Walsh-spectrum ranks 6/4/1 of 255; a bit-5-only projection separates upper/lower case at 96–100% | same analysis on ByT5-small: ranks 4/1/2 |
| Clean training data for a Python byte-LM (26M) | 71.1% of free samples parse | raw code with docstrings 54.7%; 4× smaller model 48.0% |
| Hybrid codegen: 39-function calculator, Qwen2.5-Coder-3B q8 frozen, k=32 | **37/39** functions right on leak-free cases; `evaluate` 292/300 grammar-random expressions | an earlier "39/39" was contaminated (see below) |
| Belt understander: Qwen2.5-Coder-0.5B + LoRA (request → spec) | 97.8% in-distribution, 85.6% on paraphrases | Qwen2.5-Coder-3B few-shot: 78.8% / 74.7% |

---

## Part 1 — Byte-LM

### How it works

A compact decoder-only transformer over raw bytes (`src/model.py`):

- 256-way input and output (one logit per byte value), learned positional embeddings, pre-norm blocks, causal
  fused SDPA attention, GELU MLP, dropout.
- Default `dim=512, layers=8, heads=8, ctx=256` (about 26M parameters). Larger runs used 40M at ctx 512.
- Generation: nucleus sampling with a repetition penalty (`src/sample.py`), plus a KV cache.
- `overnight_loop.py` trains unattended: it rebuilds a filtered Portuguese corpus each cycle, keeps the best
  checkpoint by validation, and on two consecutive validation rises reverts to the best checkpoint and lowers
  the learning rate.

### Results

| Experiment | Result | Notes |
|---|---|---|
| 40M model, 1.33 GB Portuguese Wikipedia, ctx 512 | val 1.47 → 1.304 bits/byte at step 38,264 ([`overnight_journal.md`](overnight_journal.md)); 1.288 reported at convergence in [`FINDINGS.md`](FINDINGS.md) | validation stays below training loss; writes grammatical Portuguese, drifts over long spans |
| More data, same model (5 MB → 843 MB) | held-out 2.43 → 2.29 bits/byte; overfit gap +0.31 → −0.02 | |
| KV cache in generation | 157 → 3,690 bytes/s (23.5×), max deviation 2.6e-5 | |
| Post-training bit depth of the residual stream (40M) | per-channel 8-bit +0.0%, 4-bit +2.9%, 3-bit +30% loss | per-tensor collapses already at 4-bit (+355%) |
| Sparse top-k attention, L=256 (5k steps, 1 seed) | top-8 1.838 = dense 1.838 | |
| Context length 1024 (14.8M, overnight) | best val 1.437 vs 1.65 at L=256 | |
| Context law on the corpus | mutual information I(k) ~ k^−0.48, power-law fit R² 0.96 vs exponential 0.78 (k = 16…4096) | at k = 4096 still 21× above the shuffled floor |
| Forced choice between 6 capital-city candidates (PMI scoring) | 6/6 | with 12 candidates 5/12; free generation still gets them wrong |
| Bit 5 = case, in Qwen2.5 | flipping 'o'→'O' changes next-token distribution by KL 0.003; bit-5 flips average KL 1.66 vs 17.4–20.1 for other bits | measured with the sibling inference engine; motivates the byte-bit analysis here |

Coherence-guided decoding (draft K words, keep the one with the lowest word-transition surprisal `wtrans`)
raised the coherent span from 16 to 32 words with the same weights. A later audit found the metric is
circular: the decoder and the scorer use the same word bigram, and the reference corpus is the training
corpus. Treat that result as unconfirmed; `src/coherence.py` remains as a tool, not as evidence.

---

## Part 2 — pycode: from requests to runnable Python

Goal: a cheap model that writes correct Python, where correctness is decided by running the code in a
sandbox (`bwrap`, no network, no writes, cleared environment, rlimits), not by a judge model.

```
request (Portuguese)
   │
   ▼
understander  Qwen2.5-Coder-0.5B + LoRA  ──►  JSON spec (ops, formula)
   │                                          validator flags if the spec is malformed
   ▼
planner       blockaddr, ~149k params      ──►  block plan (learned address = cumsum of a boundary gate)
   ▼
writer        GRU over bytes, 13k–45k params ─► text of each function block
   ▼
assembler     rules                        ──►  one module with main()
   ▼
bwrap sandbox runs main() on probe inputs
```

### Results

| Experiment | Result | Baseline / control |
|---|---|---|
| Belt with gold spec (planner + writer + assembler + sandbox) | 179/179 tasks pass; planner 0.39 ms, writer 0.09 ms per request | |
| Fault injection into the belt | every root cause blamed matches the injected stage; validator catches missing dispatch 36/36, tree mismatch 15/15, undefined helper 48/57 | |
| Understander 0.5B + LoRA, set A / paraphrase set B | 97.8% / 85.6% | 3B few-shot 78.8% / 74.7% |
| Understander on 593 rewritten requests | 441/593 = 74.4% (calculators 138/139, formulas 303/454) | |
| Planner length generalization (trained on 1–2 units, tested on 6), 7 seeds | 0.756 ± 0.31 end-to-end; len 3/4/5 = 1.0 / 0.986 / 0.881 | seq2seq without address 0.022; trivial floor 24.7% |
| Writer size sweep (3 seeds) | d32 (13k params) solves test_a and len 3–6 at 100%, 2,108 correct functions/s | d256 (623k) 147/s |
| Hybrid codegen, calculator of 39 functions, Coder-3B q8 + per-piece selection | 37/39 leak-free; `evaluate` 292/300; with model-written tests as votes 38/39 | whole-file generation with Coder-0.5B: 0% |
| Address-based editing on the 0.5B calculator | 35/39 → 38/39; 0 regressions on 19 known fixes | |
| Persistent KV, re-prefill only the edited block (+ RoPE shift) | 0.066 s vs 1.56 s (~24×), KL 0.0023, top-1 agreement 100% | |
| Guess-and-derive for program constants (n=80) | guess + gradient refinement 0.875 / 0.725 / 0.65 (len 2/3/4) | guess only 0.54 / 0.36 / 0.26 |
| GPU syntax automaton per byte (lexer DFA + bracket/indent stacks + corpus token-pair law) | 0 false positives on 1,000 real functions; catches 83.8% of corrupted ones | |
| Code law: line ending in `:` → deeper indent | precision 1.000 / recall 1.000 on 12,321 line pairs (clean code) | raw code P 0.98 / R 0.80 |

---

## What didn't work (and why)

- **Hierarchical byte model (MEGABYTE-style).** 3.1 vs 2.2 bits/byte for the flat model at equal wall-clock.
  Patching bytes cost more capacity than it saved on this scale.
- **Self-training the Python byte-LM on per-sample grades.** Parse rate went up while the model collapsed onto
  cheap templates (`__init__` from 12% to 43% of samples, `self.post_init()` 84 times). Only population-level
  caps (8 per name, 4 per line) stopped it; with them, running samples went 15% → 34%.
- **Functional equivalence of the 26M byte-LM.** 0.7–1.1% of completions match the reference behavior, below
  the trivial `return arg0` floor (9.4%). It learns Python's shape, not its meaning.
- **Corpus "mirror" mixed into generation.** Mixing a GPU suffix-array model of the corpus into sampling looked
  like +6.3 pp in a post-hoc read; the 12-seed confirmatory run gave +1.37 pp, CI [−1.17, +3.91]. No effect.
- **Gradient refinement vs sampling.** Guess + sample beat guess + derive (0.89 / 0.80 / 0.80 vs 0.875 / 0.725 /
  0.65, p = 0.008): random proposals near the guess were as good as the derivative at about 1/1000 of the compute.
- **Short-to-long context curriculum (64 → 512).** 1.834 vs 1.719 bits/byte for fixed length.

Corrected claims kept on record:

- Hybrid codegen "39/39 on hidden seeds" was contaminated: `evaluate`'s cases came from the same 36 expressions
  in every seed, so re-ranking on them acted as an oracle. The fair result is 37/39 plus `evaluate` 292/300.
- The synth "pointer" result (67.7 vs 33.0 on unseen length 4) and the `loc_ce` 25.7 → 99.84 jump are inflated:
  the grader only checked the final output, and a "skip one line" policy already scores 24.5. They need a
  per-line re-grade before use.

---

## Hardware and stack

- AMD Radeon RX 6750 XT, 12 GB GDDR6, Navi22 `gfx1031`, run as `gfx1030` via `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- ROCm 7.2.1, PyTorch ROCm build. Measured on this card: fp16 about 1.8× fp32; bf16 about half of fp32 (no bf16
  matrix units on RDNA2), so mixed precision here means fp16 (`--amp`).
- Python for the models and experiments. Rust ports of the belt and the planner (bit-parity with the Python
  versions) live in a separate workspace and are not part of this repository.

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCR_VISIBLE_DEVICES=0 MIOPEN_FIND_MODE=2
```

---

## Build and run

### Install

```bash
git clone https://github.com/leonardoosouza1/bytebrain.git
cd bytebrain
pip install -r requirements.txt        # torch (ROCm build on AMD) + numpy
```

### Build the Portuguese corpus

The corpus is not shipped (~1.3 GB). `build_wiki_corpus.py` stream-parses a Wikipedia dump, strips markup and
keeps Portuguese prose (`is_portuguese_prose` in `src/data.py`):

```bash
mkdir -p data/dumps
wget -c https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2 \
     -O data/dumps/ptwiki-latest-pages-articles.xml.bz2
python build_wiki_corpus.py            # -> data/pt_big.txt
```

### Train (resumable)

```bash
python train.py --corpus data/pt_big.txt --ckpt-dir ckpt \
    --dim 640 --layers 8 --heads 8 --ctx 512 \
    --batch 24 --accum 4 --amp --decay-steps 50000
```

Re-running the same command resumes from the last atomic checkpoint. Add `--checkpoint` (gradient
checkpointing) to fit larger models in 12 GB, `--compile` for `torch.compile`, `--seed N` for reproducible A/B
runs, `--mem-frac F` to cap VRAM.

### Generate

```bash
python -m examples.sample --checkpoint ckpt/ckpt_best.pt \
    --dim 640 --layers 8 --heads 8 --prompt "O "
```

Use the same `--dim/--layers/--heads` as in training. Saved generations: [`examples/sample_outputs.md`](examples/sample_outputs.md).

### pycode

See [`research/pycode/README.md`](research/pycode/README.md) for the full pipeline and commands. Two entry points:

```bash
# leak-free check of a generated calculator module
python research/codegen_calc/verify_leakfree.py path/to/calculator.py --n-expr 300

# serve the belt (request -> runnable Python); needs a trained LoRA understander and planner/writer checkpoints
python research/pycode/synth/serve_belt.py --lora <lora_dir> --ckpt <ckpt_dir> --http 8080
```

Run artifacts are written under a data directory outside the repository; several research scripts still have
that location hard-coded near the top of the file and need to be pointed at your own `DATA_DIR`.

---

## Repository layout

```
src/                 model.py (ByteGPT), sample.py, coherence.py (wtrans), data.py (corpus filter)
train.py             resumable trainer (fp16, grad checkpointing, compile, quantization-aware option)
overnight_loop.py    self-correcting training loop
examples/            sampling demo + saved outputs
research/            experiments behind the results (see research/README.md)
  architecture_battery/   decoding and architecture experiments
  robustness/             byte vs word robustness
  pycode/                 Python byte-LM, GPU syntax checker, corpus mirror, synth/belt (planner, writer,
                          understander, judges, gradsearch)
  codegen_calc/           hybrid codegen with a frozen Qwen2.5-Coder (pieces, votes, leak-free verifier)
iara_core/           shared training/eval utilities for the brain experiments
results/             training metrics from runs
```

---

## Status

Research code, active. The byte-LM part is stable; the pycode belt works end to end on its synthetic task world
and is limited by the understander (74.4% on rewritten requests). Open items: re-grade the synth pointer results
per line, and lift the writer past bodies it never saw (0/1379 held-out uses today).

## License

MIT — see [LICENSE](LICENSE).
