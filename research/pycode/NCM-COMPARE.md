# NCM (Next-Concept Modeling) vs our belt — code-level comparison (#64/#65, 2026-10-30)

Source read: `github.com/HazyResearch/ncm` @ c70274273f (2026-10-14), cloned read-only to
`/media/llm-data/ext/ncm` (2961 py lines). Paper arXiv 2610.14162. Our side: `synth/blockaddr.py` (planner),
`synth/bytewriter.py` (writer), `synth/multifn.py` (multi-function programs), belt in `e2e_pipeline.py`.

## 0. What the repo contains — and what it does NOT

- Contains: tokenizer model (`models/vqvae.py`, `models/vae.py`, `models/quant.py`), generator
  (`models/next_concept.py`), eval scripts, one config per released checkpoint.
- **No training script.** The generator loss (level-weighted CE, alpha), the conditioning-code corruption of the
  generator, optimizer and step counts are NOT in the repo. Only the tokenizer's EMA codebook update and its
  vq_loss live in `quant.py:forward`. Porting = re-implement training from the paper equations.
- HF weights (`hazyresearch/ncm-checkpoints`, 8.0 GB total): sudoku/{easy,medium,hard} 102.6 MB generator +
  59.8 MB tokenizer each; tinystories 356 + 222 MB; xsum 354 + 300 MB; wmt14 481 + 646 MB; lm1b 390/1268/2901 MB
  + 598 MB tokenizer. Not downloaded (needs owner OK). `.pt` = pickle: load only with `weights_only=True`.

## 1. Side by side

| Aspect | NCM (file:line) | Ours | Consequence for us |
|---|---|---|---|
| Levels | 12 levels, lengths e.g. sudoku `1,2,4,6,9,13,18,26,37,50,67,89`, LM1B `1,8,...,128` (config `manual_levels`) | 2 levels: planner block symbols, then bytes | we have no middle levels; jump concept -> bytes in one step |
| Concept vocabulary | LEARNED codebook per level (sudoku 16 codes, LM1B 8192), `quant.py:294-300` | HAND-MADE `SYM` (op + digit, `bridge_cpu.py:115`, embedded at `blockaddr.py:55`), `OPS`/`DIG` in writer | our concepts are hardcoded; NCM finds them from data |
| How a level is coded | residual: `z_rest -= quantized` (`quant.py:517`); level k codes only what levels <k missed | planner says the whole block; writer rewrites it from scratch | no "what is still wrong" signal; matches his guess+derive idea (#24): each level = correction of the guess |
| Down/up between levels | `F.interpolate(area)` down, `linear` up (`quant.py:395-411`), learned conv only at level 0 | none (symbol -> GRU text) | — |
| Within-level decoding | ALL codes of a level in one forward (`next_concept.py:660-692`) | GRU autoregressive per symbol and per byte (`blockaddr.py:112`, `bytewriter.py:100`) | our latency ~ total length; theirs ~ number of levels (12 forwards) |
| What a fine level sees | the cumulative reconstruction of ALL coarser levels, at its own length (`quant.py:697-710`) + prompt via attention | writer sees only its own block symbol (op + digit), not neighbours nor global plan | writer is blind to context: explains planner-error -> writer-error cascade |
| Prompt | raw prefix tokens embedded by frozen encoder `wte` (`next_concept.py:555`), prefix-LM mask | spec name bytes -> planner | similar role |
| Codebook training | EMA k-means, no gradient (`quant.py:485-500`), dead-code restart option | n/a | lesson: comment at `quant.py:503`: straight-through on higher levels "diverges within ~100 steps" |
| Coarse levels forced to mean something | `fine_drop`: decoder trained on z_hat truncated at random level (`quant.py:525-531`, prob 0.5-1.0) | nothing | without it coarse codes carry no standalone meaning |
| Robustness to own errors | code corruption config (`aux.code_corruption`, LM1B: uniform rate 0-1, skip level 0); generator-side corruption only in paper | Guard57 / replay only | train writer on corrupted plans |
| Decoding tricks | LM1B: `frequency_penalty 11.5`, `adjacency_penalty 10,4,0.5`, unigram allowance; sudoku greedy T=0 | greedy | paper Gen-PPL numbers lean on decoding heuristics; sudoku is the clean number |
| Precision | BF16 mixed | fp32 / fp16 | on RX 6750 XT bf16 = half of fp32 (hwbench): port with fp16/fp32 |
| Size | sudoku generator 8L x 512 (~25M), tokenizer 4L x 256 | planner + writer d32-d128, < 1M | NCM sudoku is 25-100x bigger |

## 2. What maps to Leonardo's ideas (my reading, not tested)

- "blocos que se unem + tabela de endereçamento": NCM codebook per level = learned address table; level k index =
  which block; the residual sum = blocks joined.
- "macro e micro, local e global": level 1 (1 code) = whole-function gist; last level = per-byte detail; every
  fine level sees the global sum -> the writer would no longer be blind.
- "chuta e deriva até |Δ|≈0" (#24): residual quantization IS guess-then-correct, one level per correction.
- ns/µs loop: 12 parallel forwards instead of hundreds of byte steps; fills the card (rows = batch x level length).

## 3. Gaps / risks before porting

1. Training code missing: generator loss and corruption must be rebuilt from the paper (risk of my own bug ->
   positive control mandatory).
2. Exactness: paper says one wrong code breaks Sudoku/code. Our grade is executable + strict tests -> same risk.
3. Learned concepts lose the hand-made planner symbols that make our belt debuggable; keep a hybrid arm.
4. Repo targets CUDA; flex attention off in released configs (good for ROCm).

## 4. Validation plan (owner formulation: study, clone, compare; test before verdict)

- P0 positive control (GPU): their sudoku-hard checkpoint (162 MB) + test boards on our card must reproduce
  86.1% solved (paper Table 3). Needs owner OK to download.
- ncm64 (GPU, 3 seeds, equal budget): multiscale residual VQ over our Python function bytes (levels e.g.
  1,4,16,64,L), level-parallel generator conditioned on the spec; arms: NCM-learned, HYBRID (level 1 = our planner
  symbols, finer levels learned), BYTEWRITER baseline; same splits as multifn (test_comb, len4..len8), bwrap grade.
