# Ecosystem plan after NCM (#66-#71, 2026-10-30)

Owner direction (ledger #66-#71, his words there): slow down and architect; validate NCM weights like we did with
Qwen; catalog NCM features and transcribe them into our tests (fusion, we work below tokens); write explanatory
docs so parallel agents get full context; abstract NCM into a self-regulating ecosystem (stress, dopamine,
neuromodulators; adjust, derive, find the best path); small models looping thousands of times on the GPU ->
Rust + RX 6750 XT kernels; a wake/sleep loop like the brain (sleep = replay, synapses, short -> long memory,
derivative-driven repair).

Nothing here is a result. Each phase ends with a gate; the next phase starts only after its gate passes.

## Phase A — Knowledge base (#68). Gate: every doc cites file:line or a measured artefact for every claim about us.

Folder: `META/handbook-llm/concepts/`. One doc per topic, each with: what it is (plain words), the math,
what WE measured (number + artefact path), what failed and why, open questions, how to test it here.
1. `generation-paradigms.md` — autoregressive, diffusion LM, NCM coarse-to-fine, VAR, guess-and-derive.
2. `representations.md` — BPE tokens, bytes, block/address tables, VQ / residual VQ codebooks, our bit-structure results.
3. `liquid-and-tau.md` — CfC/LNN, tau bank, ESN, what "tau bank = CfC" meant in #54, measured numbers.
4. `neuromodulation.md` — dopamine (reward-prediction error), noradrenaline (surprise/stress, gain), acetylcholine
   (uncertainty, learning gate), serotonin (patience/time horizon); our measured results (gatilho vs escala,
   modulador multiplicativo, tese do corpo, stress learning).
5. `sleep-and-memory.md` — hippocampal replay, complementary learning systems, synaptic homeostasis, short ->
   long memory; mapped to a GPU wake/sleep loop.
6. `belt-anatomy.md` — our planner/writer/understander/judges belt, every module's input/output, each result.
7. `rdna2-runtime.md` — extends GPU-KERNELS.md: what llm-lab already has in Rust/HIP, what a small-net loop needs.

## Phase B — NCM anatomy (#66). Gate: P0 reproduces paper Sudoku-hard 86.1% +-1.5 pp on our GPU.

Weights: `/media/llm-data/models/ncm/ckpt` (8.0 GB), eval sets in `.../data`. Load with `weights_only=True`.
1. Static anatomy (file read, no compute): per-level codebook norms, utilization, pairwise distances, effective
   rank (PR); head weights per level; residual ratio Phi; parameter split encoder/quantizer/decoder/generator.
2. Inference on GPU (one process, queue slot): Sudoku easy/medium/hard and TinyStories, level-by-level decode.
3. Interventions (the Qwen method): ablate level k, swap a code, corrupt level k at rate r, freeze level 1 and vary
   the rest; measure what each level carries (Sudoku: which cells change; text: which words).

## Phase C — Feature catalog and fusion tests (#67). Gate: each fusion test has baseline row, positive control,
3 seeds, equal budget written BEFORE running (pre-run gates in bytebrain/CLAUDE.md).

Catalog = every NCM mechanism x what we have that they do not (bytes and block addresses below tokens, tau bank,
liquid integrator, relief/frequency map of defects, judges + error routing, guard, executable grading).
Each pair -> one test on our Python data. Example rows (to be finalized in Phase C):
- residual levels over BYTES (no BPE) vs NCM over tokens;
- level 1 = our hand symbols (hybrid) vs learned;
- fine level sees cumulative coarse sum (fixes our blind writer) vs current writer;
- executable grade as the training signal of the code-corruption rate;
- relief map selects which level to regenerate instead of the whole program.

## Phase D — Ecosystem spec (#69, #71). Gate: owner reads and approves the spec before Rust work.

- Modules: understander, planner (coarse levels), writer (fine levels), judges, saci-code monitor, memory.
- Signals: stress = rising error / surprise; dopamine = judge score minus expected score; uncertainty = level
  entropy. Each signal changes ONE named knob (lr, exploration temperature, which level to refine, sleep pressure).
- Wake: act, grade, store episodes in short memory (GPU ring buffer).
- Sleep: replay short memory, derivative steps on failures (guess-and-derive), consolidate to long memory
  (tau bank / codebook update), prune unused codes, then wake.

## Phase E — Rust + HIP runtime (#70). Gate: parity with the PyTorch reference (same outputs) before any speed claim.

Base: llm-lab `hip-ffi` (kernels/*.hip), `rocm-backend`, `iara-train`. Kernels needed for small nets in a loop:
batched GRU/CfC step for thousands of lanes, nearest-code (VQ) search, level-parallel attention, fused
loss + gradient for small MLPs, whole wake/sleep step as one graph. Python stays only as reference for parity.

## Order and queue

A and B start now (B1 is read-only; B2 waits for a GPU slot after 06_amendg_budget, before 07_eco58b since it is
minutes long). C after B gate. D after A + C. E after D approval; kernel inventory (A7) runs in parallel.
