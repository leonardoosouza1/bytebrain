# FASTGPU — stacked-ensemble trainer for liquid13 (ledger #61)

Leonardo (#61, verbatim): "vale a pena rever o que foi feito na gpu para desfazer e fazer corretamente, pois acho que vc
capou tanto a gpu que ficou fraca, por isso demora tanto" / "então vc já achou o problema e não resolve? no saci trader a
gente fez kernels de gpu e rodava em 99% da placa a 200w, então vc pode avaliar e fazer o mesmo...".

Files (new; no existing synth/ file was edited): `synth/fastgpu.py`, `synth/fastgpu_kernels.py`, this file.
Bench (in hold/, not run): `/media/llm-data/universe-runs/bytebrain-pycode-20261022/gpuq/hold/06a_fastgpu_bench.sh`.
Background: `evolution/03-GPU-TIME-AUDIT.md` (liquid13 = 175 sequential tiny runs, ~1 % of compute, 84 MB VRAM, 117 min).

## 1. What it does

`fastgpu.py run` trains M = seeds x lrs liquid13 Planners of one cell (gru or cfc) as one batched model in one process.
Each member is the same computation as `liquid13.py run` for that seed and lr:

| piece | how it matches liquid13.train |
|---|---|
| init | `torch.manual_seed(seed); liquid13.Planner(arm, size)`, the same call; parameters copied into row j of a flat [M, P] leaf |
| data | `random.Random(seed + 100)`, 48 x `randrange` per step, same order; train set encoded once, gathered on device. The per-batch padding of the original is reproduced: bytes past the member's batch length are zeroed before each conv (= zero padding in the original), decoder steps past its length have target `<pad>` (ignored) |
| loss | per-member mean CE with `ignore_index=0`, summed over members (the parameters are disjoint, so each member gets only its own gradient) |
| clip | per-member `g * min(1, 1/(norm + 1e-6))`, as `clip_grad_norm_` |
| AdamW | per-member lr schedule (warmup 50 + cosine to 10 %), betas .9/.999, eps 1e-8, wd .01, in torch's single-tensor update order; scalars computed in double on the host, as torch does |
| eval | the original liquid13 code (`evaluate`, `saturation`, `e2e`, `boundaries`) on each member, unstacked into a real `liquid13.Planner`. Greedy decoding of the eval chunks runs once for all members on the stacked model, and liquid13's graders read it from a per-member cache (`--eval stacked`; `--eval single` uses the member net's own greedy) |

Output: `DIR/<world>/<arm>_lr<lr>_s<seed>.json` + `.log`. These have the same names and fields as liquid13's, so
`liquid13.py report` reads them unchanged. Extra fields: `trainer`, `mode`, `cfc_kernel`, `stack_members`,
`stack_train_wall_s`, `greedy_cache_miss`. `train_wall_s` is the stacked wall divided by M.

## 2. Where each speed-up comes from

1. **Stacking (biggest lever, `--mode eager`).** One liquid13 step is about 500 tiny kernel launches: encode, 7 decoder
   steps on synth2 (30-50 on expr/dispatch), backward, and AdamW over 19 tensors. Measured on the GPU (10-27):
   9.7 ms/step for gru synth2 (14.5 s / 1500 steps). That is ~20 us per launch, so the step is bound by Python and
   launches, not by compute. Stacked, the step issues about the same number of launches (one bmm per linear for all M
   members, AdamW on one [M, P] tensor = 6 kernels), and each launch does M x more work.
2. **`--mode graph`.** The whole train step (forward, backward, clip, AdamW) is captured once as a HIP/CUDA graph and
   replayed each step. Python, autograd bookkeeping and launch overhead go away. Data indices, lengths and per-step
   AdamW scalars are copied into static buffers before each replay. Shapes are fixed at the global max (synth2 L 47,
   T 7). Warm-up steps run on a side stream, and the parameters and AdamW state are restored afterwards, so warm-up
   does not train anything.
3. **No per-step `loss.item()` sync.** Losses stay on the device ([steps, M]) and are fetched once.
4. **Convs as im2col + bmm.** No MIOpen call, so the step is graph-capturable and grouped per member.
5. **cfc: f|g|h in one GEMM + the fused Triton mix** (`--cfc-kernel triton`, `fastgpu_kernels.py`, adapted from
   saci-trader `kernels/fused_cfc.py`). It replaces the 7 forward + ~12 backward elementwise kernels per decoder step
   with 1 + 1.
6. **Eval greedy stacked.** 7 splits x 1-3 chunks of 256, one decode for all M members.

## 3. CPU parity (measured 10-29, GPU hidden, 4 threads, synth2, 200 steps)

File: `/media/llm-data/universe-runs/bytebrain-pycode-20261022/fastgpu/parity_cpu_200.json`. Members per arm: seeds 0,1
x lr 3e-3, 1e-2. Each is compared with `liquid13.train` for the same seed and lr.

| check | gru | cfc |
|---|---|---|
| init tensors bit-identical (4/4 members) | yes | yes |
| batches bit-identical at steps 0, 1, 100, 199 (all members) | yes | yes |
| loss rel. diff at step 0 | 0 / 1.4e-7 | 0 |
| max loss rel. diff, steps 0-9 | <= 2.1e-7 | <= 2.5e-7 |
| first step with rel. diff > 1e-4 | 26-53 | 26-56 |
| final loss (mean of last 100) rel. diff | 3.7-12 % | 6.9-70 % |
| eval max abs diff vs reference (any split, pass1/block_exact) | .03-.28 | .01-.03 |
| stacked greedy == single greedy on the same stacked weights | yes (4/4) | yes (4/4) |
| **control: liquid13.train vs itself, threads 1 vs 4 (s0, lr 3e-3)** | final 7.7 %, max per-step 35 % | final 3.9 %, max per-step 49 % |
| 20-step smoke (before divergence): final loss rel. diff | <= 1.4e-7 | <= 1.4e-7 |

What these numbers show:

- **The computation is the same.** Agreement is at rounding level (1e-7) for the first 25-55 steps. The eval decoder
  (stacked greedy) reproduces liquid13's greedy exactly on the same weights.
- **The requested "final loss within 1e-4 relative" is not achievable, not even by liquid13 against itself.** Running
  the same liquid13 code with a different thread count changes only the float summation order, and that alone moves
  the 200-step final loss by 3.9-7.7 %. These small nets amplify a 1-ulp difference exponentially once lr peaks
  (warmup ends at step 50). Batched GEMM (bmm), the im2col conv and the fused f|g|h GEMM sum in a different order than
  addmm / conv1d, so after step ~30 the stacked member is a different run, just as a different thread count is.
  The divergence of the stacked members from the reference is the same size as the control's.
- Bit parity on GPU is impossible for the same reason. Even liquid13 on GPU vs liquid13 on CPU differ (10-27: the GPU
  smoke gave len6 .6825 vs CPU .645 for gru seed 0).

CPU speed is not the target. 4 stacked members took 4.9 s vs 4 x 2.1 s, i.e. 1.7x, because the CPU is compute-bound.
Triton kernel in the interpreter (`TRITON_INTERPRET=1 fastgpu.py kerneltest`): forward max abs diff 4.2e-7, backward
1.2e-6 vs the torch op sequence: PASS.

## 4. PRE-REGISTERED GPU tolerance (written 10-29, before any GPU number of fastgpu.py exists)

Equivalence on GPU (bench step P; `parity_gpu_*.json`) = all of:

1. Init tensors bit-identical and batches bit-identical at the checked steps, every member.
2. Loss rel. diff over steps 0-9 <= 1e-5 for every member. CPU gave <= 2.5e-7; GPU kernels may round differently,
   so 40x headroom.
3. First step with rel. diff > 1e-4 >= 15 for every member. CPU gave 26-56.
4. After the divergence point, per-member numbers are compared only as a distribution, never seed by seed. The full
   bench run (21 members, 1500 steps, steps A/B) is compared with the recorded liquid13 GPU run
   (`liquid13/full/synth2`, same seeds and lrs). Per lr, the paired-by-seed mean difference of len6 block_exact must
   have a 95 % CI (t 2.447, n 7) that contains 0, and test_a mean >= .99. If an lr fails, the result is NOT treated as
   equivalent: first check for an own bug, then run the eager/graph cross-check.
5. Graph mode vs eager on GPU: criteria 1-3 vs liquid13 as well. Triton vs torch mix: criteria 1-3.
6. GPU control (`control_ref_vs_ref`: liquid13.train run twice on the GPU) is reported. If the GPU is
   non-deterministic, that is the noise floor.

Added 10-29 after the independent review, still before any GPU number of fastgpu.py exists:

7. `eval_stacked_greedy_vs_single_greedy_equal` is True for every member of every parity file. This is a gate: the
   A/B runs use `--eval stacked` (default), and that is valid only because criterion 7 shows the stacked greedy
   gives the same eval as liquid13's own greedy on the same weights, for the same mode and kernel. If 7 fails for a
   mode/kernel, a run that feeds a verdict must use `--eval single` with it.
8. Isolation (`isolation` block of each arm in each parity file; `fastgpu.isolation_checks`; same mode/kernel as
   the file). These are the real guard against cross-member leakage. Criteria 2-3 compare against liquid13 only
   until the runs diverge (~step 30) and cannot see a global (cross-member) grad clip at all: at step 0 every
   grad norm is < 1, so clip is a no-op. Each check uses the trainer's own `loss_grad` / `clip_` / `adamw_`:
   - a. member A = (seed 0, lr 3e-3) stacked beside B = (seed 0, lr 0), and in a second run beside B = (seed 0,
     lr 1e-2). After 30 steps, A's weights and per-step losses are bit-identical (`torch.equal`). On the GPU only,
     if not bitwise, a fallback max rel diff <= 1e-6 is accepted (weights |a-b|_inf / |b|_inf, losses
     elementwise). The json records which one applied.
   - b. the lr-0 member is bit-equal to its init.
   - c. the step-0 gradient of each member of a 2-member stack equals a single liquid13 run's gradient on the same
     batch, before and after clip, rel L2 <= 1e-6. CPU gives 2.0-3.0e-7, so the GPU headroom is only ~3x, and a
     GPU fail here must first be compared with a GPU single-vs-single control before it is called a bug.
   Proof that the checks bite, CPU 10-29 (mutants applied by monkeypatch, `review/mutants_iso_{gru,cfc}.json`):
   a global clip fails (a) (A weight diff 9.1e-4 gru, 1.1e-3 cfc). A mean over the stack instead of a sum passes
   (a) and (b), because Adam is almost scale invariant and both runs have M = 2, but fails (c) (rel L2 0.5). The
   correct code passes a, b and c.
9. Kernel test (`fastgpu.py kerneltest --device cuda`) exits 0.

Criterion 4 is weak. With n = 7 and t = 2.447, after the divergence point a paired member is effectively an
independent run. The CI half-width is then about 2.447 x sqrt(2) x sd_seed / sqrt(7). From the recorded
`liquid13/full/synth2` seed spread this is: gru lr 1e-3 2 pp, 3e-3 48 pp, 1e-2 54 pp (len6 is bimodal across seeds);
cfc 1e-3 0.2 pp, 3e-3 10 pp, 1e-2 19 pp (the review's estimate was ~14 pp). It only catches large drops, and for
gru lr >= 3e-3 almost nothing. It cannot certify equivalence. Isolation (8) and criteria 1-3 are the real guard. It needs exactly n = 7
(t 2.447 is the n = 7 quantile): any other n is FAIL. Criterion 6 has no threshold. It passes if the control
exists with finite numbers, because a control with an empty log means no verdict.

The bench summary (`gpuq/.../06a_fastgpu_bench.sh`) prints PASS/FAIL for 1, 2, 3, 4, 6, 7, 8a-c and 9 per file,
arm and member (5 = the same checks on the graph/triton files), then `FASTGPU_GATE PASS|FAIL`. `--mode graph` /
`--cfc-kernel triton` / `--eval stacked` go into a battery only after FASTGPU_GATE PASS.

Not changed by this file: verdicts already issued on liquid13 runs. A battery switched to fastgpu is a new run, and its
header must say so.

## 5. Expected GPU gain (arithmetic, not measured)

FLOPs per member-step (synth2): about 6 x 150 k params x 48 x 7 steps ≈ 0.30 GFLOP, plus the encoder.

| mode | step for 21 members | per member-step | train of one arm's grid (21 x 1500 steps) | vs old (21 x 14.5 s = 305 s) |
|---|---|---|---|---|
| old (measured) | — | 9.7 ms | 305 s | 1x |
| eager stacked | 10-20 ms (launch-bound, ~1.2x the ops) | 0.5-1 ms | 15-30 s | 10-20x |
| graph stacked | 2.5-5 ms (~500 kernels x 5-10 us) | 0.12-0.24 ms | 4-8 s | 40-80x |

- **Eval/grading becomes the floor.** liquid13's graders (strict bwrap grading + 3 writer e2e) took ~3.3 s per member
  in the CPU smoke. That is ~70 s for 21 members, so one arm's grid goes from ~6-9 min to ~1.5-2 min, and liquid13's
  full 117 min to ~15-25 min. Next lever: run the graders in parallel CPU processes (not built here).
- **Utilisation, said plainly.** Even graph-mode stacking of 21 members of a 150 k net is ~6 GFLOP per 3 ms step
  ≈ 2 TF/s ≈ 15 % of FP32 peak. 99 % / 200 W like saci needs ~5-10x more members per launch: all arms x all lrs x
  seeds of a battery in one process, or several stacked processes at once. The trainer supports any M; the bench
  logs W, busy % and MCLK so the next step can be sized from measured numbers.
- **cfc fused mix.** Saves ~17 launches per decoder step, ~119 per step on synth2. Worth ~10-20 % in eager mode,
  ~0-10 % under graphs (launch cost already gone).
- **units q12 (3.3 M transformer, 25 % of peak at batch 48 fp32).** Threads 2 vs 8: ~0 expected (GPU-bound train).
  bf16 autocast: RDNA2 has no matrix cores, so packed bf16 gives at most 2x on GEMMs and less on attention/softmax;
  expected 1.2-1.6x. Batch 96-192: better GEMM occupancy, expected +20-40 % units/s. A batch other than 48 is a
  different recipe (equal-FLOPs design of units.py): it needs its own registration before any result use. bf16 needs
  a parity check (final pass@1 within seed noise) before use.

## 6. How to switch a liquid13 battery to the new trainer (only gru/cfc, worlds synth2/expr/dispatch)

Replace each 7-seed loop of one arm:

```
for lr in 1e-3 3e-3 1e-2; do liquid13.py run --device cuda --world synth2 --arm $arm --lr $lr --seeds 0,1,2,3,4,5,6 --out $O; done
```

with ONE process:

```
fastgpu.py run --device cuda --world synth2 --arm $arm --seeds 0,1,2,3,4,5,6 --lrs 1e-3,3e-3,1e-2 \
    --mode graph --cfc-kernel triton --mem-frac 0.5 --threads 2 --out $O
```

`expr`/`dispatch`: same command with `--world expr|dispatch --lrs 3e-3`. Copy or reuse `$O/writers` (the e2e writer
cache) as before. Then `liquid13.py report --out $O` works unchanged. Existing per-seed files are skipped
(`--force` retrains).

Not covered yet: ltc, lstm, stress*. These fall back to liquid13.py. Porting each is the same pattern; stress2-4 also
need their gate/penalty terms, and every port gets the parity of §3-4 first. Use `--mode graph` only after bench step P
passes for graph mode; otherwise use `--mode eager`.
