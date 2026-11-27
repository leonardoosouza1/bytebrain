# 03 — GPU time audit (pycode queue, 10-22 → 10-29)

Ledger #60 (Leonardo, verbatim): "...e também a demora que leva, pois 1h para um teste em gpu para algo pequeno é meio
estranho". Earlier: "tem algo de errado, se tem algo rodando está muiito leve... se a gpu tem margem pode rodar mais
coisas em paralelo", "e gpu ainda tem potencia sobrando, acho que tem algum gargalo", "ai tu também me quebra, rodar 2
threas apenas", "não sei pq vc usar o llma.cpp sendo que temos um projeto em rust que roda modelos".
10-29 (via coordinator): "vale a pena rever o que foi feito na gpu para desfazer e fazer corretamente, pois acho que vc
capou tanto a gpu que ficou fraca, por isso demora tanto".

Method: READ-ONLY. Nothing was run on the GPU (eco58 is running). Sources: `gpuq/runner.log`, `gpuq/done/*.{sh,log}`,
`q7.log`, `units_addr/units_*.json` (logged `flops_with_attn`, `train_wall_s`, `decode_wall_s`, `max_mem_gb`),
`liquid13/full/*/*.json` (`train_wall_s`, `total_wall_s`, `max_vram_mb`), `eco58/qwen_r*.log` + `qwen_s*_r*.jsonl`,
`selftrain7/*.log`, `last -x`, `pp_dpm_mclk`, `pp_od_clk_voltage`, `xrandr`, the code in `synth/`.
Tags: **[measured]** = number read from a log/json; **[estimate]** = arithmetic from measured numbers + stated
assumptions; **[unknown]** = needs a GPU probe (designed in §6, not run).

Card reference: RX 6750 XT, 40 CU / 2560 lanes. FP32 peak = 2560 × 2 × f_sclk → **12.3 TFLOP/s at the 2400 MHz cap**,
14.7 at 2880 (the OD max; sustained stock boost is lower, ~2.6 GHz [estimate] → ~13.3). bf16/fp16 packed ≈ 2× that
in theory (no matrix cores on RDNA2). Memory: **419 GB/s at MCLK 1124**, **168 GB/s at MCLK 456** (stuck when the
monitor is at 200 Hz). At the time of writing `xrandr` shows **2560×1080 @ 200.01 Hz active** → eco58 is running in
the slow-memory state right now [measured: xrandr `200.01*`; mclk under load not sampled].

---

## 1. Every GPU job found, with utilisation

| job (date) | wall | what it computed | useful work | utilisation |
|---|---|---|---|---|
| **q12 units_addr s0+s1** (10-27 12:56→14:49) | 113 min / 6 runs (17-21 min each) [measured q7.log] | ByteGPT d256×4L×4H, 3.34 M params, ctx 512, batch 48, 3000 steps, fp32; eval at 5 milestones × 4 splits × (k=4 sampled + greedy) on 200 prompts | 1.63e15 FLOP/run (logged `flops_with_attn`); train 532-545 s → **3.05 TF/s** | train **25 %** of FP32 peak; over whole wall (1076 s) **12 %**. Eval decode ≈ 30-40 % of wall (k=4 decode alone 186-231 s on 3 splits; greedy + test_len4 not logged separately) |
| **07_q12_seed2** (10-27 16:49→18:25) | 96 min / 4 runs (24 min each) [measured runner/log] | same recipe, seed 2 | 1.63e15 FLOP/run; train 900-915 s → **1.78-1.81 TF/s** | **15 %**. Same code/recipe, **1.7× slower than s0/s1** — see cause R4 |
| units addrrk s0 (10-23, older queue) | train 6234 s [measured json] | same recipe | 1.63e15 FLOP | **2 %** (0.26 TF/s). 11× slower than s1; cause [unknown] (most likely another GPU process at the same time, the old `rocm-smi %` busy-wait guard; not verifiable now) |
| **10_liquid13** (10-27 14:49→16:46) | **117 min** [measured runner.log] | 175 seed-runs: 5 arms (gru/cfc/ltc/lstm/stress) × 7 seeds × {synth2 3 lrs, expr, dispatch}; ~150 k params, hidden 84-110, batch 48, 1500-2000 steps; 35 python processes, seeds sequential inside each | sum `train_wall_s` 6051 s, sum `total_wall_s` 6379 s [measured]; ~11 min of process start/baselines/report | per seed ~22-90 s → 13-45 ms/step. FLOPs/step ≈ 6 × 150 k × 48 × ~40 timesteps ≈ 1.7 GFLOP [estimate] → **~0.1 TF/s ≈ 1 %**. VRAM **84 MB = 0.7 %** of 12 GB [measured `max_vram_mb`] |
| **eco58 gpu_smoke** (10-27 18:25→18:32) | 7 min | all phases, 1 seed, tiny sets | — | — |
| **eco58 p0** (18:34→18:46) | 12 min | positive controls: 0.5B understander regenerations b1 + batched on 353 requests, chain base nets | — | batch-1 HF decode, see q7 eval row |
| **eco58 u0** (18:46→18:50) | 4 min (`train_s` 237) | 0.5B LoRA 150 steps, peak 2.72 GB | — | — |
| **eco58 round r** (r0 18:50→19:51, r1 19:51→20:43) | **61 / 52 min per round** | belt 1 min, **qwen judge 47 / 40 min**, sonnet 7 / 6 min (GPU idle), train 6 / 5 min | judge: 144 prompts/round; 34 batches logged, **131 s mean per batch of 8**, every batch OOM'd at 8 and was split 4+4 [measured qwen_r*.log] | see §1a: judge ≈ **3-6 %** of memory bandwidth, ≈ 4 % of compute |
| eco58 qwen r2 | killed at 21:19 by the 21:21 shutdown (s6 had 32/48) | | | |
| **q7 arms** (10-27 09:40→12:51, 4 arms) | **47-49 min per arm** [measured q7.log] | 0.5B LoRA (8.8 M trainable) 523 steps, batch 32 micro 4 → `train_s` 1072 (≈22 min); then belt + 2 eval sets, greedy **batch 1** (`ms_median` 1891 ms/item, 174-179 items per set) ≈ 25 min | eval decode: ~60 output tokens/item in 1.9 s → ~32 ms/token on a 0.99 GB model → ~31 GB/s [estimate] | eval **≈ 7 %** of bandwidth; train FLOPs not estimable (sequence length not logged) |
| q7 labels (10-26 22:40→23:16) | 36 min (`gen_s` 2333) | 587 requests × k=8 samples, 0.5B | — | [unknown] |
| eco58 (10-29 12:38 →) | running | build (CPU + Sonnet) as of 12:40 | — | — |

Not audited (no full GPU run found, only smokes or CPU): judge57, interp55, moe56, sci56, relief53. bytewriter18 /
blockaddr have result jsons from earlier queues without a runner log; skipped.

### 1a. The eco58 judge in numbers (the "1 h for something small")

- Per round: 144 prompts, ~2.8 k-char RULE + 0.2 k role + ~1.5 k-char evidence ≈ **1.3-1.9 k tokens per prompt**
  [estimate; design doc agrees]. Outputs: mean 280 chars ≈ **80 tokens**, max 1065 chars ≈ 300 tokens [measured].
- Batch of 8 → always `qwen_oom_split` (SDPA math kernel materialises [B, 16 heads, T, T]; eco58.py:765-773) → two
  left-padded halves of 4, each decoding until its **longest** member stops (`--qwen-max-new 400`, eco58.py:1676).
- 131 s per 8 prompts. If each half runs ~150-300 steps, that is **~0.2-0.45 s per decode step** [estimate].
  Floor for one decode step of a 6.17 GB bf16 model: 6.17 GB / 419 GB/s = **15 ms** (37 ms at MCLK 456).
  → the judge runs **~5-30× above the hardware floor**. 196 % CPU at an `OMP_NUM_THREADS=2` cap and ~110 W of 200 W
  point at a **host-bound** loop (Python + HF `generate` per-token overhead on 36 layers, two capped threads), not at a
  weak GPU. Exact split between host overhead, MCLK state and padding waste is **[unknown]** → probe J in §6.
- Useful tokens: 144 × 80 = 11.5 k generated tokens per round in ~2800 s = **4 tok/s**. A 3B model on this card can
  stream ~25-60 tok/s per sequence and several hundred tok/s batched [estimate from the 15-37 ms floor].

---

## 2. Root causes, ranked by wall time lost (10-26 → 10-29)

| # | cause | time lost [estimate] | evidence / code |
|---|---|---|---|
| R1 | **Queue does not survive a shutdown/reboot.** Shutdown 10-27 21:21 killed eco58 in qwen r2; the runner was restarted only 10-29 12:38. Machine was up 10-28 05:04-11:32, 11:32-20:42 and 10-29 06:44-12:38 ≈ **21.5 h of uptime with the queue dead**. On 10-27 the shutdown at 00:07 also killed q7b; that time q7c was relaunched 5 min after the 09:34 boot (no uptime lost). | **~21 h** calendar | `last -x`; runner.log has no entry between 18:25 (10-27) and 12:38 (10-29). Whether something else used the GPU on 10-28 was not checked. |
| R2 | **One GPU job at a time, seeds/arms sequential, on jobs that use 1-25 % of the card.** liquid13: 175 tiny runs back to back, 84 MB VRAM each. q12: 12 runs of 3.6 GB back to back. | liquid13 ~95 of 117 min; q12 ~1.5-2 of ~4 h | runner.sh (`bash $Q/done/$b.sh`, one at a time); 10_liquid13.sh loops `for lr … for arm …` with `--seeds 0..6` sequential inside; 07_q12_seed2.sh `for u in …` sequential |
| R3 | **HF `generate` token-by-token for the 3B judge** (host-bound, padded halves, OOM split). | ~35-40 min per eco58 round × 4 rounds ≈ **2.5 h per eco58 run** | eco58.py:756-774 (`QwenJudge.ask`), :1255 (batch loop), :1675-1676 (batch 8, max_new 400) |
| R4 | **MCLK stuck at 456 MHz (monitor at 200 Hz)** — 2.5× less bandwidth; hits decode and eval. q12 s2 ran 1.7× slower than s0/s1 with the same recipe (1.8 vs 3.05 TF/s), consistent with this but **not proven** (mclk was not logged). Monitor is at 200 Hz right now. | q12 s2: ~38 min of 96; eco58 now: up to ~2× on the judge | units_addr2d_s2.json vs _s0/_s1; `xrandr` 200.01* now; gpu_tune.sh comment (apply) |
| R5 | **Tiny models are launch-bound**: per-timestep Python loop, batch 48, `loss.item()` sync every step, CPU-side batch building every step. | most of liquid13's 6051 s train | liquid13.py:721 (`for t in range(y_in.shape[1])`), :830 (python batch draw), :833 (`losses.append(loss.item())`) |
| R6 | **Batch-1 greedy eval of the 0.5B** (chosen for exact agreement with cached raws). | ~25 min of every 48-min q7 arm; eco58 p0 12 min | student_understander.py:14 (eval batch 1); eco58 p0 measured left-pad batch = 172/174 vs 174/174 b1 |
| R7 | **Eval at 5 milestones × 4 splits × (k=4 + greedy)** for every units run. | ~6-8 min of each 18-24 min q12 run | units.py:63-64 (SPLITS, MILESTONES), :493-495 |
| R8 | **Small micro-batch in LoRA training** (micro 4 → 8 serial fwd/bwd per step at 2.7 GB peak). | part of the 22 min/arm train (not quantifiable without a probe) | student_understander.py:118-119, :226 |
| R9 | **fp32 everywhere for the small nets** (no autocast) and SDPA math path on gfx1031. | ≤1.5× on units train [estimate, unverified] | units.py:446 (net in fp32), src/model.py:61 |
| R10 | **2-thread cap** (`OMP_NUM_THREADS=2`, `--threads 2`). Matters where the host is the bottleneck (judge at 196 %). | [unknown] for the judge; ~0 for GPU-bound units | eco58.sh export, eco58.py:1688; 10_liquid13.sh, 07_q12_seed2.sh |
| R11 | GPU idle during Sonnet phases of eco58 (~7 min/round) and during CPU build. | ~30 min per eco58 run | eco58.sh step order |
| R12 | `mem_frac` caps: 0.8 makes batch-8 judge OOM (but 3B weights + math-SDPA would OOM anyway at 12 GB); 0.5 in units is not binding (3.64 GB used). | small (the OOM'd prefill attempt per batch) | eco58.py:746, units.py:581 |
| R13 | Queue polling `sleep 60` (runner, waitgpu, waitload). | ≤1-2 min per job | runner.sh, eco58.sh `waitgpu` |
| R14 | Dataset/corpus rebuild per process (units `corpus(unit)`, liquid13 world build ×35 processes). | ~11 min of liquid13 (total − train), ~1 min per units run | units.py:443; liquid13 total_wall − train_wall |

---

## 3. Hardware caps vs software caps (answer to 10-29)

What `gpu-tune.service` (`bytebrain/research/gpu_tune.sh apply`) does [coordinator measured 10-29; confirmed
`pp_od_clk_voltage`: SCLK 500/2400, offset −35 mV]: SCLK max 2400 (OD max 2880, −17 %), −35 mV, power_dpm manual,
profile COMPUTE, power cap 200 W (= default = max), mclk mask 0-3, fan curve. No `HSA_CU_MASK` anywhere.

| knob | upper bound of what it can cost | what it actually costs on these jobs | verdict |
|---|---|---|---|
| SCLK 2400 vs 2880 | 17 % on **compute-bound** kernels only; vs real sustained stock (~2.6 GHz) ~8 % [estimate] | units train is 25 % of peak (mixed) → ≤ ~5-10 %; liquid13 / HF decode are host- or bandwidth-bound → **~0 %** | not the cause of "slow"; undo only if bench B shows ≥ 5 % |
| −35 mV | 0 % throughput (only matters if it causes instability) | 0 | keep |
| power cap 200 W | 0 (= stock; jobs draw 94-111 W) | 0 | keep |
| COMPUTE profile, mclk mask 0-3 | 0 | 0 | keep |
| **monitor 200 Hz → MCLK 456** | 2.5× on bandwidth-bound work | up to ~2× on judge/eval decode; plausibly q12 s2 1.7× | **undo for GPU runs (144 Hz)** — the one hardware-side state that really hurts |
| 1 job at a time | — | liquid13 uses 0.7 % VRAM, ~1 % compute; q12 25 % | **software: biggest lever** |
| sequential seeds/arms | — | 7 seeds × 5 arms of a 150 k net could share one launch stream | software |
| OMP 2 threads | — | judge host-bound at 196 % | software, probe J |
| nice 5 | ~0 when the CPU is free | 0 | keep |
| batch 48 / micro 4 / batch-1 eval | — | launch-bound loops | software |
| HF generate (vs engine) | — | 5-30× above the decode floor | software |
| mem_frac 0.5 / 0.8 | — | 0.8 → OOM split each judge batch | software (minor) |

Conclusion: the card is **not** "capped weak". The 2400 MHz cap can cost at most ~17 % on the few compute-bound
kernels and ~0 on the rest; the software choices leave **75-99 %** of the card unused. Undo list, in order:
1. Monitor at 144 Hz (or toggle mode) while GPU jobs run; verify `pp_dpm_mclk` shows `3: 1124Mhz *` under load. Gain
   up to 2.5× on decode/eval phases; ~1.7× on q12-like train if R4 is the s2 cause [unverified].
2. Software fixes in §4 (parallel/packed runs, judge path, eval batching).
3. SCLK back to stock **only** if bench B (§6) shows ≥ 5 % on a real job; expected gain ≤ 5-10 % on units train,
   ~0 elsewhere; cost: more heat (junction temperature was the reason for the tune).

---

## 4. Fixes ranked by speedup / effort

| # | fix | effort | typical job before → after |
|---|---|---|---|
| F1 | **Runner restarts at boot** (systemd user unit / `@reboot` that relaunches `runner.sh`; every phase already resumes from files). Ask Leonardo first: auto-start GPU work at boot may not be wanted. | 10 min | eco58 10-27: lost **~21 h** of uptime → 0 |
| F2 | **Monitor 144 Hz during runs** + log `pp_dpm_mclk` at job start (abort/warn if `456 *` under load). | 0 | judge round 47 min → **~25-35 min** if MCLK was stuck [estimate]; q12 s2-type run 24 → 18 min |
| F3 | **Pack tiny runs: N processes in parallel** (no code change): liquid13 runs 7 seeds as 6-7 processes × 2 threads (≤ 12 of 16 threads, ~0.5 GB each incl. HIP context ≈ 3.5 GB). Launch-bound → near-linear until CPU cores run out. | 30 min (queue script) | liquid13 **117 → ~25-30 min** [estimate: 6051 s train / ~5 effective] |
| F4 | **Stacked ensemble** for tiny nets: all seeds × arms of the same cell in one module (`torch.func.stack_module_state` + `vmap`, or grouped weights `[S, H, H]` with `bmm`); one python loop drives 35 models. Also: precompute batches on GPU once, log loss every 50 steps (drop per-step `.item()`). | 1 day + Opus review + positive control (per-seed numbers identical to the sequential run within float tolerance) | liquid13 117 → **~8-15 min** [estimate: per-step cost ~1.3-2× one model, 35 models per step] |
| F5 | **q12-type (3.3 M transformer)**: 2 processes at once (2 × 3.64 GB = 7.3 GB < 9.6 GB = 80 %), bf16 autocast (halves activations → 3 at once), evals only at 1500 + 3000 for non-headline splits. | 1 h scripts; bf16 needs a parity check (final pass@1 within seed noise on 1 seed) | 12 runs: measured ~18 min/run (good MCLK) → **~3.6 h serial → ~1.5-2 h** (2 concurrent at ~1.6× throughput [unverified], −30 % eval). Seeds of one arm could be vmapped, but activations dominate memory (3.6 GB/model) so stacking does not beat 2-3 processes |
| F6 | **Judge, quick wins in HF**: `--qwen-batch 4` (skip the doomed batch-8 prefill), sort prompts by length, `max_new 256` (max seen ≈ 300 tok — check first), threads 2 → 6 (probe J decides), static KV cache + `torch.compile` of the decode step (gfx1031 Triton support unverified). | 1-3 h + parity vs saved verdicts | 47 → **~15-25 min/round** [estimate, wide] |
| F7 | **Judge in iara-engine** (design doc `llm-lab/docs/architecture/PYCODE-JUDGE-LOOP-IN-ENGINE.md`: gates P parity → S speed → L loop → B batched decode; context cap L1 1024 must be lifted first or RULE is silently cut). Doc estimate 6-20×. | days | 47 → **~3-8 min/round**; eco58 total ~5.5 h → **~2.5 h** |
| F8 | **0.5B eval in length buckets without padding** (same-length prompts batched → no pad; still must pass the 174/174 b1 positive control) + LoRA micro 4 → 16 if VRAM allows (2.7 GB at micro 4). | 2 h + positive control | q7 arm 48 → **~25-30 min** [estimate] |
| F9 | Overlap: start CPU build / Sonnet of seed k while the GPU judges seed k+1 (Sonnet phases hold no GPU). | 2 h | −~7 min/round |

Typical job, end to end: **q12 (4 arms × 3 seeds × 3000 steps)** — logged ~4 h of GPU (6 runs in 113 min + 4 in 96
min, + 2 older s0 runs) → with F2+F5 **~1.5-2 h**; with F4-style vmap on top, little extra (memory-bound).
**liquid13** 117 min → ~25 min (F3) → ~10 min (F4). **eco58** ~5.5 h planned (judge ≈ 3 h of it) → ~3.5 h (F2+F6)
→ ~2.5 h (F7).

---

## 5. Rules for future queue scripts

1. **Budget header** in every queue script: params, batch, steps, seeds × arms, decode count; expected FLOPs (6·N·tokens)
   or bytes per decode step; expected wall; peak VRAM per process. Compare expected vs measured after the run; a
   ≥ 2× miss is a bug to explain before the next job.
2. **Utilisation line in every result json**: `flops`, `train_wall_s`, `decode_wall_s`, `max_mem_gb`, the MCLK level and
   SCLK at start (`pp_dpm_mclk`, `pp_dpm_sclk`), refresh rate (`xrandr`). units.py already logs the first four;
   liquid13 logs wall + VRAM; eco58/student do not log FLOPs.
3. **Packing rule**: if one process uses < 25 % VRAM and the job has ≥ 2 independent seeds/arms, run them as parallel
   processes (or one stacked ensemble) up to: Σ VRAM ≤ 80 % (9.6 GB), Σ threads ≤ 12, load average ≤ 12. Declare the
   packing in the header. One GPU *queue job* at a time still holds; packing is inside the job.
4. **No sequential seeds for nets < 10 M params** unless the header says why (e.g. bit-exact replication).
5. **Decode**: never batch-1 HF `generate` for > 100 prompts without a stated reason; never a batch size that is known
   to OOM (the split retry is a fallback, not a plan); sort by length; cap `max_new` at observed max + margin.
6. **Pre-flight**: `xrandr` not at 200 Hz (or mclk verified 1124 under load in the first 60 s), else warn in the log.
7. **Restartability**: every job resumes from files (already true) and the runner comes back after a reboot (F1, with
   Leonardo's OK).
8. **Smoke ≠ veredict**, but a **60-second speed smoke** is mandatory: run 50-100 steps, print step time and the
   projected wall; abort if projected > 2× the budget header.
9. Threads: default `OMP_NUM_THREADS=4` for a single GPU process (host-bound decode), 2 per process when packing;
   never > 12 total.

---

## 6. Probes to run after eco58 (designed, NOT run)

**B — SCLK 2400 vs 2880 A/B (~6 min, needs sudo):**
- Pre: monitor 144 Hz; confirm `cat /sys/class/drm/card1/device/pp_dpm_mclk` shows `3: 1124Mhz *` during a run.
- Job: `units.py train --unit addr2d --steps 300 --seed 0 --n 8 --k 1 --out-dir /media/llm-data/universe-runs/bytebrain-pycode-20261022/bench_sclk/<tag>`
  (tiny eval so `train_wall_s` dominates; read `train_wall_s` at step 300 from the json). Plus a launch-bound control:
  `liquid13.py run --device cuda --world synth2 --arm gru --seeds 0 --out …/bench_sclk/<tag>_lq` (~25 s).
- Order A B A B (A = current 2400; B = `echo "s 1 2880" > pp_od_clk_voltage; echo c > pp_od_clk_voltage`), each
  preceded by 10 s idle; sample `pp_dpm_sclk`, power and junction temp every second.
- Expected: units ~75 s train per run at 3 TF/s. Rule: raise the cap only if B/A ≤ 0.95 on **both** pairs for units;
  liquid13 is expected to show ~0 difference (it is the control for "launch-bound ignores SCLK").

**J — judge decode profile (~5 min, after eco58, one process):** 16 saved judge prompts × {batch 1, 4} × threads
{2, 6}, `max_new 128`, MCLK verified; log prefill s, decode s/step, CPU %. Tells whether the 0.2-0.45 s/step is host
(threads/python), memory (MCLK) or padding. Positive control: verdicts identical to the saved `qwen_s*_r*.jsonl` for
batch 4 (same batching as production).

**P — packing check (~5 min):** liquid13 gru synth2 seeds 0-5 as 6 parallel processes vs 1 process sequential on 2
seeds; compare per-seed `train_wall_s` and that per-seed metrics match the 10-27 files exactly (same seed, same code).
