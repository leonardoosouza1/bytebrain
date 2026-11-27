# 01 — Timeline and how generated functions evolved (Ledger #60)

> **Status update 2026-10-30:** eco58 FINISHED, PASS=false (ECO .662 / N .666 / SEP .649 / B .532 on PRIMARY;
> `eco58/report.log`). Rows below that say eco58 "running" or "not measured" are the 10-29 state.
> eco58b (CountGuard + C2 batches) started 10-30 11:16, stopped 11:26 by owner request (meeting), no verdict.

Request (Leonardo, 10-29, verbatim): "vamos avaliar a evolução no geral, desde dos primeiros passos para agora,
o que deu certo, como evolui as funções geradas, preciso que pegue cada coisa e deixei anotada... vejo que vc fez
diversas coisas e se perdeu, não juntou".

Method: read-only. Every number below cites the file it was read from. `R` = `/media/llm-data/universe-runs/bytebrain-pycode-20261022/`.
"NOT VERIFIED" = taken from a doc/ledger line, not re-read from the raw artefact. Rule 6 applies throughout:
a lookup, oracle or rule is not a generator.

---

## 1. Timeline by day

Legend for the last column: **OK** = no erratum known; **ERRATUM** = the number was later corrected/withdrawn.

### 10-21 — Hybrid Codegen, frozen Qwen-0.5B

| Stage | What it was | Headline number (source) | Later erratum? |
|---|---|---|---|
| Hybrid calc, Qwen2.5-Coder-0.5B | Our spec/docstrings + frozen Qwen writes bodies, pick candidate by visible cases | pick-by-visible .897; assembled 35/39 functions (`/media/llm-data/universe-runs/codegen-calc-20261021/report_candidates_s0.json`) | OK. Failing: nth_root, factorial, gcd, evaluate. Writer is Qwen, not ours. |

### 10-22 — Coder-3B pieces, own 26M byte-LM, mirror, checker, self-training, synth world

| Stage | What it was | Headline number (source) | Later erratum? |
|---|---|---|---|
| Coder-3B pieces + rerank | Same hybrid, 3B writer, 39-function calculator | "39/39" (`/media/llm-data/universe-runs/hybrid-ideas-20261021/codegen/pieces3b_rerank_v8/calculator_final.py`) | **ERRATUM**: contaminated (evaluate cases = same 36 EXPRS every seed; rerank = oracle). Fair = 37/39, evaluate 292/300 (`USER-REQUESTS.md` #5; `META/handbook-llm/reports/2026-10-21-22-hybrid-codegen.md` header). |
| 26M ByteGPT on clean Python | Own byte-LM | clean free: terminated .7656, parses .7109, names_ok .1484, runs .0859; completion runs .2344 (`R/eval_clean.json`). README §4: clean parse 71.1 vs raw 54.7 | OK, but "runs" ≠ correct (see equiv). |
| GPU syntax checker | Checker in generation loop | 79.0% caught; with token-pair law 83.8%, 0 false positives (README §4) — NOT VERIFIED against raw JSON | OK |
| Self-training rounds 1–4b | Population-graded self-training | self3: free parses .8281, runs .3438; completion runs .3516 (`R/eval_self3.json`). README: completion 35.2 / free 34.4 | OK as "runs"; meaningless as correctness (next row). |
| Equivalence judge `equiv.py` | Does the program compute the right thing? | self3 pass@1 .0045, pass@8 .0357 vs floor `return arg0` pass .0714 (`R/equiv_self3.json`) | OK — **below the trivial floor**. Free Python writing by our LM = no capability. |
| synth world (3M model) | Name `a_then_b_then_c` → body; loc_ce on-policy rounds | base test_b pass@1 .1409 (`R/synth/eval_base_test_b.json`); ctrl3 .2566 (`R/synth/reeval_ctrl3_test_b.json`); loc_ce .9984 (`R/synth/reeval_loc_ce_test_b.json`) | **ERRATUM ×2**: (a) the earlier ~83% plateau was a left-padding artefact; 99.8 after fix; (b) judge is lenient (final output only) — a skip-a-line policy scores 24.5 ≈ ctrl3 (memory `project_pycode_mirror.md`). |
| Pointer arm | Copy-pointer writer, len4 | pass@1 .6772 vs 32.97 (`R/synth/eval_ptr_pointer_len4.json`; README) | **ERRATUM**: inflated by the lenient judge; per-line regrade never done. |

### 10-23 — address planner, bytewriter, multifn, compose, units

| Stage | What it was | Headline number (source) | Later erratum? |
|---|---|---|---|
| blockaddr + bytewriter | His idea: plan = addresses; writer writes bytes per address | all splits 1.0 (`R/bytewriter/bytewriter_d64_s0.json`) | **ERRATUM**: 100% only with planner seed 4; planner len6 mean .76, worst .13 (`USER-REQUESTS.md` #17/#18). |
| R2 plain seq2seq control | No addresses | test_a 99.0, len4 4.1 (`USER-REQUESTS.md` #18) — NOT VERIFIED raw | OK |
| multifn grouped → interleaved | Many functions with deps in one plan | grouped FAILED; interleaved full: pass1 1.0, text_exact 1.0, plan_len 45, 3/3 seeds (`R/multifn_il/multifn_interleaved_s0.json`; #22) | OK, but bodies are fixed DEFS = lookup (rule 6). |
| compose call trees | `main` = nested calls of helpers | test_same 1.0, calls4 1.0, calls5 1.0, calls6 .9933, calls8 .9333 (`R/compose/compose_s0.json`) | OK (closed op table). |
| units / synth2 (bytes vs Qwen tokens) | Unit vocabulary comparison | bytes test_a .0175, gap_a 88.4 pp; inconclusive, 1 seed (`synth2/units_verdicts.json`) | OK (inconclusive) |
| Qwen-0.5B compare | Qwen on our tasks | 46/53/26/8/9/10 (#23; `R/qwen_compare/qwen05_full.json` exists) | Ledger says "not comparable" (different decode/budget). |
| gradsearch (guess-and-derive) | His idea: guess, derive until Δ≈0 | gradient alone loses to random; guess+sample > guess+derive (memory `project_pycode_belt_student.md`) — NOT VERIFIED raw | OK |

### 10-24, 10-25 — nothing found

No commits in the bytebrain repo and no run files dated these days (git log days: 10-22 ×18, 10-23 ×9, 10-26 ×30, 10-27 ×10).

### 10-26 — the belt (pt-BR request → program), judges, reviews

| Stage | What it was | Headline number (source) | Later erratum? |
|---|---|---|---|
| Belt, student s5 | understander (Qwen-0.5B+LoRA → spec JSON) → check_spec (rule) → planner (net) → writer (GRU keyed by symbol) → assembler (rule) | A .9777 (`R/e2e/summary_student_s5.json`); B paraphrase .8563 (`R/e2e/para/summary_student_s5.json`); v2pool .7437 (`R/e2e/v2pool/traces_student_s5.jsonl` summary) | **ERRATUM**: v2pool became a dev set (used to pick variants) → contaminated. A/B OK. Gold-spec control gold_net 1.0, injected-error inject_net .3743. |
| Coder-3B as understander | 3B instead of student | q3b_net .7263 → with send-back q3b_sb2 .7877 (`R/e2e` summaries) | OK |
| Judges | Who blames which stage | Qwen judge root_agree .05; Sonnet 60/60 but a constant blamer scores the same (#36) | Sonnet number **not informative** (#36). |
| A1 steps (statement-level) | Learn steps | FAIL: wiring 39→70, held frame→expr (memory `project_pycode_belt_student.md`) | OK (negative) |
| Critic | Ranks candidates | AUC .82 | **ERRATUM**: critic reads gold. |
| Belt failure audit (152) | Root-cause list | 4 of 152 were grader repr artefacts | **ERRATUM** on the count. |
| #26 gradconst | Guess+derive constants | PASS (#26) — NOT VERIFIED raw | OK |
| #46 saci redo | Retry which request | 441 → 459 (rewind8_k); fired 150, fired_fail 106 (`R/saci_code/redo/redo.json`) | OK |
| mix3 / mix4b / mix5 | Corpus-mirror mixing (product of experts) | mix3 KILL; mix4b NOT ESTABLISHED; mix5 poe_stress d_runs .0137 [-.0117, .0391] (`R/mix5/verdict.json`) | REFUTED (CI crosses 0). |
| Serving latency | End-to-end | 1.1–1.8 s (#41); trace t0000: understander 2215 ms, planner 0.3 ms, writer 0.035 ms | OK |

### 10-27 — many lines in parallel (the day "se perdeu")

| Stage | What it was | Headline number (source) | Later erratum? |
|---|---|---|---|
| mirror_pick | Pick by mirror | d = 0.00 → KILL (#3) | OK (negative) |
| #7 G / T (selftrain7, Claude variant) | Self-train the belt | v2pool s5 .7437 → G .8263, G2 .8347, Ts .8853, T .9089 (`R/selftrain7/verdict.json`) | On contaminated v2pool; A drops 97.8 → ~88 (#7) — NOT VERIFIED raw for the A drop. |
| #8 τ-bank cells (cfc_hold, stressgate) | Hold memory, causal, "changes only under stress" | hold PASS / causal PASS / stress-only FAIL; cycle adapt PARTIAL (#8; `R/stressgate8/`) | OK |
| #9 water | Water lens | DONE-NEGATIVE (#9) | **ERRATUM**: the water lens verdict was withdrawn. |
| #53 relief | Relief ranker for indent errors | top-1 wrong_indent .58; relief + gap-pond water +1.7 pp (CPU) (#53; `R/relief53/`) | CPU = not a verdict. |
| #54B relief repair | Repair via relief | ≈ random .649 vs .646 (`R/relief_repair54/v2/rows.json`; #54B) | OK — writer is the bottleneck. |
| #12 addr2d (his row×column address) | 2-D address arm | test_a .960 vs addrctl .764 (3 seeds); test_b .082 vs addrrk .448 (#12) | **ERRATUM**: addr2d had never been trained before 10-27; earlier claims void. |
| #13 liquid13 / stress2–4 / amend | Liquid cell, stress gate, amend worlds | liquid13 tie at best lr, only lr-robustness gain; stress gate open ~89%; amendk NO-GO (slot-blind shortcut); amendg at floor (#13/#54A; `R/liquid13/full/report13.json`) | **ERRATUM**: amendk numbers retracted. |
| I2 MoE (moe56) | Mixture of experts routing | B 163/174 but CI vs sfO crosses 0; CPU only (`MASTER-QUEUE-1027.md`; `R/moe56/route_cpu.json`) | CPU = not a verdict. |
| sci56 | Scientific calculator belt | smoke only; full run never ran (`R/sci56/smoke/report_smoke.json`) | — |
| interp55 | Statement-level writer | smoke only; 60-step writer outputs garbage, greedy 0.0 (`R/interp55/`) | — |
| eco58 | All modules train together (#58) | positive controls exact: A 175/179, B 149/174, chain .8703 (`R/eco58/p0.log`); in-loop pool pass s0 .7292→.7708→.875, s5 .7083→.8125→.8542, s6 .625→.8333→.7917 (`R/eco58/belt_r*` logs) | In-loop pool is the training pool, not held-out → not a verdict. No ECO vs SEP verdict yet. |

Other errata on record: CONCEPT-REVIEW overstated brackets/multiset; the tern2f bench and the
sonnet_proposals / opus_audits files are referenced but missing on disk.

### 10-28 — nothing (PC rebooted 10-27 ~21h; no runs, no commits)

### 10-29 — eco58 resumed

`gpuq/runner.log`: "05_eco58 start 12:38". Still pending in `gpuq/pending` (never run): 06_amendg_budget, 20_py_extract,
25_understander49, 40_relief53, 55_sci_belt, 60/61_interp55, 70_moe56, 80_understander49_seeds23, 85_guess_derive24.
On hold: 65_judge_retrain57.

---

## 2. How generated functions evolved (verbatim samples, time order)

### S1 — 10-21, Qwen-0.5B writes `nth_root` — FAIL
Path: `/media/llm-data/universe-runs/codegen-calc-20261021/calc_generated.py`. Asked: n-th root of x.
```python
if n == 0: raise ValueError(...)
if x < 0 and n % 2 == 0: raise ValueError(...)
root = math.pow(x, 1 / n)
if root < 0: return -root
else: return root
```
Why it fails: `math.pow` of a negative base with fractional exponent raises; the sign flip is wrong. Writer = frozen Qwen, not ours.

### S2 — 10-22, Coder-3B 39-function calculator — "PASS" (contaminated)
Path: `/media/llm-data/universe-runs/hybrid-ideas-20261021/codegen/pieces3b_rerank_v8/calculator_final.py` (850 lines, 39 functions;
`factorial` recursive, `parse_power` present). Docstrings = our spec; bodies = Coder-3B. 39/39 claimed, fair 37/39 (#5).
Best working open-domain code in this whole line — and it is not our model.

### S3 — 10-22, own 26M byte-LM, free generation — "runs" but meaningless
Path: `R/eval_clean.json`, free row 16 (runs=True):
```python
def get_decode_display_subshell(self): return self._constant_mapping.get_decode_display_subshell(self._decode())
```
Free row 1 (`args_like`) does not parse (`elif` after a `for`). Completion row 1 `_compute_virtual_index` parses, names_ok False.
Nothing was asked: unconditional generation. Python-shaped, no task.

### S4 — 10-22, self-trained byte-LM (self3) — "runs", no task
Path: `R/eval_self3.json`, completion row 2 (runs=True):
```python
def __hash__(self): return hash(self.result_valid_table())
```
Free row 10 `_get_node_unique_function` also runs. Again no task; runs ≠ correct.

### S5 — 10-22, equivalence test of the same LM — FAIL
Path: `R/equiv_self3.json`. Asked: reproduce a reference function's behaviour. Best sample `_sinc_dispatcher` calls
`x.itertial()` (garbage). pass@8 .0357 < `return arg0` floor .0714.

### S6 — 10-22, synth: same task across three models
Task: `drop_last_then_sort_then_square_then_max`.
- base (`R/synth/eval_base_test_b.json`): lines sorted, drop_last, square, max — wrong order, score .567. FAIL.
- ctrl3 (`R/synth/reeval_ctrl3_test_b.json`): skips `sort`, score 1.0 — **shortcut**: `max` does not need sort, lenient judge passes it.
- loc_ce (`R/synth/reeval_loc_ce_test_b.json`): all 4 lines correct, score 1.0. PASS. Also `unique_then_add_one_then_keep_odd_then_last` correct.
Note: the task is spelled in the name; each unit is one of a closed set.

### S7 — 10-22, pointer len4 — pass not recorded per example
Path: `R/synth/eval_ptr_pointer_len4.json`. 5-primitive name with 4 lines. Per-example pass NOT VERIFIED; aggregate .6772 is inflated (lenient judge).

### S8 — 10-23, bytewriter len6 — PASS (planner seed 4 only)
Path: `R/bytewriter/bytewriter_d64_s0.json`. Asked (name):
`take_k_then_keep_gt_5_then_clip_2_then_add_3_then_keep_gt_k_then_take_5_then_count_gt_3(xs, k)` → 7 correct lines.

### S9 — 10-23/27, addr2d — wrong body hidden by the final unit
Path: `R/units_addr/units_addr2d_s0.json` (3.34M params, test_a pass@1 .945, in `log[-1]`). Asked:
`dedup_adjacent_then_times_2_then_first`. The dedup line written was
```python
out.append(x if not out or x > out[-1] else out[-1])
```
which is running_max, not dedup. `first` returns the same value either way, so the final-output judge passes it. Per-example pass NOT VERIFIED.

### S10 — 10-23, multifn interleaved: full 15-op calculator — PASS (lookup bodies)
Path: `R/multifn_il/full_calculator_generated_s0.py` (74 lines): 15 helpers with dependencies
(abs → neg → sub; hyp → sqrt/add/square → mul; fact uses mul; pow loop) + `main(op, a, b=0)` dispatch.
pass1 1.0, text_exact 1.0 (`multifn_interleaved_s0.json`). Bodies are fixed DEFS: the net learned the order/plan, not the code.

### S11 — 10-23, compose calls8 — PASS
Path: `R/compose/compose_s0.json`. `main` returns
```python
mod(hyp(a, div(a, div(b, a))), mul(b, sub(pct(b, mod(b, b)), a)))
```
First sample that is a real nested expression tree; still over the closed 15-op table.

### S12 — 10-26, belt from a pt-BR request — PASS and FAIL
Path: `R/e2e/v2pool/traces_student_s5.jsonl`.
- t0003 dispatch, "monta uma calculadora aí com média de dois números, elevar ao quadrado e valor absoluto" → spec avg/square/abs → full module. **PASS**.
- t0000 → `mod(maxx(a, a), div(a, a))`. **PASS**.
- t0004 expr, "...pega o resto de (b dividido por (a dividido por b)) dividido por (a vezes b), e soma a isso o a" → wrote `add(..., add(a, a))`, gold ends in `a`. **FAIL**, root = understander.
First time the input is free Portuguese instead of a spelled name.

### S13 — 10-27, eco58 round 2 — PASS, writer FAIL, grader FAIL
Path: `R/eco58/belt_s0_r2.json`.
- p2c018 chain, 5 steps + count_gt_6. **PASS**.
- p2x0004 dispatch abs/div/mod/fact/pct. **PASS**.
- p2c019: writer garbled dedup_adjacent (`xs = out[-1] != x:` repeated) → syntax error. **FAIL**, root writer.
- p2c015: understander dropped a duplicate clip_4; functionally equivalent by inspection, but graded **FAIL** because the grader calls the gold function name (`synth/synth2.py:203`, `name_of(u, f)`). Grader bug class, see gate 9.

### S14 — 10-27, scientific calculator, his request — spec PASS, no belt program; Coder-3B direct FAIL
Request: "crie uma calculadora científica com seno, cosseno, exponencial, log, soma e divisão".
- s5 spec (`R/sci56/smoke/u/s5_smoke/raws_SCI.json`): `{"main":"dispatch","calls":["sin","cos","exp","log","add","div"]}` — correct.
- Belt program: none. Smoke nets trained ~15 s, all 0 (`R/sci56/smoke/report_smoke.json`). Bodies would be hand-written in `sciops.py` (`sin` = Taylor series, `cos: return sin(add(a, HALF_PI))`) = lookup.
- Coder-3B direct (`R/sci56/smoke/u/q3b_direct_smoke/programs.json`): sin, cos, exp, `log(a, b)` = `math.log(a, b)` with b=0 default, add, avg, sub — no `div`. **FAIL** (pass 0, lenient .333).
- Baseline: `rule_oracle_nets` 1.0 on n=151 — a keyword rule solves the whole SCI set.

### No sample available
- interp55 (statement-level writer): only a 60-step smoke, garbage bytes, greedy 0.0. `smoke/q30fewshot_s0.cands.json` actually used the 0.5B gguf and wrote a partial `parse_atom`. No real output exists.
- 10-24, 10-25, 10-28: no artefacts.

**Trend in one line:** samples went from free-form Python that runs but means nothing (S3–S5), to correct
programs over a closed vocabulary spelled in the name (S6–S11), to correct programs over the same vocabulary from
free Portuguese (S12–S13). The vocabulary never opened: every correct body since S6 is a unit/op that exists in a table.

---

## 3. Current capability, plainly

**What it can do today from a pt-BR request** (belt, student s5):
1. A calculator module with `main(op, a, b)` dispatch over a subset of 15 fixed ops.
2. A formula `main(a, b)` = nested expression over those 15 ops.
3. A list pipeline over 47 fixed list units.

**Pass rates** (single seed s5 unless noted):
| Set | Pass | Source | Note |
|---|---|---|---|
| A (in-distribution phrasing) | .9777 | `R/e2e/summary_student_s5.json` | |
| B (paraphrase) | .8563 | `R/e2e/para/summary_student_s5.json` | |
| v2pool | .7437 | `R/e2e/v2pool/traces_student_s5.jsonl` | dev set, contaminated |
| Gold spec → rest of belt | 1.0 | `R/e2e` gold_net | planner+writer+assembler never fail on a correct spec |
| eco58 in-loop | .79–.875 | `R/eco58/belt_*_r2` logs | training pool, not held-out |
| Latency | 1.1–1.8 s | #41 | ~all of it in the understander |

**Who does the work:**
| Component | Learned or rule/lookup |
|---|---|
| understander (Qwen2.5-Coder-0.5B + LoRA → spec JSON) | **learned** — the only part that reads Portuguese; almost all failures root here |
| check_spec | rule |
| planner | learned net, but on a correct spec it is ~perfect (gold_net 1.0) — the task is easy |
| writer (GRU keyed by symbol) | **learned lookup**: text_exact 1.0 = memorised table of bodies |
| sci bodies (`sciops.py`) | hand-written |
| assembler, bwrap | rule |

**Strict verdict (rule 6):** the system is a learned **Portuguese → spec translator** in front of a
**lookup + rule code assembler**. It does not write code it has not seen.

**What it cannot do:**
- Any op/unit outside the 15 ops + 47 units (+5 hand-written sci ops): no new function body, no statements, no classes.
- Free Python writing by our own models: equivalence below the `return arg0` floor (`R/equiv_self3.json`).
- Scientific calculator via the belt: never ran beyond a smoke; a keyword rule already scores 1.0 on that set.
- Multi-function "project" / statement-level writer (interp55): never trained beyond 60 steps.
- The only component that writes working open-domain code is the frozen Coder-3B (S2, 37/39 fair) — not ours.

**Open now:** eco58 (all modules together) running since 10-29 12:38; the ECO vs SEP verdict and a
held-out pass do not exist yet. Known grader bug (gold-name call, `synth/synth2.py:203`) under-counts eco58 passes.
