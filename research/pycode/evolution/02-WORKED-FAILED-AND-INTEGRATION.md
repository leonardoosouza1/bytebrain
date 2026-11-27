# 02 — What worked, what failed, what was never joined (ledger #60)

> **Status update 2026-10-30:** eco58 FINISHED, PASS=false (ECO .662 / N .666 / SEP .649 / B .532 on PRIMARY;
> `eco58/report.log`). Rows below that say eco58 "running" or "not measured" are the 10-29 state.
> eco58b (CountGuard + C2 batches) started 10-30 11:16, stopped 11:26 by owner request (meeting), no verdict.

Written 2026-10-29 for ledger #60. His words: "vamos avaliar a evolução no geral... o que deu certo... vejo que vc fez
diversas coisas e se perdeu, não juntou e afins". Earlier ones: #58 "o ecosistema precisa é fazer tudo junto, aprendo
junto, erra e afins"; #54 "me parece que vc faz isolado... vc precisa pensar em como encaixar na pipeline, nos loops e
afins".

Method: this is a read-only pass. I read the ledger (`USER-REQUESTS.md`), `MASTER-QUEUE-1027.md`, README §7,
`ARCHITECTURE.md`, the import lines of `synth/eco58.py`, `synth/e2e_pipeline.py` and `synth/serve_belt.py`, the GPU
queue, and these run artefacts. I re-read the following numbers from their JSON files in this pass:
- addr2d / addrctl / addrseg / addrrk, all 3 seeds
- the liquid13 verdict
- the saci redo arms
- the selftrain7 A/B/v2pool table
- the relief53 adapt log
- the eco58 in-loop logs and guard steps

All other numbers come from the ledger line named next to them. The ledger records them as checked against the file.
When I give no file or ledger line, I write NOT VERIFIED.
`$R` = `/media/llm-data/universe-runs/bytebrain-pycode-20261022`. "L<n>" = line n of `USER-REQUESTS.md`.

Strictness used here (his rule 0, L65): a CPU smoke, a single seed, an in-sample threshold or an unregistered post-hoc
cut is **not a verdict**. CPU runs that trained to completion on 3 seeds are counted, but labelled "CPU" because the
project rule wants GPU for numeric validation.

---

## 1. Every ledger item

Status words used below:
- **DONE**: delivered in his formulation, with evidence.
- **PARTIAL**: part of it exists.
- **FAILED-ADAPT**: failed; an adaptation was tried or is pending.
- **REFUTED**: a registered test said no.
- **NEG**: a registered, reviewed negative.
- **OPEN**: nothing measured yet.
- **NOT RUN**: built or queued, no result.

"His form?" asks whether the test followed his formulation. "Wired?" asks whether the result is used by the live belt
(`e2e_pipeline` / `serve_belt`) or by the eco58 loop.

| # | His request (short) | Status | Headline number + file | His form? | Wired? |
|---|---|---|---|---|---|
| 1 | "dataset limpo, só funções... domínio Python" | DONE | synth/, synth2 corpora (L14) | yes | yes: synth2 trains the chain planner/writer (`eco58.py:127 import synth2`) |
| 2 | "pontuar o erro... quanto errou" | PARTIAL | critic AUC .82 reads the gold reference (`critic.py:325-328`). Pre-registered T1 failed (`$R/critic/t1.json` pass=false). Gold-free flag catches 98/144 wrong labels (`selftrain7/v2pool_arith.json`, L15) | partly | indirectly: the eco58 judge `score` (Sonnet >= 90 gate). `critic.py` is not imported anywhere live |
| 3 | corpus in VRAM as mirror/orientation "na dúvida/estresse" | REFUTED for generation; holdout PASS | mix5 d_runs +1.37 pp CI97.5 [-1.17, +3.91] (`$R/mix5/verdict.json`). mirror_pick KILL d=0.00 [-0.19, +0.19] (`$R/mirror_pick/mirror_pick.json`). Holdout stress24 -0.053 bpb (`mix3/main.json`, L16) | yes: entropy-gated arms in mix3/4b/5. L16 (09:41) still calls a "per-position doubt" variant untested, which contradicts the mix3 `stress` arm (NOT VERIFIED which one is meant) | no |
| 4 | "validação GPU no loop (parser/lint)" | PARTIAL | GPU syntax checker exists in the byte-LM line (README); no number on the belt. NOT VERIFIED | partly | no. The belt uses bwrap + `E.check_spec` (`eco58.py:369`) |
| 5 | frozen coder + "validador próprio pequeno" | PARTIAL (deviated) | 39/39 was contaminated; the fair figure is 37/39 (handbook hybrid-codegen ERRATA, L18). The validator is visible tests, not a learned model | no | no |
| 6 | .dna: code as byte matrices | DONE | indent birth = row ends with ':' P/R 1.000/1.000 (`$R/byte_matrix/clean.json`, L19) | yes | no (used as insight only) |
| 7 | multi-model loop, "ERRO como professor" | PARTIAL; my variant = CLAUDE-IDEA | selftrain (the Qwen learns): v2pool T-G +8.3 pp, but clean set A drops s5 .978 → T .883 / O .888 (`$R/selftrain7/verdict.json`, re-read) | **no** (#57: he never asked the Qwen to learn). His version = eco58 | eco58 is the loop (running) |
| 8 | τ-bank: "o dado fica lá, só muda com estresse" | PARTIAL | Hold PASS: stressgate .745 vs fixed bank .013, GRU .942. Causal pin → .000 on 3/3 seeds. "Only under stress" FAIL: a state-free lookup keeps .696 (`$R/stressgate8/`, L81-128; CPU, 3 seeds). Cycle-wait adapt not met (L150-156) | yes | **no** |
| 9 | forest/water image models for code | NEG (water); forest DONE | Forest: indent lives at 1 row × 4 cols (BYTE-MATRIX.md §D). Faithful water: shuffled code needs −8.1% atoms; indent rule .273 beats water .430 (`water_faithful9.py`, `/media/llm-data/scratch/review9/`, L158-181; CPU, 3 seeds) | yes (after the water_lens errata) | no |
| 10 | "blocos de 256... bridges CfC/bytes" | PARTIAL | blocks + address planner + byte writer exist. CfC bridge superseded by #45 | yes | yes: blockaddr + bytewriter = the chain kind in eco58 (`eco58.py:279-281`) |
| 11 | 5 agents with distinct ideas | PARTIAL | files lost (scratchpad), L24 | — | — |
| 12 | "posição = endereço (linha, coluna)" | **DONE: WORKED** | addr2d test_a .960 (.945/.9625/.9725) vs addrctl .764 (.56/.785/.9475), GPU, 3 seeds. test_b .082 vs addrrk .448 (`$R/units_addr/units_{addr2d,addrctl,addrrk}_s{0,1,2}.json`, re-read) | yes | **no**. Lives only in the `units.py` byte-LM; no belt module has row/col |
| 13 | "pequenos modelos unidos, neurônio líquido prevendo" | DONE: TIE | GPU, 7 seeds, len6 best lr: gru .993 / cfc .9996 / stress .998. Verdict A/B INCONCLUSIVE. Only gain = lr robustness (lr 3e-3: min len6 cfc .815 vs gru .10) (`$R/liquid13/full/report13.json`, re-read) | yes | **no**. eco58 planners are `BA.Net("addr")` = GRUCell (`eco58.py:279,285`; `blockaddr.py:56`) |
| 14 | Opus after Sonnet | PARTIAL | `opus_audits.md` missing (L27) | — | — |
| 15 | CPU binary/ternary/4-state, DDR4 | PARTIAL | Speed claim NOT BACKED (no bench on disk, L28). Ternary d32 e2e len6 .447±.19 vs float .756±.31 (`$R/writer7seed/summary.json`) | half | yes: eco58 chain writer is ternary d32 (`judge_retrain57.py:143` WRITER_D, WRITER_TER = 32, True) |
| 16 | one hybrid: tokens + ternary + CfC + bytes | PARTIAL | no single model. eco58 carries tokens (Qwen) + ternary + bytes; no CfC | partly | eco58 (without CfC) |
| 17 | byte WRITER guided by address | DONE (measurement, CPU) | writer with gold plan 1.0 on len3-6. End to end len6 .756±.31, limited by the planner (`writer7seed/summary.json`, L95-118) | yes | eco58 chain kind yes. The calc belt and `serve_belt` use `MF.Writer` = `Embedding(len(SYM))` lookup (`multifn.py:221`) |
| 18 | smaller model, EXECUTABLE code | DONE (CPU, budget unequal) | d32 is the smallest that works. Plain seq2seq len6 .022 vs trivial floor .247 (L107-118) | yes | eco58 chain writer d32 |
| 19-21 | process / save everything / drawing | DONE | bytebrain/CLAUDE.md protocol; this ledger; artifact QAXC69pSiRGZiBTKTFb23y | yes | — |
| 22 | "função que depende de outra... main que chama outras" | **DONE: WORKED** | interleaved plan: full 15-op calculator 100%, 3/3 seeds (`$R/multifn_il/*.json`). compose calls8 93.3-100 (`$R/compose/`, L35) | yes | **yes**: belt planners (interleaved, `eco58.py:123` comment; compose `eco58.py:122`) |
| 23 | "gera código de verdade? comparado a LLM/qwen?" | PARTIAL, NOT COMPARABLE | Qwen-0.5B prompted 46/8-10% vs ours (best seed) (`qwen05_full.json`, L36) | no | no (Coder-3B direct baseline in pending/55) |
| 24 | "modelo matemático... usar derivada" (problem = I/O examples) | NOT RUN | guess_derive24 built + reviewed. `gpuq/pending/85_guess_derive24.sh` (~19.5 h); smoke only (`$R/guess_derive24/smoke*`) | built in his form | no |
| 25 | "junção de modules, mistura de experts" | PARTIAL (CPU offline) | MoE vote B 93.7 vs best single 89.1 (+4.6; CI vs tied sfO crosses 0) (`$R/moe56/route_cpu.json`, MQ 12:45). GPU part pending/70 | yes | no |
| 26 | "chuta e deriva até a distância quase não mudar" | DONE on constants (oracle guess) | gradconst v3.3 PASS: derive − ES len3 +8.5 pp [.03, .14] / +10.5 [.045, .165], n=200 (`$R/gradconst33/verdict33.json`). On discrete slots sampling beats derive (p .008). Stop rule NOT ESTABLISHED (4 vs 0) (`$R/gradsearch_v22/verdict_v22.json`) | yes (stop rule ON since v2.2) | no |
| 27 | "como treina... banco de T infinito cadê?" | PARTIAL | explained (ARCHITECTURE.md §1). Multi-τ per level not built | — | — |
| 28 | "especialista Python, macro/micro, local/global" | PARTIAL (design) | ARCHITECTURE.md §3.2 | — | no |
| 29 | Qwen "transcreve" pt-BR → language our model understands | DONE via #32/#34 | see #32 | yes | yes |
| 30 | Qwen/Sonnet as validator, "o quanto está correta" | PARTIAL | `partial_score.py` metrics read the gold; the LLM judge is uncalibrated (L43) | partly | eco58 judges give a score |
| 31 | "não rode nada, ajuste com agents" | DONE | L44 | — | — |
| 32 | Qwen categorizes/transcribes, does not write code | DONE | belt 3B + send-back .788 (`$R/e2e/summary_q3b_sb2.json`); strict .749 (L47) | yes | **yes** (understander stage) |
| 33 | JSON hierarchy main + children | PARTIAL | spec dispatch/expr (+ chain in eco58). Steps format A1 FAILED: A 158/179 vs s5 175 (`$R/e2e/a1/`) | yes | yes (spec kinds); nested children missing |
| 34 | "extrair de um qwen maior... retreinar" | PARTIAL (deviated) | s5 0.5B LoRA A .978 / B .856 (`$R/e2e/summary_student_s5.json`). Trained on generator gold, not distilled from a bigger model | no | **yes**: s5 = U0 in eco58 and the serve_belt model |
| 35 | "votos e métricas... deriva no geral e no micro, no writer" | PARTIAL | Sonnet locates 60/60, but a constant blamer also scores 60/60 on natural failures (L48). Execution vote +14 net, 0 breaks (`saci_code/redo/redo.json`) | partly | eco58 blames + routes; the vote is **not** wired |
| 36 | Qwen judge → Sonnet final under a RULE | DONE (n=30+30) | Qwen root_agree .05, Sonnet 1.0, 0 wrong approved (`$R/e2e/judge_summary_nat.json`, `_inj.json`) | yes | **yes**: eco58 qwen/sonnet phases (`eco58.py:1123`) |
| 37 | judges justify, fix goes back to training | PARTIAL → eco58 | V2 cancelled (gold-gated). eco58 is his form, still running | yes (eco58) | eco58 |
| 38 | "esteira... validadores que façam voltar" | PARTIAL | send-back 72.6 → 78.8% (`summary_q3b_sb2.json`) | yes | e2e `--sendback` yes; eco58 no send-back (only `check_spec` flags, `eco58.py:369`) |
| 39 | "pipeline que valide de ponta a ponta" | DONE | check PASS, gold_net 179/179 (`e2e/check.json`, L52) | yes | yes |
| 40, 44, 50 | review everything | DONE | PIPELINE-VALIDATION.md, REVIEW-44.md, audit #50 lines in L18-L61 | — | — |
| 41 | "pronto em segundos" via chat/terminal | PARTIAL | ~1.1 s in-world, 96% of it the understander. HTTP smoke of 3 requests (`$R/e2e/serve/http_answers.jsonl`) | yes | `serve_belt` = calc belt only (imports E, MF, SU: `serve_belt.py:42-44`); no chain kind, no eco58 nets |
| 42 | don't freeze the PC | DONE (rule) | — | — | — |
| 43 | deep analysis + adjust | DONE (analysis) | A0 grammar mask v2pool 441 → 449 (prediction ≥ 78% FAIL). A1 steps FAIL (L56, L67) | — | the mask is not used in eco58 or serve |
| 45 | "banco T... uma pequena rede?" | **DONE: WORKED (CPU)** | cfc_hold, 2400 steps: .867 vs GRU .961, fixed bank .013. Pinning the holder groups → .000/.0016/.028 (`$R/bridge_cpu45/adapt4/`, `ablate/`; L58) | yes | **no** |
| 46 | saci-code: multi-timeframe signal mid-generation, "ele avisa" | WORKED on the understander (1 run) | monitor AUROC .914 (`$R/saci_code/monitor_v2pool.json`). Redo rewind8 +18 net (20 fixes / 2 breaks, p .0001); random trigger +1 (`redo.json`, re-read). v2 rescore identical | partly: it watches the understander's JSON, not a function being written. Multi-τ adds −.0002 AUROC. Threshold fit in-sample | **no** (saci_* imported nowhere live) |
| 47 | 20 Opus examples, good/bad data for saci | DONE (data) | 24 examples + 94 mutants (`$R/saci_code/opus_examples.jsonl`, `opus_mutants.jsonl`) | yes | no model ever read them |
| 48 | re-review Sonnet work with Opus | PARTIAL | grader v2 is opt-in; eco58 runs on **v1** (`gpuq/done/05_eco58.sh` sets no `PYCODE_GRADER`) | — | the bwrap `--clearenv` fix is live |
| 49 | "pq não usa um qwen maior que 0.5B?" | NOT RUN | `gpuq/pending/25_*`, `80_*` (~14.6 GPU-h); CPU smoke only | built in his form | no |
| 51 | extract only Python+chat from 3B | NOT RUN | `gpuq/pending/20_py_extract.sh`; CPU smoke only (`$R/py_extract/smoke`) | built in his form | no |
| 52 | "deveria ter feito #9 #8 #12 #13 #24" | PARTIAL | #8 partial, #9 NEG, #12 WORKED, #13 TIE, #24 NOT RUN | — | — |
| 53 | relief + water fill finds holes | relief WORKED (CPU); water NEG; relief+gap-pond small gain | relief top-1 wrong_indent .58 vs parse .51 / LM .47 (`relief53/run.log`, L130). MIX macro6 +1.7 pp [+0.7, +2.6], per seed +.012/+.003/+.021/+.031 (`$R/relief53/adapt_restat.log`, re-read). GPU confirm pending/40 | yes | **no** |
| 54 | "como vai usar? juntar com banco T... encaixar na pipeline" | A: PARTIAL; B: NEG | B: relief-guided repair .649 vs random .646 vs none .631, oracle .668 → the writer is the bottleneck (`$R/relief_repair54/v2/rows.json`, MQ 13:13). A: liquid13 stress gate open ~89% (not engaged); amend world stress3/4 = 1-seed CPU smoke; amendk shortcut errata; amendg at floor. `pending/06_amendg_budget.sh` | yes | no |
| 55 | "juntar tudo... projeto pequeno mas complexo" + "testes com o qwen?" | NOT RUN | plan in L183-197; interp55 built, `pending/60_*`, `61_*` (~15-19 h); smoke only | yes | no |
| 56 | "rode tudo, em ordem, autônomo" | PARTIAL | of G0-G6 + I1-I7 only G0, G1, G6 and #12 finished. 9 jobs still in `gpuq/pending/` | — | — |
| 57 | "PQ EU NÃO PEDI PARA O QWEN APRENDER" | DONE (correction) | eco58 uses Qwen as judge only | yes | eco58 |
| 58 | everything trains together | **RUNNING** | ECO rounds r0/r1 trained. In-loop pool pass s0 .729 → .771 → .875, s5 .708 → .813 → .854, s6 .625 → .833 → .792 (`$R/eco58/belt_r{0,1,2}.log`). Not a verdict: different pool items each round, no SEP/N yet. The guard reset writer_chain to kept_step 0 in 3/6 blocks (`train_r0.log`, `train_r1.log`, re-read) | yes | it IS the loop |
| 59 | adapt iara-engine, run loops there | OPEN | phase-1 map only (`llm-lab/docs/architecture/PYCODE-JUDGE-LOOP-IN-ENGINE.md`) | — | no |
| 60 | evaluate the evolution | this file | — | — | — |
| C1 | grammar mask (my idea) | DONE, small | v2pool 74.4 → 75.7% (`$R/e2e/a0/`) | — | no |
| C2 | blind set C | OPEN | — | — | — |
| C3 | learn-on-demand | NOT RUN | 8 review defects open (L69) | — | no |
| C4 | execution vote | DONE (inside #46) | vote_full_k +14 / 0 breaks (`redo.json`) | — | no |

---

## 2. Verdict buckets (strict)

### WORKED: replicated (≥ 3 seeds, or a registered test on enough items)
| Finding | Evidence | Limit |
|---|---|---|
| Interleaved plan + call trees: functions that call functions (#22) | 15-op calculator 100% on 3/3 seeds; compose calls8 93-100 (`multifn_il/`, `compose/`) | CPU, closed op world |
| Row × column address (#12, his form) | addr2d test_a .960, min .945 over 3 GPU seeds, vs ctl .764 | does not compose: test_b .08 vs rank tag .45 |
| Address beats plain seq2seq on length (#17/#18) | 7 planner × 3 writer seeds: len6 .756 vs plain .022 (trivial floor .247) | CPU, unequal budget, planner variance ±.31 |
| Learned-rate τ-bank holds data across a 48-step wait (#45/#8) | cfc_hold .867, stressgate .745 vs fixed bank .013; causal pin → ~0 on 3/3 seeds | CPU, still below GRU (.961); "only under stress" fails |
| Liquid/τ cells resist a too-high lr (#13) | GPU, 7 seeds: lr 3e-3 min len6 cfc .815 vs gru .10 | no gain at the best lr (tie) |
| Derivative fits constants better than ES (#26) | v3.3 PASS, n=200, CI > 0 in both stall modes | oracle guess; CPU; discrete slots: sampling wins |
| Student understander (#34) | s5 A .978 / B .856 vs 3B few-shot .749 strict | trained on generator gold; one adapter seed (s1) |
| Execution-trigger redo (#46) | 20 fixes / 2 breaks, p .0001; random trigger +1 | one run, threshold fit on the same v2pool, dev set |
| Relief localizes bad lines (#53) | wrong_indent .58 vs parse .51, 3 seeds; MIX +1.7 [+0.7, +2.6] replicated on unseen seeds | CPU; GPU confirm not run; the repair it guides = random (#54B) |
| Sonnet as final judge (#36) | 60/60 root; 0 wrong approvals | the natural set has all roots = understander (a constant blamer also gets 60/60) |
| Synth line: on-policy verified rounds + per-line truth (README §7) | loc_ce test_b 99.84 after the padding fix; iteration +42 pp, per-line truth +11 pp | single seed per arm (NOT VERIFIED seeds) |

### FAILED / REFUTED / NEGATIVE
- Corpus mirror for writing (#3): registered REFUTED (mix5) and KILL (mirror_pick).
- Water atoms as a structure signal (#9): NEG. Pure water arms < relief (#53).
- Unlikelihood on the wrong line: −26 pp. Repair from the error line = resampling (README §7).
- Steps spec format A1 (#33/#43): A 158/179.
- Grammar mask: +1.3 pp, predicted ≥ +3.6.
- Self-training of the Qwen (#7, my variant): clean A −9 pp.
- s5p rewrites (#34): calculator collapse 18/18 → 0/18.
- Relief-guided repair (#54B): = random.
- "Changes only under stress" (#8): the gate acts as a repeat detector.
- Derivative over discrete op slots (#26): loses to sampling and, from random starts, to random programs.
- 3B first judge (#36): below a constant answer (15/30 vs 20/30).
- Self-training rounds on the 26M free byte-LM: plateau at round 3. Equivalence ≈ 1%: form, not meaning (README §7).

### NOT YET MEASURED (built or queued, no verdict)
- #24 learned guesser
- #49 bigger understander
- #51 Python extraction
- #55/I6 interpreter
- I5 sci calculator
- #25/I2 MoE on GPU
- #53 GPU confirm
- #54A amendg budget
- #57/I7 judge_retrain57 (in hold)
- C3 learn-on-demand
- #15 CPU speed bench
- #47 writer-side monitor
- #46 frozen redo on B
- **#58 eco58 verdict (ECO vs SEP vs N)**

Also unmeasured: the stress gate in a world that needs rewrites (amend: 1-seed smoke only), and the cycle-wait adapt of #8
(under-trained).

---

## 3. Integration map

### 3.1 What the live loop actually runs (code, not intent)

| Component | In → Out | Live belt (`e2e_pipeline`/`serve_belt`) | eco58 loop |
|---|---|---|---|
| Understander s5 (Qwen-Coder-0.5B + LoRA) | pt-BR text → spec JSON | yes (`serve_belt.py:44 import student_understander`) | yes, as U0, trained every round (`eco58.py:126`, `train_understander` :916) |
| `check_spec` flags | spec → flags | yes | yes (`eco58.py:369`) |
| Send-back to the understander (#38) | flags → re-ask | e2e `--sendback` only | **no** |
| Planner dispatch/expr (blockaddr `Net("addr")`, GRUCell + `sigmoid(gate).cumsum()` address) | spec name → plan | yes | yes (`eco58.py:285`) |
| Planner chain (same class, judge57 base nets) | chain name → unit plan | no | yes (`eco58.py:279`) |
| Writer calc `MF.Writer` (`Embedding(len(SYM))` + GRUCell = learned lookup of ~30 bodies) | block symbol → body bytes | yes | yes (`eco58.py:287`) |
| Writer chain `BW.Writer` d32 ternary | address + block → bytes | no | yes (`eco58.py:281`, `judge_retrain57.py:143`) |
| Assembler + bwrap grader (v1 repr; v2 opt-in) | program → pass | yes | yes; eco58 grades on v1 |
| Qwen-3B first judge + Sonnet final (RUBRIC) | trace → stage, location, fix | offline (`e2e_pipeline judge`) | yes (`J.Sonnet`, `eco58.py:1123,1268`) |
| Guard57 (train-only regression guard) | snapshot | — | yes (`eco58.py:810,844`). It froze writer_chain at step 0 in 3/6 blocks |

### 3.2 Validated (or partly validated) pieces that are NOT wired in

| Piece | Evidence | What wiring needs | Which slot it targets |
|---|---|---|---|
| **addr2d row/col position (#12)** | .960 on 3 GPU seeds | Add (row, col) embeddings to `BW.Writer` / `MF.Writer` inputs. These writers have no position input today, so this means a writer that emits whole lines (the I6 statement writer) and reads (line, col). Keep the rank tag for composition (addrrk test_b .45) | writer, the eco58 failure root in rounds 1-2 (roots writer 9/8/6 of 11/9/8, `belt_r1.log`) |
| **cfc / stress cell lr robustness (#13)** | min len6 .815 vs gru .10 at lr 3e-3 (GPU, 7 seeds) | Swap the GRUCell in `blockaddr.Net` for the liquid13 cfc cell, behind a flag; same params (~149k). eco58 continues training every round with lr restarts, which is exactly where GRU collapses | planner_chain / planner_calc |
| **τ-bank holder `cfc_hold` / stressgate (#45/#8)** | holds the name 48 steps; causal | Needs a task where the belt must hold something across a gap. Today no belt module has one. Candidate: the I6 multi-function writer (variable names across lines) | writer state / spec memory |
| **saci-code monitor + redo (#46)** | +18 net, random trigger +1 | Call `saci_monitor` on the understander's token scores inside `eco58.belt` (needs `--token-scores` output, `student_understander.py`). On a fire → k=8 resample → monitor-score selector. Freeze the threshold from v2pool before use (it was fit in-sample) | understander (the eco58 r2 root for s6: 7/10) |
| **execution vote (C4)** | +14, 0 breaks | Same samples as saci; group by output on random (a, b) | understander |
| **relief + gap pond (#53)** | MIX +1.7 pp | `relief53_adapt` frozen config as the locator when bwrap fails inside the eco58 belt. Only worth it once the writer can produce a better line (#54B: the oracle line alone gives +3.7) | writer repair |
| **guess-derive constants (#26) / learned guesser (#24)** | v3.3 PASS on constants | Needs a spec slot "fit constants from I/O examples". The belt has no I/O-example input today. Wire it after the hierarchical spec (#55) carries acceptance examples | new slot: constant fitter |
| **MoE of understanders (#25)** | B 93.7 vs 89.1 (CI crosses 0 vs sfO) | Router over adapters in `eco58.belt`; costs 2.45 calls | understander |
| **Bigger / extracted Qwen (#49/#51)** | not run | Run 25/20 first; plug the winner as U0 | understander |
| **Address planner seed variance** | len6 .76 ± .31 over 7 seeds (`writer7seed`) | eco58 uses judge57 base nets s0/5/6. I7 found these under-trained: plain continuation alone gives +30 / +10 / +62.5 pp (MQ 14:35) | planner |
| **Grammar mask (C1), grader v2 (#48)** | small but real | Flags; eco58 runs without them | understander / grading |

---

## 4. Process mistakes that cost time (from errata, concise)

1. **Everything trained alone (#54, #58).** Until 10-27 15:00:
   - Each module was trained on generator gold for a fixed budget and never saw its upstream's real outputs.
   - Winners (#12, #13, #45, #46, #53) were reported and left on disk.
   - eco58 is the first loop, and it uses none of them.
2. **Doing my variant instead of his:**
   - #7 self-trained the Qwen (≈ 4.5 h GPU; clean A −9 pp) when he wanted the Qwen as a judge (#57).
   - #34 used gold labels, not a bigger teacher.
   - #46 watched the understander, not a function being written.
3. **Wrong predictions, against his idea (gate 7):**
   - #12 predicted .02-.35; it scored .960.
   - #3 "shortest − random +3"; measured +21.
   - mix4 predictions were withdrawn before the run.
   - #24/#26 caps were mis-set.
   - The predictions kept underrating his ideas.
4. **Claims that later turned out to be artefacts:**
   - Left-padding as a line-count cue: the "83% plateau".
   - Hybrid codegen 39/39 was contaminated (fair 37/39).
   - "Writer 100% len3-6" sat on planner seed 4.
   - Gold x119 returns None, so it passes anything.
   - The repr grader failed `2.0` vs `2`.
   - The critic AUC reads the gold.
   - The bwrap environment leaked.
   - water_lens was MP, not water (verdict withdrawn).
   - amendk had a slot-blind shortcut.
   - gradsearch checked only every 25 steps.
   - The stop rule was OFF in every v2 run.
   - ES was starved by its cap (v3's +33 pp → +10.5).
   - The 10× lr was copied onto the gate matrix (#45).
   - The stressgate aux loss had no detach.
   - The I7 N-arm used lr 1e-3.
5. **Never-run controls and never-trained arms:**
   - addr2d (his arm) was never trained for 3 days. Its log was one info line.
   - The cfc_tau1 control log was empty.
   - The holder ablation and the trivial floor were added only after review.
6. **Lost or unverifiable evidence:**
   - #11 and #14 files lived in a scratchpad.
   - The #15 "tern2f" bench does not exist.
   - Hand-typed timestamps were wrong 4× on 10-26.
   - The 10-27 15:50 handoff queued eco58 with the diff unread ("I did NOT read the full diff myself").
7. **Queue and infra:**
   - The mix4 exit trap re-armed another queue.
   - The rocm-smi busy-wait co-ran jobs.
   - The eco58 3B judge OOMed at batch 8.
   - The judge runs on 2 CPU threads, ~47 min per round (L249, L252).
   - The PC reboot during eco58 round 2 cost ~1.5 days (MQ, L253).
   - 1 h GPU runs for small nets are mostly judge and HF-generate overhead, not training (L249).
8. **A guard that hides the loop.** The eco58 Guard57 reset writer_chain to step 0 in 3/6 blocks (`train_r*.log`). The
   module that fails most is the one most often frozen. The run's own rule ("NO VERDICT if blocks_with_movement < 2")
   may trigger.

---

## 5. Proposal: one ecosystem loop where every validated piece has a slot

Base = eco58 (it is already his #58 form: six modules, real upstream outputs, judges, one round updates all). Add
slots in order of expected gain. Each slot gets one test: **ECO+slot vs ECO**, paired seeds 0/5/6, same rounds, same
steps, pooled held-out end-to-end pass, CI low > 0 in 3/3 seeds. Every slot is a flag in `eco58.py`, so the earlier
rows stay reproducible.

| Order | Slot | Why first | Test that proves it pays |
|---|---|---|---|
| 0 | **Finish eco58 as registered** (ECO vs SEP vs N, grader v1 + a v2 rescore), plus a guard audit | Nothing else counts until "together" is measured | registered P2/P3. Also report blocks_with_movement; if the writer stays frozen, rerun with the guard on held-out rows instead of on train items |
| 1 | **Liquid cell in the planners** (#13) | the loop retrains every round with lr restarts, which is where GRU collapses (.10 vs .815) | ECO-cfc vs ECO-gru: planner_chain plan_exact len5/6 plus end to end; secondary = variance over seeds |
| 2 | **Writer with (row, col) address + rank tag** (#12) | after round 0 the writer is the main failure root (`belt_r1/r2.log`); the oracle line gives only +3.7 with today's writer (#54B) | ECO-addr2d-writer vs ECO: chain_long pass + writer-blamed share; control = same writer without position |
| 3 | **saci trigger + k-resample + vote on the understander** (#46, C4) | +18/593 on v2pool with no gold; the understander is the s6 r2 root | threshold frozen from v2pool, run on eco58 held-out; fixes vs breaks sign test; the random-trigger arm as control |
| 4 | **Relief + gap-pond locator → regenerate the unit** (#53/#54B) | only after slot 2 (the locator needs a writer that can fix a line) | ECO+repair vs ECO+random-line repair vs no repair, equal sample budget |
| 5 | **τ-bank holder in the writer state** (#45/#8) | needs I6 (variable names held across lines) | I6 writer cfc_hold vs GRU at equal params; holder-pin ablation |
| 6 | **Bigger / extracted / MoE understander** (#49/#51/#25) | the understander is upstream of everything, but these need the 14.6 h + 17 GB runs first | winner as U0; A/B/held-out vs s5 at equal LoRA params |
| 7 | **Constant fitter from I/O examples** (#24/#26) | needs a hierarchical spec carrying acceptance examples (#55) | requests with numeric constants: belt with the fitter vs without |
| 8 | **Statement-level writer + hierarchical spec → mini-interpreter** (#55, I6) | the target he named; every slot above feeds it | interp55 registered P1-P7, run inside the eco loop rather than alone |

Cost control before adding slots (his "1 h para algo pequeno é estranho"):
- Move the judge off HF-generate on 2 threads: batch it in iara-engine (#59), with a parity gate.
- Run the nets-only rounds (slots 1, 2, 4, 5) with the Sonnet judge only on flagged items.
- Measure each round's wall time per phase and write it in the round log.
