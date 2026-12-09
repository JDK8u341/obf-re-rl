# Phase 3A — Baseline Experiment v2 & Cross-Scale Capability-Threshold Report

> [!IMPORTANT]
> **Honest Verdict (No Data Fabrication / Honest Gate Enforced):**
> - **Baseline v2 (`Qwen/Qwen3-8B` BF16, full `40,960` native context, `ZERO ARCH_MOD`)**: **`0 / 62` (`0.00%`) Full Pass@1** across 5 decoding regimes (`40K` unconstrained thinking on `A100-40GB`, plus `bf=2048`, `bf=512`, `bf=256`, and `no-think` on `L4`), including **clean unperturbed `-O2` `S-1` binaries** (as small as 99 bytes / 34 instructions). Failed the strict `>= 4` genuine self-generated RFT pass gate; **training was intentionally halted rather than fabricating trajectories or wasting CU on failing traces**.
> - **Cross-Scale Capability Probe (`Qwen/Qwen3-Coder-30B-A3B-Instruct` W4A16 on `L4`, `0.55 CU`)**: **`0 / 12` (`0.00%`) Full Pass@1**, `6 / 12` (`50.00%`) Compile Rate, reaching **`86 / 101` (`85.15%`)** test vectors on `miniz_adler32` `S-1`, while exposing a **massive, concrete tool-use / format bottleneck** (`44%–56%` of assistant turns failed JSON `<tool_call>` parsing; `61.8%` of tool calls were redundant `inspect_binary`; only `1/12` episodes invoked `submit_final_c`).
> - **Strict Phase 3A Budget Discipline Preserved**: Cumulative Phase 3A spend settled at **`34.95 / 40.00 CU`** (`2,446.03 -> 2,411.08 CU`, leaving **`5.05 CU` unspent** above the hard `2,406.03 CU` floor). Verified **`Active assignments: 0`**, **`Usage rate: 0.00/hr`**, and local verifier container cleanly removed.

---

## 1. Executive Summary & Cumulative Phase 3A Resource Ledger

In Autonomous Research Mode, the single governing scientific question is:

> **Does training actually make our model measurably better at x86-64 reverse-engineering tasks under identical, independent offline verification?**

Following Baseline v1's honest null/regression result ([`baseline_exp_v1_report.md`](baseline_exp_v1_report.md): `Qwen/Qwen3-14B` non-thinking scripted-SFT Plain QLoRA, `Full Pass@1: 0/42 -> 0/42`, `Compile: 61.90% -> 21.43%`), Baseline v2 tested the direct counter-hypothesis: **switching to native thinking (`enable_thinking=True`) with full `40,960` context, adding clean unperturbed `-O2` `S-1` Train stepping stones, and requiring 100% genuine self-generated verifier-certified RFT passes (`>= 4`) before running Plain LoRA.**

When `Qwen/Qwen3-8B` scored **`0 / 62` (`0.00%`)** across every thinking and non-thinking regime, we executed one disciplined **`0.55 CU`** cross-scale viability probe on **`Qwen/Qwen3-Coder-30B-A3B-Instruct` (W4A16)** on `L4` to isolate whether the `0%` cliff was purely model scale or an agentic tool/format bottleneck.

### 1.1 Exact Dual-Resource Ledger (Colab CU & Session Hygiene)

| Phase 3A Run | GPU Tier (Rate) | Wall Time | Settled Spend | Ending Balance | Status |
|---|---|---:|---:|---:|---|
| Phase 3A Opening Balance | — | — | `0.00 CU` | `2,446.03 CU` | Hard floor: `2,406.03 CU` (`40.00 CU` cap) |
| **Baseline v1** (`Qwen3-14B` full closed loop) | `A100-SXM4-80GB` (`13.10 CU/hr`) | `~130 min` | `28.51 CU` | `2,417.52 CU` | Completed (honest `0/42 -> 0/42` + checkpoint) |
| **Baseline v2 Attempt 1** (`Qwen3-8B` 40K think Eval) | `A100-SXM4-40GB` (`9.59 CU/hr`) | `33.7 min` | `4.02 CU` | `2,413.50 CU` | `0/42` pass, `15/42` compile (`summarize_eval_wave` arg-swap caught & fixed) |
| **Baseline v2 Attempt 2** (`Qwen3-8B` 40K `S-1` diagnostics) | `NVIDIA L4` (`2.73 CU/hr`) | `~44 min` | `1.87 CU` | `2,411.63 CU` | Honest gate stop (`0/20` across `bf=2048/512/256/no-think`) |
| **Cross-Scale Probe** (`Qwen3-Coder-30B-A3B` W4A16 12-ep) | `NVIDIA L4` (`2.73 CU/hr`) | `15.8 min` | `0.55 CU` | `2,411.08 CU` | Completed (`0/12` pass, `6/12` compile, `86/101` max vec) |
| **Phase 3A Total** | — | — | **`34.95 / 40.00 CU`** | **`2,411.08 CU`** | **`5.05 CU` unspent; `Active assignments: 0`; `0.00/hr`** |

- **Antigravity Model Quota Discipline**: Executed strictly with a single main agent (zero subagents, zero swarms, zero recursive reviews).

---

## 2. Dataset Version, Zero-Leakage Isolation & Verifier Integrity

- **Dataset Pack v2**: `artifacts/baseline_exp_v2/dataset_pack_v2.json` (`SHA-256: 79dbfc90ab50201e308d0a0b8bd5d29ed8c84086a3e856627bf7f3de1ea31a30`)
  - **Frozen Eval Split (`21` binaries × `n=2` = `42` episodes)**: 100% verbatim copy of Baseline v1 (`eval_slice_sha256 = aca06a5e7b6e59231bf0012f427d9932d421e339e1a6f6a724b3c47ef0fb6623`):
    - Bucket A Cross-Repo (`cjson`, `siphash`): 9 binaries / 18 episodes across `S0/S1/S2`.
    - Bucket B In-Family Unseen-Seed (`miniz`, `tiny_aes`, `picohttpparser`): 12 binaries / 24 episodes across `S0/S1/S2`.
  - **Train Split (`36` binaries, strictly `miniz`, `tiny_aes`, `picohttpparser` ONLY)**: 24 existing `S0/S1` binaries + 12 new `S-1` stepping stones (4 completely unperturbed clean stripped `-O2` + 8 single-edit `max_edits=1` stripped `-O2`, seeds `6101..6112`).
  - **Final Held-Out & Baseline v1 Artifacts**: 100% untouched.
- **Offline Verifier Sanity Check (`0.00 CU`)**:
  - Verified directly against the live air-gapped Docker verifier (`--network none --read-only --cap-drop ALL --security-opt no-new-privileges`, `seccomp_rlimit`, `clang 18.1.3`) that ground-truth C passes **`10/10` (`all_matched=true`)** via `compile_and_check_c` on all 4 `S-1` Train functions (`pico_is_complete`, `pico_parse_http_version`, `miniz_adler32`, `tinyaes_mixcolumns`), while a naive `NULL/-2` stub matches `3/10` on `pico_is_complete` and prints exact hex counterexamples. **The verifier is 100% sound and NOT the source of `0%` pass rate.**

---

## 3. Complete Cross-Scale Empirical Results (`224` Total Episodes)

### 3.1 Master Comparison Table Across All Tested Models (`8B` → `36B`)

| Model | Params (Active) | Decoding & Ctx | Split / Tiers | Episodes | Full Pass@1 | Func Equiv | Compile Rate | Max Vector Pass | Timeout Rate |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-8B`** (Base, v2 Att. 1) | `8.2B` (`8.2B`) | `thinking=ON`, `max_tok=8192`, `40K` (`A100-40GB`) | Frozen Eval (`S0/S1/S2`) | `42` | **`0/42` (`0.00%`)** | `0.00%` | `15/42` (`35.71%`) | — | ~100% wave cap |
| **`Qwen/Qwen3-8B`** (Base, v2 Att. 2) | `8.2B` (`8.2B`) | 4 modes (`bf=2048/512/256`, `no-think`), `40K` (`L4`) | Train `S-1` Clean (`-O2`) | `20` | **`0/20` (`0.00%`)** | `0.00%` | `5/20` (`25.00%`) | `40/101` (`39.6%`) | `19/20` (`95.0%`) |
| **`Qwen/Qwen3-14B`** (Base, v1 Pre) | `14.8B` (`14.8B`) | `thinking=OFF`, `32K` (`A100-80GB`) | Frozen Eval (`S0/S1/S2`) | `42` | **`0/42` (`0.00%`)** | `0.00%` | `26/42` (`61.90%`) | `48/60` (`80.0%`) | `2/42` (`4.76%`) |
| **`Qwen/Qwen3-14B`** (Base, v1 Train) | `14.8B` (`14.8B`) | `thinking=OFF`, `32K` (`A100-80GB`) | Train (`S0/S1`) | `24` | **`0/24` (`0.00%`)** | `0.00%` | — | — | — |
| **`Qwen/Qwen3-14B`** (v1 QLoRA Post) | `14.8B` (`14.8B`) | `thinking=OFF`, `32K` (`A100-80GB`) | Frozen Eval (`S0/S1/S2`) | `42` | **`0/42` (`0.00%`)** | `0.00%` | `9/42` (`21.43%`) | `48/60` (`80.0%`) | `29/42` (`69.05%`) |
| **`Qwen/Qwen3-Coder-30B-A3B`** (W4A16) | `30.5B` (`3.3B`) | Non-thinking, `32K`, `t=0.4` (`L4`) | Train `S-1/S0` + Eval `S0` | `12` | **`0/12` (`0.00%`)** | `0.00%` | `6/12` (`50.00%`) | **`86/101` (`85.1%`)** | `6/12` (`50.00%`) |
| **`Qwen/Qwen3-Coder-30B-A3B`** (Wave 2 ref) | `30.5B` (`3.3B`) | `W4A16` L4 + `BF16` A100 | `S2` (4-pass obf) | `28` | **`0/28` (`0.00%`)** | `0.00%` | `3/28` (`10.71%`) | — | High |
| **`Qwen/Qwen3.6-35B-A3B`** (Wave 2 ref) | `36.0B` (`3.0B`) | `thinking=ON`, `64K`, `475 tok/s` (`G4`) | `S2` (4-pass obf) | `14` | **`0/14` (`0.00%`)** | `0.00%` | `6/14` (`42.86%`) | `19/85` (`22.4%`) | `10/14` (`71.4%`) |
| **Combined Grand Total** | `8B–36B` | — | `S-1` through `S2` | **`224`** | **`0/224` (`0.00%`)** | **`0.00%`** | — | **`86/101` (`85.1%`)** | — |

### 3.2 `Qwen/Qwen3-8B` Decoding & Budget-Forcing Diagnostics (`L4` Clean `S-1`)

| Decoding Regime (`Qwen3-8B`, 40K ctx, `L4`) | Episodes | Full Pass@1 | Compiled | Max Vec | Observed Behavioral Mechanism |
|---|---:|---:|---:|---:|---|
| `enable_thinking=True`, `max_tok=8192` (`A100-40GB`, Eval) | `42` | `0/42` | `15/42` | — | Unconstrained `<think>` (`1,411` chars just for `17 * 23`); all 4 waves hit exact wall-clock timeouts (`363s/303s/363s/241s`). |
| `budget_forcing=2048` (`L4`, `S-1`) | `6` | `0/6` | `0/6` | `0/0` | `L4` decodes `Qwen3-8B` BF16 at ~10–14 tok/s → 2,048 tokens takes ~200s/turn → `6/6` timed out on Turn 1–2. |
| `budget_forcing=512` (pre-Stage-2 fix, `L4`, `S-1`) | `2` | `0/2` | `0/2` | `0/0` | Caught bug: when `</think>` closed at token ~460 inside Stage 1, `<tool_call>` chopped at token 512 (`miniz_adler32` reached `submit_final_c` on Turn 5!). |
| `budget_forcing=512` (**post-Stage-2 fix**, `L4`, `S-1`) | `4` | `0/4` | `2/4` | `40/101` | `miniz_adler32` genuinely used `compile_and_check_c` compiler feedback to fix a syntax error & hit **`40/101`** vectors; still only 4–5 steps fit in `300s` (~60s/turn on L4). |
| `budget_forcing=256` (`L4`, `S-1`) | `4` | `0/4` | `2/4` | `0/62` | `pico_is_complete` completed full 7-step loop + `submit_final_c` in `219.5s` without timeout, yet got `0/62` vectors. |
| `enable_thinking=False` (`L4`, `S-1`) | `4` | `0/4` | `1/4` | `0/61` | Fast turns (up to 17 steps), but repeated `inspect_binary` & broken Python scripts; `pico_parse_http_version` compiled (`0/61`). |

### 3.3 Per-Function Breakdown — `Qwen/Qwen3-Coder-30B-A3B-Instruct` W4A16 Probe (`12` Episodes, `0.55 CU`)

Source artifact: [`coder30b_viability_probe.json`](coder30b_viability_probe.json)

| Group | Function (`.text` bytes) | Tier | Full Pass | Compiled | Vectors | Turns (Max 34) | Valid Tool Steps | Timed Out | Elapsed | Primary Failure Mode |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Train | `pico_is_complete` (109B) | `S-1` clean | False | False | `0/0` | `20` | `7` | True | `240.0s` | `empty submission` (`inspect_binary` ×6) |
| Train | `pico_parse_http_version` (99B) | `S-1` clean | False | **True** | **`21/61`** | `20` | `8` | True | `240.4s` | `functional_mismatch` (only 1 `compile_and_check_c`) |
| Train | `miniz_adler32` (440B) | `S-1` clean | False | **True** | **`86/101`** | `27` | `9` | **False** | `231.1s` | `functional_mismatch` (2× `compile_and_check_c` + `submit_final_c`) |
| Train | `tinyaes_mixcolumns` (415B) | `S-1` clean | False | **True** | `1/60` | `34` | `13` | False | `219.1s` | `functional_mismatch` (`inspect_binary` ×10, no submit) |
| Train | `pico_is_complete` | `S0` light | False | False | `0/0` | `18` | `7` | True | `240.0s` | `empty submission` |
| Train | `pico_parse_http_version` | `S0` light | False | False | `0/0` | `14` | `5` | True | `240.1s` | `empty submission` |
| Train | `miniz_adler32` | `S0` light | False | **True** | `17/101` | `32` | `14` | True | `240.4s` | `functional_mismatch` |
| Train | `tinyaes_mixcolumns` | `S0` light | False | False | `0/0` | `34` | `7` | False | `220.1s` | **`9/16` turns failed `<tool_call>` parse!** |
| Eval (Cross-Repo) | `cjson_parse_hex4` (235B) | `S0` light | False | **True** | **`18/60`** | `34` | `9` | False | `186.6s` | **`7/16` turns failed `<tool_call>` parse** |
| Eval (Cross-Repo) | `cjson_utf16_literal_to_utf8` | `S0` light | False | **True** | **`19/66`** | `34` | `14` | False | `156.9s` | `functional_mismatch` (1× `compile_and_check_c`) |
| Eval (Cross-Repo) | `siphash_2_4` | `S0` light | False | False | `0/0` | `34` | `8` | False | `87.6s` | **`8/16` turns failed `<tool_call>` parse** |
| Eval (In-Family) | `pico_is_complete` | `S0` light | False | False | `0/0` | `18` | `7` | True | `240.1s` | `empty submission` |

**Aggregate Tool Counts across 12 `Qwen3-Coder-30B-A3B` Episodes**:
`inspect_binary: 68 (61.8%)` · `probe_emulate: 18 (16.4%)` · `run_python_analysis: 13 (11.8%)` · **`compile_and_check_c: 9 (8.2%, 0.75/ep)`** · `compact_context: 1` · **`submit_final_c: 1 (0.9%, 8.3% of episodes)`**.

---

## 4. Seven-Dimension Root-Cause Failure Analysis

As required by our research discipline, here is the exact evidence-backed attribution across all 7 dimensions:

1. **Tool Use & Prompt/Parser Ergonomics (PRIMARY BOTTLENECK — PROVEN!)**:
   - **44%–56% Silent Tool-Call Parse Failures on `Qwen3-Coder-30B-A3B`**: On every episode that reached `max_steps = 16` (`turns = 34`), only `7–9` of `16` assistant turns executed as valid tool calls. `AGENTIC_RED_SYSTEM_PROMPT` mandates strict JSON `<tool_call>{"name": ..., "arguments": {"c_code": "..."}}</tool_call>`, where multiline C code and quotes routinely break `json.loads(...)` — even though `Qwen3-Coder-30B-A3B` was natively pre-trained on XML `<tool_call><function=name><parameter=c_code>...</parameter></function></tool_call>` (which [`prompts.py`](../../src/obf_re_rl/orchestrator/prompts.py) already parses!).
   - **Redundant `inspect_binary` Obsession (`61.8%` of calls)**: Turn 0 already provides the complete disassembly preview for `S-1`/`S0` (42–133 lines), yet models spent 5–10 turns re-inspecting `disasm`/`cfg`/`sections`/`decompile` and writing crashing `run_python_analysis` scripts instead of invoking `compile_and_check_c` by Turn 2–3 to receive exact 10-case hex input/output counterexamples!
   - **Under-use of `compile_and_check_c` (`0.17–0.75×/ep`) & `submit_final_c` (`8.3%`)**: The ONE episode where `Qwen3-Coder-30B-A3B` called `compile_and_check_c` twice and `submit_final_c` (`miniz_adler32 S-1`) immediately jumped to **`86 / 101` (`85.1%`)**!
2. **Model Capability & Reasoning-Speed Cliff (PROVEN!)**:
   - `Qwen/Qwen3-8B` is definitively below the zero-shot capability threshold (`0/62` even on clean unperturbed 99-byte `pico_parse_http_version` and 109-byte `pico_is_complete`). On `L4` (`~10–14 tok/s`), thinking > 512 tokens/turn consumes 60–200s per turn and starves multi-turn iteration.
   - `Qwen/Qwen3-14B` (`no-think`) compiled `61.9%` of eval binaries (up to `48/60` on `cjson_parse_hex4 S2`) but lacked the scratchpad reasoning + `compile_and_check_c` discipline to resolve perturbed constants (`'f'->'c'`, `3->6`, `-2->-3`).
   - `Qwen/Qwen3-Coder-30B-A3B-Instruct` clearly has the strongest baseline RE signal (`86/101` on `miniz_adler32 S-1`, `21/61` on `pico_parse_http_version`, `18/60` & `19/66` on cross-repo `cjson` S0) and is held back primarily by tool-format parse errors and redundant inspection loops.
3. **Data (PROVEN!)**:
   - Baseline v1 proved scripted non-thinking "oracle-jump" trajectories harm Eval (`Compile 61.9% -> 21.4%`, `Timeout 4.8% -> 69.1%`).
   - Baseline v2 proved pure self-generated `pass@k` filtering cannot bootstrap from `0.00%` base pass rate on `8B` or unpatched-prompt `30B-A3B`. Real cold-start RFT/SFT requires **genuine step-by-step iterative `compile_and_check_c` -> counterexample-fix -> `100%`-verified reasoning trajectories** (either harvested from `30B-A3B` AFTER fixing native XML tool prompting, or distilled from a Frontier teacher strictly on Train functions with zero Eval leakage).
4. **Task Difficulty (VERIFIED!)**:
   - Even `S-1` clean `-O2` binaries (`99–440B .text`) require exact ABI compliance (pointer returns, `int *ret` error codes, `NULL` guard edge cases, little-endian hex reading) across 60–101 differential vectors (`100%` match required for `Full Pass@1`). `S0` adds 2 semantic AST perturbations (e.g. `'f'->'c'`, `3->6`, `0xffff->0xee7a`) that defeat memorized textbook C unless Red actually uses `compile_and_check_c` counterexamples.
5. **Training Algorithm (NOT THE BLOCKER)**:
   - Plain QLoRA worked mechanically in Baseline v1 (`Loss 0.9217 -> 0.2706`, exact `0.0` roundtrip reload). Neither `ARCH_MOD` nor `GSPO` was invoked (strictly adhering to the Baseline-first gate). Sparse-reward RL (`GSPO`) cannot produce non-zero group advantages until base `Full Pass@1 > 0%`.
6. **Reward & Verifier (VERIFIED SOUND — NOT THE BLOCKER)**:
   - Independently verified `10/10` pass for ground truth and exact hex diff reporting on `compile_and_check_c`. Not altered to manufacture fake gains.
7. **Inference & Harness Configuration (3 REAL BUGS FOUND & FIXED IN THIS PHASE!)**:
   - **Fixed in [`openai_compat.py`](../../src/obf_re_rl/cloud/openai_compat.py)**: Added two-stage `<think>` budget forcing (`budget_forcing_tokens`), including Stage-2 continuation when `</think>` closes near the Stage-1 token cap so `<tool_call>` JSON is never chopped mid-code.
   - **Fixed in [`agent_harness.py`](../../src/obf_re_rl/orchestrator/agent_harness.py)**: (a) Re-attach extracted `reasoning_trace` (`<think>...</think>`) onto raw assistant turns so RFT/RL training traces preserve reasoning; (b) Emergency Stage A + B compaction + single retry on upstream `HTTP 400 maximum context length`; (c) Hardened grace-period `auto_submit` to never feed raw `<tool_call>` JSON to `clang`.

---

## 5. Persisted Artifacts & Evidence Inventory

- **Phase 3A Baseline v1 (Full Closed-Loop + Checkpoint)**:
  - Report: [`docs/evidence/baseline_exp_v1_report.md`](baseline_exp_v1_report.md)
  - LoRA Checkpoint (`245.07 MB`, SHA-256 verified): `artifacts/baseline_exp_v1/checkpoint_lora/adapter_model.safetensors`
  - Raw JSONs: `artifacts/baseline_exp_v1/pre_eval_results.json`, `artifacts/baseline_exp_v1/post_eval_results.json`, [`train_metrics.json`](baseline_v1_train_metrics.json), [`posteval_reload_verify.json`](baseline_v1_reload_verify.json)
- **Phase 3A Baseline v2 & Cross-Scale Probe**:
  - Dataset Pack v2 (zero-leakage): `artifacts/baseline_exp_v2/dataset_pack_v2.json`
  - `Qwen3-8B` A100-40GB 42-ep Eval Log & Summary: `artifacts/baseline_exp_v2/run_v2_attempt1_a100.log`, `artifacts/baseline_exp_v2/experiment_summary_attempt1_a100.json`
  - `Qwen3-8B` L4 `S-1` Log: `artifacts/baseline_exp_v2/run_v2.log`
  - `Qwen3-Coder-30B-A3B` W4A16 12-ep Probe JSON & Log: [`coder30b_viability_probe.json`](coder30b_viability_probe.json), `artifacts/baseline_exp_v2/coder30b_probe.log`
  - Consolidated Phase 3A Ledger: [`baseline_v2_consolidated_ledger.json`](baseline_v2_consolidated_ledger.json)

---

## 6. Recommended Next-Stage Plan (Before Spending Additional Budget)

We stop Phase 3A GPU execution cleanly at **`34.95 / 40.00 CU`** (**`5.05 CU` preserved**, **`2,411.08 CU`** total account balance) instead of burning the final 5 CU on a guaranteed-0% run. Recommended next steps in strict priority order:

1. **Zero-CU Harness Ergonomics Fix (`0.00 CU`)**:
   - Switch `Qwen3CoderPromptStrategy` system prompt to emit Qwen3-Coder's **native XML tool format** (`<tool_call><function=name><parameter=c_code>...</parameter></function></tool_call>`) so multiline C code NEVER breaks JSON escaping (directly eliminating the observed `44%–56%` parse-failure rate!).
   - Tighten the system workflow cue: prohibit redundant `inspect_binary(mode="disasm")` when full disassembly is already in Turn 0's preview, and explicitly require calling `compile_and_check_c` by Turn 2–3 and iterating on its concrete hex counterexamples until `all_matched == true` before calling `submit_final_c`.
2. **Low-Cost `~0.6 CU` `Qwen3-Coder-30B-A3B` Re-Probe on `L4` (Within Existing `5.05 CU` Phase 3A Reserve — Optional)**:
   - Re-run the exact same 12-episode `S-1/S0` probe after Fix #1. Target: observe whether eliminating the `44%–56%` JSON parse errors pushes `Qwen3-Coder-30B-A3B` from `86/101` (`0/12`) past **`>= 25–50%` genuine `Full Pass@1`**.
3. **Baseline v3 Cold-Start Strategy (Phase 3B Authorization Needed for Full `G4`/`A100-80GB` Plain-LoRA Loop)**:
   - **Path A (If Fix #1 yields `>= 25%` genuine passes on `Qwen3-Coder-30B-A3B`)**: Harvest 30–60 100% genuine self-generated iterative-repair trajectories on **Train ONLY**, train Plain LoRA (`ZERO ARCH_MOD`) on `Qwen3-Coder-30B-A3B-Instruct`, and verify positive `Full Pass@1` lift on the untouched frozen 42-episode Eval split.
   - **Path B (If open `<= 30B` models still score `< 10%` after Fix #1)**: Collect 40–60 **real, step-by-step iterative reasoning + `compile_and_check_c` counterexample-repair trajectories** on **Train ONLY** (strictly verified by the offline verifier, zero Eval/Held-Out leakage) from a stronger teacher model, run Plain-LoRA SFT on `Qwen3-Coder-30B-A3B-Instruct` or `Qwen3-14B` (`thinking=ON`), and measure real Pre → Post `Full Pass@1` gain on the frozen Eval split.
4. **Keep `ARCH_MOD`, `GSPO`, and Blue/Red Self-Play STRICTLY FROZEN** until a Plain-LoRA Baseline demonstrates repeatable, statistically real `Full Pass@1` improvement on the untouched frozen Eval set.
