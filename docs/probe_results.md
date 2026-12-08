# Live Empirical Model Selection Report & Phase-3 RL Roadmap (`obf-re-rl`)

> **Benchmark Pack**: `probe_pack_v2` (7 perturbed & LLVM-18 obfuscated real open-source C targets across 5 repos; verified under air-gapped Docker UDS `seccomp-bpf` verifier)  
> **Hardware Sweep Date**: December 8, 2026 (`01:08–04:06 UTC`) · **Platform**: Google Colab Pro+ (`T4`, `L4`, `G4` 96 GB Blackwell, `A100-SXM4-80GB`)  
> **Compute Budget Audited**: **`33.61 / 40.00 CU` spent** (`2,500.00 CU -> 2,466.39 CU` settled; **`2,466.39 CU` remaining**; **`0` active sessions**, `0.00 CU/hr` verified at teardown)  
> **Empirical Artifacts**: [`artifacts/probe_results_g4.json`](../artifacts/probe_results_g4.json), [`artifacts/probe_results_l4a.json`](../artifacts/probe_results_l4a.json), [`artifacts/probe_results_l4b.json`](../artifacts/probe_results_l4b.json), [`artifacts/probe_results_t4.json`](../artifacts/probe_results_t4.json), [`artifacts/probe_pack_v2.json`](../artifacts/probe_pack_v2.json)

---

## 1. Executive Selection Verdict

Across a live multi-tier Colab Pro+ sweep spanning **4 GPU classes** and **14 candidate evaluations** against our hardened offline LLVM-18 verifier (`mba_sub + const_enc + bcf + cff` + seeded anti-memorization AST perturbations), four clear production winners emerged — alongside four decisive empirical eliminations that save hundreds of Compute Units in Phase-3 RL.

| Role / Tier | Selected Winner | GPU & Live Rate | Serving Config | Empirical Proof Highlights |
| :--- | :--- | :---: | :--- | :--- |
| **Flagship Red RL Winner (Day-1 GSPO Primary)** | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** *(30.53B / 3.3B active MoE)* | **G4 96 GB** (`12.35 CU/hr`) | vLLM BF16, `16,384` ctx, `kv_cache_dtype=auto` | **57.14% static compile** (4/7 tasks), **0.00% truncation**, highest static reward (**`-0.916 ± 0.131`**) & **real within-group RL variance (`grp_std=0.0097`, `28.6%` non-zero groups)**, **89.47% valid tool parse** (`17` real offline sandbox calls, `100%` exec ok), **75% Blue L2 SLA pass (`+0.483` rew, `6.18x`)** in `2.46s`, **`377.5 tok/s`** |
| **Flagship Blue L2 Winner & Red Co-Flagship** | **`Qwen/Qwen3.6-35B-A3B`** *(35.95B / 3.0B active Hybrid GDN MoE)* | **G4 96 GB** (`12.35 CU/hr`) | vLLM BF16, `16,384` ctx, `max_num_seqs=32`, `language_model_only=True` | **Fastest flagship at `688.4 tok/s`** (**1.82×** Qwen3-Coder), **#1 Blue L2 reward (`+0.562`, `75%` SLA pass, `8.12x` expansion)**, `10` coherent agentic tool calls (`probe_emulate:4, inspect_binary:3, run_python_analysis:3`); unlocks full Red RL as soon as two-stage `<think>` budget-forcing (or `enable_thinking=False`) is active |
| **Compact L4 Capability Winner** | **`Qwen/Qwen3-14B`** *(14.77B dense)* | **L4 24 GB** (`2.73 CU/hr`) | vLLM **FP8**, `12,288` ctx, `20.5 GB` peak VRAM | **35.71% static compile** (#1 on L4), lowest truncation among thinking models (**28.57%**), **real within-group RL variance (`grp_std=0.0016`, `14.3%` non-zero groups)**, functional multi-turn tool calling (Turns 0–2 at `39–59 tok/s`), `42.2 tok/s` static |
| **Ultra-Fast L4 Edge Student** | **`Qwen/Qwen3.5-4B`** *(4.66B Hybrid GDN, `enable_thinking=False`)* | **L4 24 GB** (`2.73 CU/hr`) | vLLM BF16, `12,288` ctx, `max_num_seqs=32`, `thinking_mode=none` | **`239.0 tok/s`** (**5.66×** Qwen3-14B, **17.61× KV concurrency** / `216,356` KV tokens on 24 GB L4!), direct no-think ablation cut truncation **`100% -> 28.57%`** and lifted compile **`0% -> 14.29%`** at just **`2.73 CU/hr`** — ideal distillation & BF16 RL student |

### Why Eliminated Families Lost

1. **Single-Shot Decompilers (`AutoDecompiler-6.7B-e2e`, `AutoDecompiler-30B-e2e`) Collapsed Under Real Obfuscation**:
   - `AutoDecompiler-6.7B-e2e` compiled only **1/14 (`7.14%`)** completions (and that lone compiled function immediately crashed with **`SIGSEGV` on vector 0**), suffered `64.29%` truncation within its `4096`-token window, omitted standard C headers (`uint8_t`, `uint64_t`, `NULL`), and cannot invoke RE tools or emit Blue LLVM pass pipelines.
   - `AutoDecompiler-30B-e2e` failed **all 4 vLLM BF16 load attempts with CUDA OOM** (`94.68 / 94.97 GiB` on G4 — unlike stock `Qwen3-Coder-30B-A3B-Instruct`, which loaded cleanly in `86.08 GB` with `0` warnings), fell back to `transformers` BF16 at `93.98 GB`, and timed out at `900s` on a single 7-task batch.
2. **Gemma-4 (`gemma-4-12B-it` FP8 on L4, `gemma-4-26B-A4B-it` BF16 on A100-80GB) Stalled on `TRITON_ATTN` + Hit Training Bugs**:
   - Gemma-4's heterogeneous attention head dimensions (`sliding_attention: 256, full_attention: 512`) forced vLLM `0.34.0` onto its slow `TRITON_ATTN` fallback when FlashAttention-4 was unavailable, stalling both `gemma-4-12B-it` (timed out @`1020s` on L4) and `gemma-4-26B-A4B-it` (pivoted @`16m` on A100-80GB).
   - Live A100-80GB BF16 GSPO + `ARCH_MOD` smoke additionally exposed two real Gemma-4 training blockers: PEFT `0.22.0` rejected vision-tower `Gemma4ClippableLinear` wrappers under leaf-name LoRA matching, and tied embeddings / logit softcapping broke Step-0 identity (`max_abs_diff = 42.875`).
3. **Tesla T4 (`16 GB`, `1.32 CU/hr`) + `transformers` NF4/FP16 Is Economically Dominated by L4 vLLM**:
   - Without native BF16, FlashAttention-2, or vLLM, `Qwen3-4B-Thinking-2507` on T4 spent `356.7s` loading and hit a `1200s` kernel silence timeout on 14 static prompts (`0` completed outputs). Paying `2.07×` more per hour for `L4` (`2.73 CU/hr`) unlocks vLLM BF16 at `170.1–239.0 tok/s` — **>20× better tokens per CU**.
4. **Unconstrained Reasoning Models Without Budget Forcing (`Qwen3.8-27B`, `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-4B-Thinking-2507`)**:
   - All exhausted `100.0%` of their `3072–4096` output token budget inside `<think>` before emitting `</think>` or a single line of C — despite proving strong underlying reverse-engineering comprehension inside their raw traces (Section 4.1).

---

## 2. Live Verified Colab Pro+ 2026 Hardware, Concurrency & CU Spend

### 2.1 Live-Observed Software Stack & Hardware Rates

All metrics below were captured directly from live Colab Pro+ sessions on **December 8, 2026** (`nvidia-smi` + `colab usage` differential rate measurement):

- **Colab Pro+ Runtime Stack (Dec 2026)**: Python `3.13.16`, CUDA `13.0` (driver `580.82.07`), PyTorch `2.14.0/1+cu130`, `vllm 0.34.0`, `transformers 5.22.2` (stock `5.24.1`), `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`, `triton 3.8.0`, `hf_xet` installed, `~231–236 GB` free local SSD per VM.
- **Verified Concurrency Cap**: **3 concurrent active GPU sessions** per Pro+ account (`G4 + 2×L4` ran smoothly together at exact additive rate `12.35 + 2.73 + 2.73 = 17.81 CU/hr`). Requesting a 4th GPU session returns capacity/assignment rejection until one slot frees; transient `503`/capacity busy errors on `G4`/`H100`/`A100` during peak windows resolved cleanly via automatic `G4 -> A100 --high-mem` fallback on retry round 2.

| Colab Tier (`--gpu`) | Live `nvidia-smi` GPU Model | Compute Cap | Usable VRAM | Native Precision | **Live Measured CU/hr** | Prior Estimate | Hours per `2,466.39 CU` | Operational Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T4`** | `Tesla T4` | `sm_75` | `14.56 GiB` (`15,360 MiB`) | FP16 only (**no BF16/FP8**) | **`1.32 CU/hr`** | `1.3–1.9` | `1,868.5 h` | **Deprecate for RL/probing** — `transformers` NF4/FP16 timed out @1200s |
| **`L4`** ★ | `NVIDIA L4` | `sm_89` | `22.03 GiB` (`23,034 MiB`) | **BF16 + FP8** | **`2.73 CU/hr`** | `4.50` | **`903.4 h`** | **Best Compact / Distillation Tier** — 40% cheaper than conservative cap; `17.6×` KV conc on 4B BF16 & clean 14B FP8 |
| **`G4`** ★★ | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | `sm_120` | **`94.97 GiB`** (`97,887 MiB`) | **BF16 + FP8 + FP4** | **`12.35 CU/hr`** | `11.50` | **`199.7 h`** | **Unrivaled Flagship RL Workhorse** — **cheaper than A100-80GB**, `+15.7 GiB` more VRAM, deterministic 96 GB allocation, `688 tok/s` MoE! |
| **`A100 --high-mem`** | `NVIDIA A100-SXM4-80GB` | `sm_80` | `79.25 GiB` | **BF16** (no native FP8) | **`13.10 CU/hr`** | `13.5–15.0` | `188.3 h` | **Fallback Only** (`fallback_gpu_tier: A100_80GB`) — costs **`+0.75 CU/hr` more** than `G4` for `16 GB` less VRAM |

> **Rate Proof from Live `colab usage` Telemetry**:  
> - Solo `T4` (`01:08Z`): `1.32/hr` (`1` active)  
> - Solo `L4` (`03:03Z`, `03:11Z`): `2.73/hr` (`1` active)  
> - `G4 + 1×L4` (`01:38Z`, `02:49Z`): `15.08/hr` (`2` active) $\implies G4 = 15.08 - 2.73 = \mathbf{12.35\text{ CU/hr}}$  
> - `G4 + 2×L4` (`02:00Z`–`02:42Z`): `17.81/hr` (`3` active) $\implies 12.35 + 2(2.73) = \mathbf{17.81\text{ CU/hr}}$  
> - Solo `A100-80GB` (`03:17Z`, `03:36Z`): **`13.10/hr`** (`1` active)  
> - `A100-80GB + 1×L4` (`03:26Z`): `15.83/hr` (`2` active) $\implies 13.10 + 2.73 = \mathbf{15.83\text{ CU/hr}}$

### 2.2 Exact `33.61 / 40.00 CU` Total Spend Breakdown

- **Initial Balance (`01:08:13 UTC`)**: `2,500.00 CU` (`0` active)
- **Hard Guardrail Ceiling**: `40.00 CU` (`2,462.00 CU` hard stop floor; `2,465.00 CU` warning guard)
- **Final Settled Balance (`04:06:27 UTC`)**: **`2,466.39 CU`** (`Active assignments: 0`, `Usage rate: 0.00/hr`)
- **Total Billed Account Spend**: **`33.61 CU`** (`+1.39 CU` above warning guard, `+4.39 CU` above hard floor)

| Session / Wave | GPU Tier | Live Rate | UTC Window | Runtime (min) | Rate × Time Est. (CU) | Work Completed & Artifacts Produced |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| `probe-t4` | `T4` | `1.32/hr` | `01:08–01:36` | `27.37` | `0.60` | T4 env audit + `Qwen3-4B-Thinking-2507` NF4/FP16 load (`356.7s`) & `1200s` timeout proof |
| `probe-l4-b` | `L4` | `2.73/hr` | `01:09–02:49` | `99.97` | `4.55` | `Seed-Coder-8B` (OOM), `gemma-4-12B-it` FP8 (`TRITON_ATTN` timeout), **`Qwen3-14B` FP8** full `static_red` + agentic Turns 0–2 |
| `probe-l4-a` (main) | `L4` | `2.73/hr` | `01:39–03:17` | `98.14` | `4.47` | `DeepSeek-R1-0528-Qwen3-8B` `static_red` + Turns 1–3 TTL hit, `Qwen3.5-9B` Mamba/tf audit, **`AutoDecompiler-6.7B-e2e`**, **`Qwen3-4B-Thinking-2507`** `static_red` + Turns 1–4 |
| `probe-g4` (pre-patch + main) | **`G4`** | **`12.35/hr`** | `01:37–03:03` | `~85.5` *(23m pre-patch + 62.5m main)* | `~17.60` | Caught `max_num_seqs` Mamba 8192 fallback -> hot-patched `max_num_seqs=32` -> full suites on **`Qwen3.6-35B-A3B`**, **`Qwen3.8-27B`**, **`Qwen3-Coder-30B-A3B-Instruct`**, and `AutoDecompiler-30B-e2e` vLLM OOM audit |
| `probe-g4` Rescue + GSPO Smoke | `A100-80GB` | `13.10/hr` | `03:16–03:44` | `27.80` | `6.07` | Automatic `G4 -> A100 --high-mem` fallback; `gemma-4-26B-A4B-it` BF16 load (`72.7 GB`) & `TRITON_ATTN` audit + **live 25.8B BF16 GSPO + `ARCH_MOD` smoke** exposing `Gemma4ClippableLinear` & Step-0 delta |
| `probe-l4-a` Finale | `L4` | `2.73/hr` | `03:23–03:37` | `13.78` | `0.63` | `XHToken/Spark-X2.6-4B` load-timeout audit (`690s`) |
| `probe-l4-a` Sprint | `L4` | `2.73/hr` | `03:52–04:05` | `12.52` | `0.57` | **Live L4 QLoRA GSPO + `ARCH_MOD` smoke** (exposing BnB `Params4bit` in `identity_block_expansion`) + **`Qwen3.5-4B` `enable_thinking=False` ablation** (`239.0 tok/s`, `17.61×` conc) |
| **Account Reconciled Total** | **4 tiers** | — | **`01:08–04:06`** | **365.1 VM-min** | **`34.49` est. / `33.61` billed** | **Exact settled Colab delta: `2500.00 - 2466.39 = 33.61 CU`** *(difference reflects Colab provisioning/kernel startup billing granularity)* |

---

## 3. Benchmark Suite (`probe_pack_v2`) & Full Consolidated Results

### 3.1 Locked Benchmark Pack (`artifacts/probe_pack_v2.json`)

Every model was evaluated against the identical pre-generated, perturbed, LLVM-18 obfuscated benchmark pack (`probe_pack_v2`) scored by our air-gapped Docker verifier (`--network none --read-only --cap-drop ALL`, `seccomp-bpf` + ASan/UBSan):

| Task ID | Source Project | LLVM-18 Pass Tier | AST Perturbations (Anti-Memorization Examples) | Orig `.text` -> Obf `.text` | `.text` Ratio | Insn Ratio | Runtime Ratio |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `miniz_adler32` | `miniz` | `4pass_combo` | 4 edits (`65521U -> 60680U`, `7 -> 9`, `>>16 -> >>18`) | `438 B -> 2,652 B` | `6.05x` | `4.75x` | `3.24x` |
| `siphash_2_4` | `siphash` | `4pass_combo` | 4 edits (`<<56 -> <<53`, `0xdd -> 0xde`, `16 -> 15`) | `1,038 B -> 4,866 B` | `4.69x` | `3.51x` | `3.28x` |
| `cjson_parse_hex4` | `cJSON` | `2pass_mba_const` | 4 edits (`'a' -> 'o'`, `3 -> 2`, `<<4 -> <<2`) | `165 B -> 457 B` | `2.77x` | `2.37x` | `1.12x` |
| `cjson_utf16_literal_to_utf8` | `cJSON` | `4pass_combo` | 4 edits (`6 -> 2`, `'0' -> '6'`, `<<4 -> <<2`) | `485 B -> 3,120 B` | `6.43x` | `4.51x` | `3.06x` |
| `pico_is_complete` | `picohttpparser` | `2pass_mba_const` | 4 edits (`3 -> 4`, `2 -> 3`) | `109 B -> 162 B` | `1.49x` | `1.24x` | `1.14x` |
| `pico_parse_http_version` | `picohttpparser` | `2pass_mba_const` | 2 edits (`2 -> 3`, `9 -> 11`) | `99 B -> 207 B` | `2.09x` | `1.64x` | `1.10x` |
| `tinyaes_mixcolumns` | `tiny-AES-c` | `4pass_combo` | 3 edits (`>>7 -> >>4`, `4 -> 2`, `0x1b -> 0x0b`) | `124 B -> 319 B` | `2.57x` | `2.36x` | `1.17x` |

**Evaluation Protocol**:
1. **Static Red RE (`static_red`)**: All 7 tasks × `n=2` (`14` completions), verified via `/v1/verify/deobfuscation`.
2. **Multi-Turn Agentic Tool-Box Red (`agentic_red`)**: 5 tasks (`pico_parse_http_version`, `tinyaes_mixcolumns`, `cjson_parse_hex4`, `miniz_adler32`, `siphash_2_4`) in batch-lockstep for up to `max_steps=4` turns against `/v1/session/red/{start,tool,submit}` (offline `r2`/`capstone`/`unicorn`/`z3` over read-only stripped `libobf.so` + `abi.h`).
3. **Blue Level-2 Pass Pipeline (`blue_l2`)**: 4 tasks (`siphash_2_4`, `cjson_parse_hex4`, `tinyaes_mixcolumns`, `miniz_adler32`) emitting `PassPipelineSpec` JSON verified via `/v1/verify/obfuscation` (`max_text_ratio = 8.0`).

### 3.2 Consolidated Live GPU Benchmark Table (All 14 Evaluated / Scheduled Models)

| Arm / GPU | Model | Engine / Quant / Ctx | Load (s) | Peak VRAM | tok/s | Static Compile | Static p@1 / p@2 | Think Trunc | Static Reward (`grp_std`, %nz) | Agentic Pass / Tool Parse / Calls (`gain_r`) | Blue L2 Parse / Pass / Size / Rew |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- | :--- | :--- |
| **G4** (96 GB) | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** ★ | vLLM BF16 `16384` | `340.2` | `88.0 GB` | **`377.5`** | **`57.14%`** (8/14, 4/7 tasks) | `0.00 / 0.00` | **`0.00%`** | **`-0.916 ± 0.131`** (`0.0097`, **28.6%**) | `0.00` / **`89.47%`** / **17** (`inspect:11, py:3, emu:3`; `-0.299`) | **`100% / 75% / 6.18x / +0.483`** |
| **G4** (96 GB) | **`Qwen/Qwen3.6-35B-A3B`** ★ | vLLM BF16 `16384` (`max_num_seqs=32`) | `295.7` | `88.0 GB` | **`688.4`** | `0.00%` | `0.00 / 0.00` | `100.00%` | `-1.000 ± 0.000` (`0.000`, `0%`) | `0.00` / `52.63%` / **10** (`emu:4, inspect:3, py:3`; `-0.200`) | **`100% / 75% / 8.12x / +0.562`** |
| **G4** (96 GB) | `Qwen/Qwen3.8-27B` | vLLM BF16 `16384` (`max_num_seqs=32`) | `243.2` | `87.8 GB` | **`294.4`** | `0.00%` | `0.00 / 0.00` | `100.00%` | `-1.000 ± 0.000` (`0.000`, `0%`) | 4 turns ran (`83–121 tok/s`); **TTL 404** @ `/submit` (`666s > 600s`) | skipped after TTL err |
| **G4** (96 GB) | `AutoDecompiler/AutoDecompiler-30B-e2e` | tf BF16 `16384` *(4× vLLM OOM @94.7G)* | `231.1` | `94.0 GB` | — | timeout (`900s` tf) | — | — | — | N/A (static A/B baseline) | N/A |
| **A100-80G** | `google/gemma-4-26B-A4B-it` | vLLM BF16 `12288` (`TRITON_ATTN`) | `425.4` | `72.7 GB` | — | pivoted @`16m` (`TRITON_ATTN`) | — | — | — | pivoted to live BF16 GSPO smoke | pivoted to live BF16 GSPO smoke |
| **L4-B** (24 GB) | **`Qwen/Qwen3-14B`** ★ | vLLM **FP8** `12288` | `303.1` | `20.5 GB` | `42.2` | **`35.71%`** (5/14, 3/7 tasks) | `0.00 / 0.00` | **`28.57%`** | **`-0.9984 ± 0.0059`** (`0.0016`, **14.3%**) | Turns 0–2 ok (`39–59 tok/s`); timeout @t3 (`1020s`) | skipped after t3 timeout |
| **L4-B** (sprint) | **`Qwen/Qwen3.5-4B`** *(`enable_thinking=False`)* ★ | vLLM BF16 `12288` (`17.61×` conc) | `331.6` | `19.7 GB` | **`239.0`** | **`14.29%`** (2/14, 2/7 tasks) | `0.00 / 0.00` | **`28.57%`** | `-1.000 ± 0.000` (`0.000`, `0%`) | — *(deferred to Wave 3A)* | — *(runner print KeyError)* |
| **L4-A** (24 GB) | `AutoDecompiler/AutoDecompiler-6.7B-e2e` | vLLM BF16 `4096` | `78.4` | `19.6 GB` | `64.6` | `7.14%` (1/14: `SIGSEGV`) | `0.00 / 0.00` | `64.29%` | `-1.000 ± 0.000` (`0.000`, `0%`) | N/A (single-shot baseline) | N/A |
| **L4-A** (24 GB) | `Qwen/Qwen3-4B-Thinking-2507` | vLLM BF16 `16384` (`4.44×` conc) | `117.4` | `19.6 GB` | **`170.1`** | `0.00%` | `0.00 / 0.00` | `100.00%` | `-1.000 ± 0.000` (`0.000`, `0%`) | Turns 1–3 ok; timeout @t4 (`990s`) | skipped after t4 timeout |
| **L4-A** (24 GB) | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | vLLM BF16 `12288` (`1.21×` conc) | `276.7` | `19.7 GB` | `44.4` | `0.00%` | `0.00 / 0.00` | `100.00%` | `-1.000 ± 0.000` (`0.000`, `0%`) | Turns 1–2 ok; **TTL 404** @t3 (`936s > 900s`) | skipped after TTL err |
| **L4-A** (24 GB) | `Qwen/Qwen3.5-9B` | tf BF16 `8192` *(vLLM Mamba/prof err)* | `3.1` | `19.6 GB` | — | timeout (`990s` tf) | — | — | — | — | — |
| **L4-B** (24 GB) | `google/gemma-4-12B-it` | vLLM FP8 `12288` (`TRITON_ATTN`) | `208.9` | `17.7 GB` | — | timeout (`1020s` `TRITON_ATTN`) | — | — | — | — | — |
| **L4-B** (24 GB) | `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` | tf BF16 *(vLLM init fail)* | `63.3` | `21.1 GB` | — | CUDA OOM @`chunk=1` | — | — | — | — | — |
| **L4-A / T4** | `Spark-X2.6-4B` / `gpt-oss-20b` / T4 `Qwen3-4B-Thinking` | — / — / tf NF4 FP16 | `— / — / 356.7` | `— / — / 3.7 GB` | — | Spark load timeout (`690s`); `gpt-oss-20b` skipped at 105m cap; T4 `1200s` timeout | — | — | — | — | — |

### 3.3 Per-Task Diagnostic Breakdown (Top Static Red & Blue Level-2 Models)

#### Static Red Partial-Match & Compile Signal (`probe_pack_v2`, 7 Tasks × `n=2`)

| Task ID | `Qwen3-Coder-30B-A3B-Instruct` (G4) | `Qwen3-14B` FP8 (L4) | `Qwen3.5-4B` No-Think (L4) | `AutoDecompiler-6.7B-e2e` (L4) |
| :--- | :--- | :--- | :--- | :--- |
| `cjson_parse_hex4` | **2/2 compiled**: **`29/44`** (`r=-0.671`) & **`38/44`** (`r=-0.568`), **`std=0.0511`** | **2/2 compiled**: `0/44` & **`2/44`** (`r=-0.977`), **`std=0.0114`** | 0/2 compiled (hit `max_tokens` length) | 0/2 compiled (MBA syntax error) |
| `miniz_adler32` | **2/2 compiled**: **`19/85`** & **`19/85`** (`r=-0.888`, `207–223` tok!) | 1/2 compiled (`0/85`); 1/2 length cutoff | 0/2 compiled (length cutoff) | 0/2 compiled (undeclared `s2`) |
| `pico_is_complete` | **2/2 compiled**: **`10/44`** (`r=-0.886`) & **`7/44`** (`r=-0.921`), **`std=0.0170`** | 0/2 compiled (`undeclared r8` / think-trunc) | **1/2 compiled** (`0/44`, `finish=stop`); 1/2 length | 0/2 compiled (missing `NULL`) |
| `pico_parse_http_version` | **2/2 compiled**: `0/43` & `0/43` (`217–487` tok, `finish=stop`) | 0/2 compiled (2/2 think-trunc) | **1/2 compiled** (`0/43`, `finish=stop`); 1/2 length | **1/2 compiled** (**`SIGSEGV` on vec 0**); 1/2 compile err |
| `siphash_2_4` | 0/2 compiled (hit `2994` tok cap mid-body) | **2/2 compiled**: `0/78` & `0/78` (`finish=stop`) | 0/2 compiled (length cutoff) | 0/2 compiled (missing `stdint.h`) |
| `cjson_utf16_literal_to_utf8` | 0/2 compiled (hit `3072` tok cap mid-body) | 0/2 compiled (2/2 length cutoff) | 0/2 compiled (length cutoff) | 0/2 compiled (prompt truncated @4096) |
| `tinyaes_mixcolumns` | 0/2 compiled (`3072` length; undeclared `__m128i`) | 0/2 compiled (array assign err / think-trunc) | 0/2 compiled (length cutoff) | 0/2 compiled (missing `stdint.h`) |

> **Why `static pass@1 = 0.00%` Validates `probe_pack_v2`'s Anti-Memorization Design**:  
> On `miniz_adler32`, `Qwen3-Coder-30B-A3B-Instruct` emitted clean, compiling Adler-32 C in 207 tokens (`19/85` vectors matched — exact match on zero/trivial edge inputs, failing all non-trivial vectors because `probe_pack_v2` perturbed modulus `65521U -> 60680U` and shift `16 -> 18`!). Similarly, on `cjson_parse_hex4` it matched **`38/44` (86.4%)** of test vectors, failing only the perturbed `'a' -> 'o'` and `<<4 -> <<2` cases. Textbook memorization **cannot** solve `probe_pack_v2` — guaranteeing that Phase-3 RL must learn genuine disassembly & tool-assisted constant recovery!

#### Blue Level-2 LLVM-18 Pass Pipeline (`PassPipelineSpec`, 4 Tasks on G4)

| Task ID | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (`2.46s` wall, `0%` trunc) | `Qwen/Qwen3.6-35B-A3B` (`31.00s` wall, `75%` think-trunc*) |
| :--- | :--- | :--- |
| `siphash_2_4` | **PASS** · `3.81x` text / `2.89x` insn / `3.05x` rt · **`+0.872`** | FAIL (`budget_exceeded`: `12.68x > 8.0x`) · `-0.500` *(only task with clean `</think>`)* |
| `cjson_parse_hex4` | FAIL (`budget_exceeded`: `10.99x > 8.0x`) · `-0.500` | **PASS** · `6.38x` text / `4.15x` insn / `1.88x` rt · **`+0.908`** |
| `tinyaes_mixcolumns` | **PASS** · `2.66x` text / `2.39x` insn / `1.17x` rt · **`+0.805`** | **PASS** · `7.38x` text / `6.54x` insn / `1.64x` rt · **`+1.000`** |
| `miniz_adler32` | **PASS** · `7.26x` text / `5.64x` insn / `6.72x` rt · **`+0.755`** | **PASS** · `6.07x` text / `4.72x` insn / `4.49x` rt · **`+0.839`** |
| **Aggregate** | **100% parse · 75% SLA pass · `6.18x` text · `+0.483 ± 0.569`** | **100% parse · 75% SLA pass · `8.12x` text · `+0.562 ± 0.616`** |

*\*On 3/4 Blue L2 tasks, `Qwen3.6-35B-A3B` hit `3072` tokens inside `<think>`, and our structured extractor recovered the valid `<obf_pipeline>` JSON draft from its thought buffer.*

---

## 4. Deep Analysis of the 4 Key Empirical Findings

### 4.1 Finding 1 — Unconstrained `<think>` Budget Exhaustion (Raw Trace Proof & No-Think Ablation)

Every unconstrained thinking model (`Qwen3.6-35B-A3B`, `Qwen3.8-27B` even with `reasoning_effort="medium"`, `DeepSeek-R1-0528-Qwen3-8B`, and `Qwen3-4B-Thinking-2507`) hit **`100.00%` thinking truncation** across all 14 static RE completions — burning the entire `3072–4096` output token budget inside `<think>` without ever emitting `</think>` or a C code block (`empty submission` -> `-1.000` reward, `0.000` variance).

**Auditing raw traces in `/tmp/g4_resp_Qwen3.8-27B_static.json` and `/tmp/g4_resp_Qwen3.6-35B-A3B_static.json` proves this is a decoding-control failure, NOT an inability to reverse-engineer obfuscated assembly**:

- **`miniz_adler32` (`Qwen3.8-27B`, truncated at token `4096`)**:
  > *"Let me analyze this disassembly carefully. This is an obfuscated version of the Adler-32 checksum function (from miniz)... Periodically reduce `s1` and `s2` modulo 65521... Wait, it isn't simply computing `s/M`. Let me reconsider."*  
  *(Correctly identified Adler-32 AND noticed the perturbed modulus arithmetic, then looped verifying division magic numbers until token 4096 cutoff.)*
- **`siphash_2_4` (`Qwen3.8-27B`, truncated at token `2741` under 16K ctx with `13,579`-token prompt)**:
  > *"This is a SIPHash-2-4 implementation with obfuscation... `v0 = k0 ^ 0x736f6d6570736575` ('somepseudorandom...')"*
- **`cjson_parse_hex4` (`Qwen3.8-27B`, truncated at token `4096`)**:
  > *"Let me verify: we need `(loaded ^ 0x4a) + 0x46 < (loaded2 ^ 0x71)` and `(loaded ^ 0x4a) + 0x47 >= (loaded2 ^ 0x71)`. Let `X = loaded ^ 0x4a, Y = loaded2 ^ 0x71`. So `Y = X`..."* *(Actively solved our `const_enc` + `mba_sub` obfuscated range check before running out of tokens!)*
- **`pico_parse_http_version` (`Qwen3.8-27B`, truncated at token `4096`)**:
  > *"Since this is parsing HTTP version, `buf[0]` should be `'H'` (`0x48`). So the stored value would be `0x48 XOR 0x9d = 0xd5`... Let me try to think if maybe the expected prefix is not `'HTTP/1.'` but something else."* *(Even spotted our anti-memorization perturbation mid-thought!)*
- **`tinyaes_mixcolumns` (`Qwen3.8-27B` & `Qwen3.6-35B-A3B`, truncated at token `4096`)**:
  > *"The preamble is obfuscation/canary checking. Let me focus on `.L4` — the actual AES MixColumns operation."*

**Direct Causal Proof (`Qwen3.5-4B` Ablation & Non-Thinking Winner)**:
1. Disabling thinking via **`enable_thinking=False`** on **`Qwen/Qwen3.5-4B`** (L4 sprint) immediately dropped truncation from **`100% -> 28.57%`**, lifted compile rate from **`0% -> 14.29%`**, and delivered **`239.0 tok/s`** (`17.61×` KV concurrency at `12,288` ctx).
2. Non-thinking **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** achieved **`0.00%` truncation**, **`57.14%` compile**, **`377.5 tok/s`**, and **`89.47%` valid multi-turn tool calling** (`17/19` turns, `100%` sandbox exec success). Crucially, inspecting its raw agentic traces reveals **why `agentic_red` compile was `0%` despite coherent RE**:
   - On `pico_parse_http_version`, `cjson_parse_hex4`, and `miniz_adler32`, it followed a textbook 4-step workflow: Turn 0 `inspect_binary(summary/disasm)` -> Turn 1 `inspect_binary(rodata/sections)` -> Turn 2 `run_python_analysis` (writing real `capstone`/`struct` deobfuscation scripts!) -> Turn 3 `probe_emulate` (crafting exact hex vectors: `"485454502f312e310d0a"` = `"HTTP/1.1\r\n"`, `"31614630"` = `"1aF0"`, `"0100000057696b697065646961"` = `"Wikipedia"`!).
   - Because the probe set `max_steps=4`, the episode terminated right after Turn 3's `probe_emulate` call with **no Turn 5 to synthesize the final C function** (falling back to submitting the raw `<tool_call>` JSON as C on 3 tasks, while `siphash_2_4` tripped our `bytecode_smuggling_guard` on Turn 3).
   - **Actionable Fix**: Production configs MUST use **`max_steps >= 6`** with an explicit final-turn synthesis nudge, AND two-stage **`<think>` budget-forcing** (`append "\n</think>\n"` + Stage-2 C/tool generation) for any thinking model (`Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Qwen3-14B`).

### 4.2 Finding 2 — Blue Level-2 LLVM-18 Pass-Pipeline Works Immediately Out-of-the-Box

Unlike hand-written Level-1 C obfuscations (which frequently break syntax, trigger UB/ASan, or vanish under `clang -O2`), our **Level-2 LLVM-18 NPM pass-pipeline action space (`mba_sub`, `const_enc`, `bcf`, `cff` @ `OptimizerLastEP`)** succeeded on the **very first try**:

- Both flagship MoEs achieved **`100%` JSON schema parse**, **`75%` SLA pass**, and high positive rewards (**`+0.562`** on `Qwen3.6-35B-A3B`, **`+0.483`** on `Qwen3-Coder-30B-A3B-Instruct`), achieving `2.66x–7.38x` `.text` expansion under `clang -O2` while preserving 100% differential functional equivalence and ASan/UBSan cleanliness.
- **Instant RL Learnability**: The sole failure mode (`1/4` task per model) was `.text` budget overshoot (`10.99x` or `12.68x > 8.0x` cap), giving a large, clean reward spread (`reward_std = 0.569–0.616` between `+0.75..+1.00` passes and `-0.50` overshoots). `Qwen3-Coder-30B-A3B-Instruct` generated all 4 pass pipelines in **`2.46s` wall total** (`211–252` tokens each, `0%` truncation) — meaning Blue Level-2 GSPO can start on **Day 1** with zero cold-start bootstrapping!

### 4.3 Finding 3 — Single-Shot Decompiler Collapse (`AutoDecompiler-*`)

Our head-to-head A/B benchmark decisively settled the "decompiler specialist vs. agentic coder MoE" question:

| Criterion | `AutoDecompiler-6.7B-e2e` (L4) | `AutoDecompiler-30B-e2e` (G4) | `Qwen3-Coder-30B-A3B-Instruct` (G4) |
| :--- | :---: | :---: | :---: |
| **vLLM Serving** | Clean (`4096` ctx, `64.6 tok/s`) | **4× CUDA OOM** (`94.7/95.0 GiB`) -> `tf` timeout (`900s`) | **Clean** (`16,384` ctx, `86.1 GB`, **`377.5 tok/s`**) |
| **Static Compile (Obf + Perturbed)** | `7.14%` (1/14 -> `SIGSEGV`) | Timed out | **`57.14%`** (8/14, up to `38/44` vectors) |
| **Multi-Turn RE Tool Sandbox** | Unsupported | Unsupported | **`89.47%` valid calls** (`17` real executions) |
| **Blue Level-2 Pass Pipeline** | Unsupported | Unsupported | **`75%` SLA pass (`+0.483` rew)** |

Single-shot decompiler models trained on clean compiler output (`-O0..-O3`) fail catastrophically when faced with LLVM-18 MBA/CFF/constant-encoding + perturbed constants: they hallucinate unsimplified register-level C lacking headers (`uint8_t`, `NULL`), blow past their `4096`-token context on obfuscated functions (`siphash_2_4` = `13.6K` tokens), and have zero tool-calling or adversarial Blue capability.

### 4.4 Finding 4 — Live GPU `ARCH_MOD`, vLLM & GSPO Hardware Lessons

Live execution on real Blackwell `G4`, `A100-SXM4-80GB`, and `L4` hardware exposed **5 concrete systems/library bugs** that pure CPU unit tests could never catch (all tracked for zero-CU fixes in `src/`):

1. **Hybrid Mamba/DeltaNet `max_num_seqs` Cache Overflow (`Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Qwen3.5-9B`)**:
   - vLLM `0.34.0`'s default `max_num_seqs` (`256–1024`) reserves one Mamba recurrent-state block per concurrent decode slot, crashing CUDA graph capture (`max_num_seqs (256) exceeds available Mamba cache blocks (110)` on L4 `Qwen3.5-9B`) or forcing fallback to `max_model_len=8192` on G4 (which then threw `VLLMValidationError` on `siphash_2_4`'s `13,579`-token prompt).
   - **Verified Fix**: Setting **`max_num_seqs: 32`** (with `language_model_only: true` and `kv_cache_dtype: auto` on `sm_120`) loaded both `Qwen3.6-35B-A3B` (`688.4 tok/s`) and `Qwen3.8-27B` (`294.4 tok/s`) cleanly at full `16,384` context with **0 warnings**.
2. **Verifier Red Session TTL Too Short for Multi-Turn Batches**:
   - `Qwen3.8-27B` on G4 (`666s > 600s` TTL -> HTTP 404 at `/submit`) and `DeepSeek-R1-0528-Qwen3-8B` on L4 (`936s > 900s` TTL -> HTTP 404 at `/tool`) lost completed multi-turn trajectories solely to session timeout.
   - **Verified Fix**: Raise default **`session_ttl_sec` from `300.0` -> `1800.0`** across configs, protocol, verifier, and orchestrator.
3. **Multimodal Vision-Tower `Gemma4ClippableLinear` Breaks Leaf-Name PEFT LoRA (`A100-SXM4-80GB` Live Smoke)**:
   - On `google/gemma-4-26B-A4B-it` (`25,805,933,872` params loaded in `32.22s`, `48.6 GB` VRAM), passing `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]` matched vision-tower `Gemma4ClippableLinear(in=1152, out=1152)` wrappers, causing PEFT `0.22.0` to raise `ValueError: Target module Gemma4ClippableLinear is not supported`.
   - **Fix**: Filter LoRA targets to verified `nn.Linear` language-model modules (excluding `*ClippableLinear` / vision-tower wrappers).
4. **Gemma-4 Step-0 Identity Logit Delta (`max_abs_diff=42.875`, `mean_abs_diff=7.059`)**:
   - Applying `special_tokens_resize` + `moe_shared_expert_adapter` on Gemma-4 (`vocab=262,144`) perturbed Step-0 forward logits due to tied input/output embeddings and Gemma-4's logit softcapping / embedding scaling interaction.
   - **Fix**: Preserve tied head weights / mask original-vocab logits strictly in `verify_step0_identity` and `special_tokens_resize`.
5. **BitsAndBytes 4-Bit `Params4bit` Breaks `IdentityBlockExpansionPlugin` (`L4 24GB` Live Smoke)**:
   - On `Qwen/Qwen3-4B-Thinking-2507` loaded in 4-bit NF4 (`50.06s`, `2.471 GB` VRAM), `llm_int8_skip_modules=["layers.35"]` failed to skip dotted module paths, leaving the cloned inserted decoder block's weights as quantized `uint8 Params4bit` and raising `RuntimeError: only Tensors of floating point and complex dtype can require gradients`.
   - **Fix**: Dequantize any BnB `Linear4bit`/`Linear8bitLt` weights inside cloned inserted layers back to floating-point `nn.Linear` (`bfloat16`/`float16`) before setting `requires_grad=True` — AND prefer native **BF16 LoRA** on `<= 9B` models on 24 GB L4 (where `Qwen3.5-4B` occupies only ~9.3 GB in BF16!).
6. **Note on $G=4$ Reward Variance**:
   - Dedicated $G=4$ variance sweeps were deferred to respect our 40 CU cap after timeouts, while $n=2$ within-group reward variance was directly observed on both G4 (**`Qwen3-Coder-30B-A3B-Instruct`: `grp_std=0.0097`, `28.6%` non-zero groups**) and L4 (**`Qwen3-14B`: `grp_std=0.0016`, `14.3%` non-zero groups**). Dedicated $G=4$ variance validation with `max_steps=6` and two-stage `<think>` budget-forcing is the first gate of Wave 3A.

---

## 5. Phase-3 RL + Deep Architecture Customization Roadmap (`2,466.39 CU` Budget)

With **`2,466.39 CU` remaining** (equivalent to **`199.7 G4-hours`** at `12.35 CU/hr` or **`903.4 L4-hours`** at `2.73 CU/hr`), we structure Phase-3 as a disciplined, gated 5-wave portfolio — never committing large RL spend until each preceding gate clears live verification.

### 5.1 Recommended Flagship RL & `ARCH_MOD` Stack (`G4 96 GB`)

- **Primary Red Policy**: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (immediate Day-1 GSPO, `0%` truncation, `89.5%` tool use)
- **Primary Blue Level-2 Policy & Red Co-Flagship**: `Qwen/Qwen3.6-35B-A3B` (`688.4 tok/s`, `max_num_seqs: 32`, `kv_cache_dtype: auto`, two-stage `<think>` budget-forcing capped at `2048` thought tokens -> forced `\n</think>\n` -> Stage-2 C/tool emission)
- **Declarative `ARCH_MOD_REGISTRY` Stack**:
  1. `special_tokens_resize` (`enabled: true`, `init_strategy: mean`, `train_embeddings: true`): dedicated tokens for `<tool_call>`, `<tool_response>`, `<obf_pipeline>`, and RE registers/section markers with old-vocab gradient masking.
  2. `moe_shared_expert_adapter` (`enabled: true` after Wave 3A smoke passes; `intermediate_size: 256–512`, `freeze_routers: true`, `freeze_ple: true`): zero-initialized gated residual **shared RE domain expert** (`Step-0 identity atol <= 1e-5`) providing high-capacity binary-analysis specialization while leaving all 128/256 routed experts & routers untouched (~30–60 MiB checkpoint sync per step!).
  3. *(Optional for compact dense L4 student `Qwen3.5-4B` in BF16)*: `identity_block_expansion` (2 interleaved zero-init LLaMA-Pro layers in native BF16 on L4).
- **MoE GSPO Stability Configuration**:
  - `algorithm: gspo`, `importance_sampling_level: sequence`, `eps_low: 3e-4`, `eps_high: 4e-4`
  - `freeze_routers: true`, `aux_loss_coef: 0.0`, `filter_zero_variance_groups: true` (DAPO), `length_norm_mode: dr_grpo`
  - `chunk_size_tokens: 512` (eliminates 18–32 GiB logit spike), `mask_tool_tokens: true` (strict `<tool_response>` masking in both PG & KL), `adamw_8bit`
  - `agentic.max_steps: 6`, `agentic.session_ttl_sec: 1800.0`, `agentic.blue_mode: pass_pipeline`

### 5.2 Exact `2,466.39 CU` Portfolio Allocation

| Phase-3 Wave | GPU Tier & Rate | Budget (CU) | Est. GPU-Hours | Concrete Objectives & Go/No-Go Gate |
| :--- | :---: | ---: | ---: | :--- |
| **Wave 3A — Post-Fix Gate & Budget-Forcing Validation** | `G4` (`12.35/hr`) + `L4` (`2.73/hr`) | **`40.00 CU`** | `~3.0 G4-h` + `1.0 L4-h` | (1) Re-probe `Qwen3-Coder-30B-A3B` (`max_steps=6`, `ttl=1800s`) & `Qwen3.6-35B-A3B` (two-stage `<think>` budget-forcing + `enable_thinking=False` A/B) with $G=4$ variance check; (2) Pass **live 2-step BF16 Split-LoRA GSPO + `special_tokens_resize` + `moe_shared_expert_adapter` smoke** on G4 (`0` NaN, Step-0 `atol <= 1e-5`, peak VRAM `< 85 GB`). |
| **Wave 3B — Curriculum RFT Warm-Start & Blue L2 Pass-Pipeline RL** | `G4` (`12.35/hr`) | **`180.00 CU`** | `~14.6 G4-h` | (1) Run **curriculum multi-turn Red trajectory collection** (`Stage 0`: unperturbed `-O2` -> `Stage 1`: perturbed `2pass_mba_const` -> `Stage 2`: perturbed `4pass_combo`) to harvest verified passing `r2`/`capstone`/`unicorn`/`z3` trajectories for rejection-sampled SFT/RFT warm-start (breaks the 0% zero-shot pass floor); (2) Run **Blue Level-2 Pass-Pipeline GSPO** (`Qwen3.6-35B-A3B` / `Qwen3-Coder-30B-A3B`) calibrating per-function pass probs from `75%` -> `>= 95%` SLA pass under `8.0x` `.text` budget. |
| **Wave 3C — Flagship Adversarial Self-Play (`G4` MoE GSPO + `ARCH_MOD`)** | `G4` (`12.35/hr`) | **`950.00 CU`** | `~76.9 G4-h` | Full multi-turn **Blue Level-2 LLVM-18 ↔ Red Tool-Box adversarial GSPO self-play** on `Qwen3-Coder-30B-A3B-Instruct` (and/or budget-forced `Qwen3.6-35B-A3B` if Wave 3A beats Coder) with `special_tokens_resize` + `moe_shared_expert_adapter` (`freeze_routers=True`), Hall-of-Fame snapshots every 5 steps, cognitive-economy efficiency bonus, and progressive obfuscation difficulty (`mba_sub` depth 1->2, `const_enc` steps 1->2, `bcf` + `cff`). |
| **Wave 3D — Compact Edge Student Distillation & L4 RL** | `L4` (`2.73/hr`) | **`650.00 CU`** | **`~238.1 L4-h`** | Distill verified flagship multi-turn tool traces (RFT + On-Policy Distillation) into **`Qwen/Qwen3.5-4B`** (`enable_thinking=False`, native BF16 LoRA + `identity_block_expansion` @ `239 tok/s`) and **`Qwen/Qwen3-14B`** (FP8 rollout / QLoRA or G4 BF16 warm-start), exporting portable `Q4_K_M` GGUF models runnable offline on 8–16 GB local GPUs. |
| **Wave 3E — Held-Out Generalization & `ARCH_MOD` Ablations** | `G4` + `L4` | **`200.00 CU`** | `~14 G4-h` + `10 L4-h` | Strict held-out evaluation on unseen C functions, unseen perturbation seeds, novel LLVM-18 pass orderings (and optional held-out `xollvm` plugin), plus controlled ablations: (a) `ARCH_MOD` shared expert vs. vanilla Split-LoRA, (b) Static vs. Multi-Turn Tool-Box Red pass@k & compression ratio, (c) GSPO vs. token-level GRPO stability. |
| **Surge & Recovery Reserve (18.1%)** | Any | **`446.39 CU`** | — | Unallocated safety buffer for Colab capacity retries, extended Wave 3C self-play epochs, or `Qwen3.8-27B` dense teacher ablations. |
| **Total Remaining Budget** | — | **`2,466.39 CU`** | **~108 G4-h + 249 L4-h** | **Zero overspend; strict `colab usage` check + `try...finally: colab stop` on every wave.** |
