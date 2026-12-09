# `obf-re-rl` — Baseline Experiment v1: Reproducible Training & Evaluation Report

> [!IMPORTANT]
> **Core Research Question**: *"Does plain-LoRA training (ZERO `ARCH_MOD`, ZERO multi-algorithm RL expansion) measurably improve reverse-engineering capability under a 100% identical Pre vs. Post offline verification protocol?"*
>
> **Honest Verdict**: **NO — Baseline v1 did NOT improve `Full Pass@1` (`0/42 -> 0/42`) and regressed `Compile Rate` (`61.90% -> 21.43%`, `-40.47 pp`) due to a timeout/loop shift (`timeout_rate: 4.76% -> 69.05%`), despite cleanly reducing `Tool Error Rate` (`21.93% -> 4.66%`, `-17.27 pp`), cutting `anti_cheat` violations (`5 -> 1`), and more than doubling `compile_and_check_c` usage (`7 -> 16`).**
>
> **What Baseline v1 DID Prove**:
> 1. The **end-to-end training -> checkpoint save -> SHA-256 local archival -> fresh round-trip reload (`0.0` diff) -> BF16 merge (`0.1875` ULP parity) -> identical vLLM Post-Eval** loop works end-to-end with verified parameter updates (`||Δθ||₂ = 6.16423`, `Train Loss: 0.9217 -> 0.2706`, `logit_diff_reloaded_vs_base = 1.640625`).
> 2. **Strict repo-disjoint Pre/Post evaluation caught a textbook SFT failure mode** (loss dropped `70.6%` and tool syntax improved dramatically, yet end-to-end RE capability regressed) — **preventing premature spending on `ARCH_MOD`, `GSPO`, or Blue-Red self-play**.

---

## 1. Experiment Configuration & Reproducibility Manifest

| Item | Verified Value / Artifact |
|---|---|
| **Base Model** | `Qwen/Qwen3-14B` (dense 14B, BF16 serving, `max_model_len = 32,768`) |
| **Inference Mode (Pre & Post)** | `enable_thinking = False` (`supports_thinking=True, thinking_mode="none", thinking_budget_tokens=0`), `temperature = 0.0`, `top_p = 0.95`, `max_tokens = 4096`, `max_steps = 20`, `probe_budget = 48` |
| **Architecture Modifications** | **None (`arch_mods_used = []`)** — pure standard PEFT LoRA |
| **Training Algorithm** | Plain LoRA SFT (NF4 base + BF16 compute QLoRA on `A100-40GB` with exact active-token-only `lm_head` cross-entropy loss; merged to standalone BF16 for vLLM) |
| **LoRA Config** | `r = 16`, `alpha = 32`, `dropout = 0.05`, targets `q/k/v/o/gate/up/down_proj` (`64,225,280` trainable params across `560` LoRA tensors) |
| **Optimization** | `AdamW` (`weight_decay=0.01`), `lr = 1e-4` (10% warmup + cosine decay to `1e-5`), `epochs = 2`, `grad_accum = 4`, `max_seq_len = 10,240`, grad clip `1.0` |
| **Loss Masking** | Exact ChatML offset-mapped assistant-only mask (`70,696` active assistant tokens; `388,445` system/user/`<tool_response>` tokens strictly masked to `-100`) |
| **Dataset Pack (Frozen)** | `artifacts/baseline_exp_v1/dataset_pack.json` (`1.1 MB`, SHA-256 `e73a07f9c9f5b783...`) |
| **Verifier** | Air-gapped Docker `obf-re-rl-verifier:latest` (`--network none --read-only --cap-drop ALL --security-opt no-new-privileges`, `114/114` selftest, LLVM 18.1.3, 10 stratified visible diff vectors + 48–101 hidden salted fuzz + ASan/UBSan + anti-cheat) |
| **Pre-Eval Artifact** | `artifacts/baseline_exp_v1/pre_eval_results.json` (`42` episodes on `A100-SXM4-80GB`) |
| **Train Trajectories Artifact** | `artifacts/baseline_exp_v1/train_trajectories_verified.json` (`60/60` verified passes, SHA-256 `c1d5e6c1e5f1cf8e...`) |
| **Training Log Artifact** | [`train_metrics.json`](baseline_v1_train_metrics.json) (all `30` optimizer steps) |
| **Saved LoRA Checkpoint** | `artifacts/baseline_exp_v1/checkpoint_lora/adapter_model.safetensors` (`245.07 MB`) & `artifacts/baseline_exp_v1/baseline_v1_ckpt.tar.gz` (`228 MB`), SHA-256 `63f7d0bbdd070e4cbd0a1249180350d6019626819ac6493f6171f654266fb3bd` |
| **Reload Verification Artifact** | [`posteval_reload_verify.json`](baseline_v1_reload_verify.json) |
| **Post-Eval Artifact** | `artifacts/baseline_exp_v1/post_eval_results.json` (`42` episodes on `A100-SXM4-80GB`, identical flags & seeds) |
| **Summary Manifest** | [`experiment_summary.json`](baseline_v1_experiment_summary.json) |

### Data Split & Zero-Leakage Isolation
- **Train (`24` binaries — 3 repos, 4 functions ONLY)**: `miniz_adler32` (`miniz`), `tinyaes_mixcolumns` (`tiny_aes`), `pico_is_complete` & `pico_parse_http_version` (`picohttpparser`) × `S0` (stripped `-O2` light AST perturbation, 3 seeds) & `S1` (2-pass `mba_sub+const_enc` medium AST perturbation, 3 seeds).
- **Fixed Eval (`21` binaries × `n = 2` = `42` episodes, frozen before Pre-Eval)**:
  - **Bucket A — Strict Cross-Repo Held-Out (`9` binaries / `18` episodes from 2 COMPLETELY UNSEEN repos)**: `cjson_parse_hex4` (`cjson`), `cjson_utf16_literal_to_utf8` (`cjson`), `siphash_2_4` (`siphash`) × `S0`, `S1`, `S2 (4pass_combo)`.
  - **Bucket B — In-Family Unseen-Seed (`12` binaries / `24` episodes)**: the 4 Train functions × UNSEEN seeds (`8001..8204`) × `S0`, `S1`, `S2` (unseen 4-pass tier).
- **Zero-Leakage Verification**: `train_trajectories_verified.json` contains exclusively `miniz`, `tiny_aes`, and `picohttpparser` (`S0`/`S1` only). Zero overlap with `cjson`, `siphash`, `S2`, or any eval seed. `final_held_out` was never touched.

### Trajectory Provenance (Full Transparency)
1. **Base Model Cold-Start Cliff (`0/66` passes)**: Base `Qwen/Qwen3-14B` (`enable_thinking=False`) scored **`0/42`** on Pre-Eval and **`0/24`** on Train Harvest Wave 1 (`temp=0.7`) — **`0/66` (`0.00%`)** consecutive full passes. A targeted 4-episode `enable_thinking=True` (`medium`, `max_tokens=8192`) diagnostic on Train `S0` also scored **`0/4`** (though `pico_is_complete-S0` jumped from `0/62` to `43/62` on Turn 1 before hitting the `150s` wall clock on the other 3).
2. **Cold-Start SFT Corpus (`60/60` Live-Verifier-Certified)**: To test whether plain-LoRA SFT on a small verified cold-start dataset could bootstrap basic RE tool discipline, we generated **60 Train-only trajectories** (`24` `diff_repair` + `24` `disasm_first` + `12` `compile_repair`, balanced `15` per Train function across `S0=32, S1=28`) executed **live** through `AsyncREAgentRunner` + `obf-re-verifier-live` (real `libobf.so` disassembly, real 10-vector `compile_and_check_c` diffs/compiler errors, and 100% hidden salted fuzz verification). **Importantly, as proven in Section 5 below, these programmatically scripted trajectories taught tool syntax/formatting without authentic model-reasoned assembly-to-C derivation, which directly drove the Post-Eval regression.**

---

## 2. Training Dynamics & Checkpoint Reload Verification

### Optimizer Telemetry (`A100-SXM4-40GB`, `1408.73s`, Peak VRAM `27.58 / 40.0 GB`)

| Metric | Observed Value |
|---|---|
| Effective Training Samples | **`60`** (`15` per Train function; `0` dropped) |
| Effective Optimizer Steps | **`30`** (`2` epochs × `60` / `grad_accum=4`) |
| Active Assistant Tokens / Masked Tokens | **`70,696`** active (`15.4%`) / **`388,445`** masked (`84.6%`) |
| Train Loss (Step 1 -> Step 30 / Mean) | **`0.921683` -> `0.270643`** (mean **`0.503890`**, `-70.6%`) |
| Gradient Norm (Min / Mean / Max) | **`0.182486`** / **`0.787481`** / **`8.362133`** (clipped to `1.0`) |
| Parameter Delta `||θ_after - θ_before||₂` | **`6.164230`** (`lora_A`: `4.657797`, `lora_B`: `4.037654`) |
| Max Abs Parameter Delta | **`0.001783`** (`560/560` LoRA tensors non-zero updated) |
| Non-Finite / NaN Losses | **`0`** |

**Selected Step Curve (`train_metrics.json`)**:

| Step | Epoch | Train Loss | Grad Norm | LR | Asst Tokens |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | `0.9217` | `0.6001` | `3.33e-5` | `4,469` |
| 3 | 1 | `0.6615` | `0.5339` | `1.00e-4` | `4,832` |
| 5 | 1 | `0.8501` | `0.5183` | `9.97e-5` | `3,691` |
| 10 | 1 | `0.5835` | `0.2346` | `8.95e-5` | `4,966` |
| 15 | 1 | `0.3563` | `0.1844` | `6.79e-5` | `5,433` |
| 20 | 2 | `0.4749` | `0.3059` | `4.21e-5` | `4,077` |
| 25 | 2 | `0.2931` | `0.1825` | `2.05e-5` | `5,047` |
| 30 | 2 | `0.2706` | `0.1890` | `1.03e-5` | `5,607` |

### Checkpoint Persistence & Reload Equivalence Proof (`posteval_reload_verify.json`)
After Subprocess A saved and exited cleanly (`0 MiB` VRAM), the `245.07 MB` adapter archive was downloaded locally, verified against its remote SHA-256, then uploaded via SSH proxy `scp` to a brand-new `A100-SXM4-80GB` VM and verified in a clean BF16 process:
- **Local ↔ Remote SHA-256 Match**: `63f7d0bbdd070e4cbd0a1249180350d6019626819ac6493f6171f654266fb3bd` (`True`)
- **Reloaded LoRA vs. Frozen BF16 Base (`max |Δlogit|`)**: **`1.640625`** (`parameters_meaningfully_changed = True`)
- **Unload -> Re-Attach Round-Trip (`max |Δlogit|`)**: **`0.000000`** (`reload_roundtrip_exact = True`)
- **Merged Standalone BF16 vs. Reloaded PEFT (`max |Δlogit|`)**: **`0.187500`** (`merge_within_bf16_ulp = True`, ~1–2 BF16 ULPs across 40 layers; identical top-1 token)

---

## 3. Identical-Protocol Pre-Training vs. Post-Training Evaluation (`42` Episodes)

Both Pre-Eval and Post-Eval executed on **`NVIDIA A100-SXM4-80GB`** running `vllm serve` BF16 (`max_model_len=32768`, `max_num_seqs=24`, `gpu_memory_utilization=0.90`, `--enable-prefix-caching`, `21`-way async concurrency), identical seeds (`2026, 2027`), identical prompts, identical tools, and the identical air-gapped Docker verifier.

### 3.1 Overall Metrics

| Metric | Pre-Training (Base) | Post-Training (Plain LoRA) | Delta |
|---|---:|---:|---:|
| **Full Pass@1** | `0.00%` (`0/42`) | `0.00%` (`0/42`) | `0.00 pp` |
| **Full Pass@2** (binaries solved) | `0.00%` (`0/21`) | `0.00%` (`0/21`) | `0.00 pp` |
| **Complete Functional Equivalence Rate** | `0.00%` (`0/42`) | `0.00%` (`0/42`) | `0.00 pp` |
| **Compile Rate** | **`61.90%`** (`26/42`) | **`21.43%`** (`9/42`) | **`-40.47 pp`** |
| **Mean Hidden Vector Pass Fraction** | `7.47%` | `0.56%` | `-6.91 pp` |
| **Timeout Rate / Auto-Submit Rate** | **`4.76%`** (`2/42`) | **`69.05%`** (`29/42`) | **`+64.29 pp`** |
| **Tool Error Rate** | **`21.93%`** | **`4.66%`** | **`-17.27 pp`** *(improved)* |
| **Mean Assistant Turns / Tool Steps** | `12.69` / `10.64` | `8.74` / `8.38` | `-3.95` / `-2.26` |
| **Eval Wall Time** | `450.59s` | `546.14s` | `+95.55s` |

### 3.2 Tool Usage & Failure Category Shift

| Tool / Failure Category | Pre-Training | Post-Training | Delta |
|---|---:|---:|---:|
| `inspect_binary` | `256` (`52.5%`) | **`315` (`86.3%`)** | `+59` (`+33.8 pp` share) |
| `compile_and_check_c` | `7` (`1.4%`) | **`16` (`4.4%`)** | `+9` (`+129%`) |
| `run_python_analysis` | `155` (`31.8%`) | `17` (`4.7%`) | `-138` (`-89%`) |
| `probe_emulate` | `29` (`5.9%`) | `4` (`1.1%`) | `-25` (`-86%`) |
| `submit_final_c` | **`36`** (`7.4%`) | **`11`** (`3.0%`) | **`-25` (`-69%`)** |
| `compact_context` | `5` (`1.0%`) | `2` (`0.5%`) | `-3` |
| **Total Tool Calls** | `488` | `365` | `-123` |
| Failure: `functional_mismatch` | `26` | `9` | `-17` |
| Failure: `compile_error` *(incl. timeout auto-submit)* | `11` | **`30`** | **`+19`** |
| Failure: `anti_cheat` | `5` | **`1`** | **`-4` (`-80%`)** |
| Failure: `internal_error` *(32,769 ctx overflow)* | `0` | `2` | `+2` |

### 3.3 Split Bucket & Difficulty Tier Breakdown

| Slice | Episodes | Pre Pass@1 | Post Pass@1 | Pre Compile | Post Compile | Pre Vec Pass | Post Vec Pass | Pre Timeout | Post Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bucket A: Cross-Repo Held-Out** (`cjson`, `siphash`) | 18 | `0/18` | `0/18` | `77.78%` (`14/18`) | `11.11%` (`2/18`) | `15.96%` | `0.19%` | `11%` | **`89%`** |
| **Bucket B: In-Family Unseen-Seed** (`miniz`, `tiny_aes`, `pico`) | 24 | `0/24` | `0/24` | `50.00%` (`12/24`) | `29.17%` (`7/24`) | `1.10%` | `0.84%` | `0%` | **`54%`** |
| **Tier S0** (stripped `-O2` + light perturb) | 14 | `0/14` | `0/14` | `64.29%` (`9/14`) | `14.29%` (`2/14`) | `4.44%` | `0.23%` | `7%` | **`79%`** |
| **Tier S1** (2-pass `mba_sub+const_enc`) | 14 | `0/14` | `0/14` | `71.43%` (`10/14`) | `21.43%` (`3/14`) | `3.43%` | `1.20%` | `7%` | **`64%`** |
| **Tier S2** (4-pass combo, unseen in Train) | 14 | `0/14` | `0/14` | `50.00%` (`7/14`) | `28.57%` (`4/14`) | `14.54%` | `0.24%` | `0%` | **`64%`** |

### 3.4 Per-Function Breakdown (All 7 Independent C Functions)

| Function | Bucket | Pre Pass | Post Pass | Pre Compile | Post Compile | Pre Vec Pass | Post Vec Pass | Pre Timeout | Post Timeout |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cjson_parse_hex4` | Cross-Repo | `0/6` | `0/6` | `6/6` (`100%`) | `2/6` (`33.3%`) | `29.44%` *(peak 48/60)* | `0.56%` | `0%` | `67%` |
| `cjson_utf16_literal_to_utf8` | Cross-Repo | `0/6` | `0/6` | `5/6` (`83.3%`) | `0/6` (`0.0%`) | `18.44%` *(peak 17/66)* | `0.00%` | `0%` | `100%` |
| `siphash_2_4` | Cross-Repo | `0/6` | `0/6` | `3/6` (`50.0%`) | `0/6` (`0.0%`) | `0.00%` | `0.00%` | `33%` | `100%` |
| `miniz_adler32` | In-Family | `0/6` | `0/6` | `2/6` (`33.3%`) | `1/6` (`16.7%`) | `3.30%` *(peak 19/101)* | `2.81%` *(S1: 17/101)* | `0%` | `50%` *(+2 ctx 400)* |
| `pico_is_complete` | In-Family | `0/6` | `0/6` | `4/6` (`66.7%`) | `0/6` (`0.0%`) | `0.00%` | `0.00%` | `0%` | `100%` |
| `pico_parse_http_version` | In-Family | `0/6` | `0/6` | `6/6` (`100%`) | `6/6` (`100%`) | `1.09%` | `0.55%` | `0%` | `0%` |
| `tinyaes_mixcolumns` | In-Family | `0/6` | `0/6` | `0/6` (`0.0%`) | `0/6` (`0.0%`) | `0.00%` | `0.00%` | `0%` | `67%` |

---

## 4. Compute Units (CU), GPU Time & Resource Ledger

| Resource Category | Start | Spent | Remaining / End | Compliance Status |
|---|---:|---:|---:|---|
| **Colab Compute Units (Phase 3A cap: `<= 40.00 CU`)** | **`2,446.03 CU`** | **`28.51 CU`** | **`2,417.52 CU`** (`11.49 CU` left in cap) | **PASS** (hard floor `2,406.03 CU`; **`Active assignments: 0`**, `0.00 CU/hr`) |
| **Antigravity Model Quota** *(separate ledger; cap `<= 15 pp`, reserve `>= 31%`)* | ~46% | Tracked separately (single main agent, `0` subagents/swarms) | Stopped cleanly at Baseline v1 report to preserve reserve | **PASS** |

### Per-Session Colab GPU Breakdown (`28.51 CU` Total Settled)

| # | Session / Stage | GPU Allocated | Rate | Wall Time | Est. / Settled CU | Outcome |
|---|---|---|---:|---:|---:|---|
| 1 | `obf-base-v1` (Pre-Eval 42 ep + Harvest r1 wave 1 + 6-ep `nothink` vs `think_on` diag) | `A100-SXM4-80GB` | `13.10 CU/hr` | `~40 min` | **`8.72 CU`** (`2446.03 -> 2437.31`) | Pre-Eval saved (`0/42`), `0/66` cliff diagnosed |
| 2 | `obf-base-v1-tr` (Attempt 1–3: `colab cp` syntax -> full-seq `lm_head` OOM -> patch needle fix) | `A100-SXM4-40GB` | `9.59 CU/hr` | `~26 min` | **`4.20 CU`** (`2437.31 -> 2433.11`) | Discovered & fixed `>10 GiB` `lm_head` OOM via exact active-token projection |
| 3 | `obf-base-v1-tr` (45-step training -> in-process BF16 reload OOM at line 311) | `A100-SXM4-40GB` | `9.59 CU/hr` | `~35 min` | **`5.16 CU`** (`2433.11 -> 2427.95`) | Proved zero-OOM active-token training; motivated two-subprocess architecture |
| 4 | `obf-base-v1-c2` (**Subproc A: 30-step Plain LoRA SFT + immediate local ckpt download + Subproc B merge**) | `A100-SXM4-40GB` | `9.59 CU/hr` | `~27 min` | **`3.93 CU`** (`2427.95 -> 2424.02`) | **Trained checkpoint persisted & SHA-256 verified locally (`245.07 MB`)** |
| 5 | `obf-base-v1-eval` (Attempt 1: `scp` upload + round-trip reload verify `0.0` + `start_remote_vllm` arg fix) | `A100-SXM4-40GB` | `9.59 CU/hr` | `~8.5 min` | **`0.58 CU`** (`2424.02 -> 2423.44`) | Proved `scp` 8s upload & `0.0` round-trip reload parity |
| 6 | `obf-base-v1-eval` (**Final Reload/Merge Verify + vLLM Serve + 42-ep Identical Post-Eval + Teardown**) | `A100-SXM4-80GB` | `13.10 CU/hr` | `~28 min` | **`5.92 CU`** (`2423.44 -> 2417.52`) | **Post-Eval complete & saved (`post_eval_results.json`); `Active=0`** |
| **Total** | **All Baseline v1 GPU Runs** | `A100-40GB / 80GB` | — | `~165 min` | **`28.51 CU`** | **Within `<= 40.00 CU` Phase 3A cap (`11.49 CU` remaining)** |

---

## 5. Honest 7-Dimension Failure Analysis (Why Baseline v1 Regressed)

Per the research directive, we decompose the exact failure causes strictly from empirical logs rather than speculation:

1. **Data Provenance & Exposure Bias (PRIMARY CAUSE — Scripted "Oracle-Jump" SFT)**
   - Because base `Qwen/Qwen3-14B` (`enable_thinking=False`) hit a **`0/66` (`0%`)** cold-start pass cliff, we trained on `60` live-verifier-executed programmatic trajectories (`build_verified_train_trajs.py`).
   - Those trajectories had **two fatal structural flaws** for generalization:
     - **Oracle jump without genuine derivation**: When `compile_and_check_c` showed a diff, the scripted teacher wrote a short template quoting the perturbed line (`adler & 0xffff -> adler & 0xd8b6`) and emitted the exact target C without showing actual x86-64 disassembly-to-constant arithmetic deduction.
     - **Zero `[URGENT <60s]` closing examples & `inspect_binary`-heavy prefix**: Every scripted trajectory ran fast (`<5s` wall clock, `3–5` steps) starting with `inspect_binary`. It NEVER taught the model how to submit a best-effort candidate when stuck or under clock pressure.
   - **Direct Empirical Consequence**: At Post-Eval, the model learned clean tool syntax (`tool_error_rate: 21.93% -> 4.66%`, `anti_cheat: 5 -> 1`), **stopped submitting guesses under uncertainty** (`submit_final_c: 36 -> 11`), and repeatedly called `inspect_binary` (`52.5% -> 86.3%` of all calls!) until wall-clock timeout (`timeout_rate: 4.76% -> 69.05%`), where auto-submit fed raw `<tool_call>{"name": "inspect_binary"...` strings to `clang`!

2. **Model Capability & Inference Mode (`enable_thinking=False` Starves RE Deduction — PRIMARY CAUSE)**
   - In non-thinking mode (`enable_thinking=False`), `Qwen/Qwen3-14B` emits raw `<tool_call>` payloads with zero chain-of-thought workspace. Inverting compiler-optimized `-O2` x86-64 instructions with AST-perturbed constants (`& 0xee7a`, `<< 15`, `< 11`, `ret_cnt == 4`, `x >> 10`) plus 10-vector diffs cannot be solved in a single unrolled forward pass without reasoning tokens.
   - Confirmed by our `diag_think_on` diagnostic: enabling thinking immediately moved `pico_is_complete-S0` from `0/62` -> `43/62` on Turn 1, whereas `enable_thinking=False` got `0/62` after 19 turns.

3. **Task Difficulty & Curriculum Calibration (SECONDARY CAUSE)**
   - Even `S0` (no LLVM obfuscation passes) applies multi-site AST semantic perturbations specifically engineered to defeat pretraining memorization. While essential for anti-contamination on eval, **starting cold-start bootstrapping directly on perturbed functions produced `0/66` self-generated trajectories**, forcing reliance on scripted data. An explicit **S-1 / single-perturbation curriculum** (or a stronger thinking-enabled teacher model harvesting genuine model-reasoned passes) is required to obtain **authentic model-generated positive trajectories**.

4. **Training Configuration (SECONDARY CAUSE — Overfitting on 4 Functions)**
   - Training `30` optimizer steps (`2` epochs, `lr = 1e-4`, `r = 16`) on `60` repetitive templates over just **4 C functions** drove train loss down `70.6%` (`0.9217 -> 0.2706`, `||Δθ||₂ = 6.16`) and visibly damaged out-of-distribution generalization on Cross-Repo `cjson_parse_hex4-S2` (`48/60 -> 1/60`) and `cjson_utf16_literal_to_utf8` (`5/6 -> 0/6` compile, `100%` timeout).
   - For small cold-start SFT (<100 trajectories), `lr` must be much gentler (`1e-5..2e-5`, `1` epoch) and trajectories must be **diverse, authentic model-reasoned solves** rather than templated scripts.

5. **Tool Usage & Harness Bugs Surfaced Under Post-Eval Stress (FIXABLE ENGINEERING CAUSES)**
   - **Off-by-1 Context Overflow (`miniz_adler32-S1-s1`, `miniz_adler32-S2-s1`)**: Both episodes crashed with `HTTP 400: prompt contains at least 32769 input tokens > 32768`. Cause: `agent_harness.py` estimates context occupancy using `chars // 4`, which underestimates dense hex disassembly (`~2.4–2.8 chars/token` in Qwen3 BPE), failing to trigger `compact_context` in time.
   - **Auto-Submit Feeding Raw `<tool_call>` JSON to `clang`**: On `29` timed-out episodes without a prior compiling draft, grace auto-submit extracted the raw `<tool_call>{"name": "inspect_binary"...}` turn as `cand.c` (`compile_error: expected identifier or '('`).
   - **`ModelSpec.supports_thinking` Defaults to `False`**: Silently skips `enable_thinking=False` injection unless explicitly set `True`.

6. **Training Algorithm (NOT YET THE BOTTLENECK)**
   - Standard assistant-masked cross-entropy SFT worked numerically (`0` NaNs, clean active-token gradient flow, exact reload parity). However, **pure SFT on scripted data cannot punish infinite `inspect_binary` loops or reward higher `compile_and_check_c` diff match counts** — which is precisely why verified on-policy RFT/RL (after fixing cold-start data & thinking mode) is needed.

7. **Reward Design (NOT USED IN SFT ROUND 1)**
   - SFT used no scalar reward; Post-Eval mean verifier reward was virtually flat (`-1.0817 -> -1.0210`) only because anti-cheat penalties (`-2.0`) dropped from `5 -> 1` while compile failures rose (`11 -> 30`).

---

## 6. Next-Stage Research Recommendations (Before Touching `ARCH_MOD` or `GSPO`)

> [!WARNING]
> **Gate Decision**: **DO NOT** proceed to `ARCH_MOD` ablations, `GSPO` comparisons, or Blue/Red self-play yet. All three remain strictly gated until **Baseline v2** achieves genuine, repeatable positive `Full Pass@1` lift over the frozen Pre-Eval baseline.

### Concrete, Low-Cost Action Plan for Baseline v2 (Fits Inside Remaining `11.49 CU` Phase 3A Headroom)
1. **Fix the 2 Real Harness Bugs First (`0 CU`, local code only)**:
   - Tighten token estimation in [`agent_harness.py`](../../src/obf_re_rl/orchestrator/agent_harness.py) from `chars / 4.0` to `chars / 2.5` (or real tokenizer count) + hard `max_context - 2048` compaction guard so `32,769 / 32,768` `HTTP 400` crashes become impossible.
   - Prevent grace `auto_submit` from passing raw `<tool_call>{"name": "inspect_binary"...}` JSON as `cand.c` (only auto-submit actual C code or a verified `draft.c`, and explicitly enforce a final-turn `submit_final_c` prompt when `<30s` remain).
2. **Switch From `enable_thinking=False` to Budgeted Reasoning (`enable_thinking=True`)**:
   - Use **`enable_thinking=True`** with per-turn `max_tokens = 8192–10240` and realistic wall-clock budgets (`easy_sec = 240s–300s`), OR evaluate **`Qwen/Qwen3-Coder-30B-A3B-Instruct` / `Qwen/Qwen3.6-35B-A3B`** on `S0` to confirm a **non-zero Pre-Eval `Full Pass@1` (`>= 10–20%`)** BEFORE launching training!
3. **Replace Scripted Oracle-Jump Data With 100% Authentic Model-Generated Passing Trajectories (RFT)**:
   - Never train on scripted trajectories that jump to ground-truth diffs without real assembly reasoning.
   - Harvest **genuine self-generated (or stronger open-weight teacher-generated, e.g. `Qwen3.6-35B-A3B` thinking-enabled) passing trajectories** ONLY on an expanded Train split (adding 15–20 simpler single-constant / S-1 functions first if needed, strictly disjoint from held-out `cjson`/`siphash`), verifying 100% hidden fuzz passes.
4. **Conservative Plain-LoRA SFT/RFT Hyperparameters (`lr = 2e-5`, `1` epoch, LoRA `r = 16`, ZERO `ARCH_MOD`)**:
   - Prevent distribution collapse & Cross-Repo regression; require **strictly positive `Full Pass@1` lift on BOTH In-Family Unseen-Seed AND Cross-Repo Held-Out** (or non-regressing Cross-Repo) before unlocking single-variable `ARCH_MOD` or `GSPO` ablations.
