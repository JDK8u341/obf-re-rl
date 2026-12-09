# Live Empirical Model Selection, Full-Context Workstation Rematch & Phase-3 RL Roadmap (`obf-re-rl`)

> **Benchmark Pack**: `probe_pack_v2` (7 perturbed & LLVM-18 obfuscated real open-source C targets across 5 repos; verified under air-gapped Docker UDS `seccomp-bpf` verifier)  
> **Hardware Sweep Dates**: December 8, 2026 — **Wave 1 (`01:08–04:06 UTC`)** 14-model screening (`33.61 CU`) + **Wave 2 (`05:37–10:50 UTC`)** Full-Context (`32K–128K`), Wall-Clock Time-Budgeted, Real-Workstation & 1-Card 2-Engine 28-Agent Rematch (`20.36 CU`)  
> **Platform**: Google Colab Pro+ (`T4` 16 GB, `L4` 24 GB, `G4` 96 GB Blackwell `RTX PRO 6000`, `A100-SXM4-80GB`)  
> **Compute Budget Audited**: **`53.97 CU` cumulative spent** (`2,500.00 CU -> 2,466.39 CU` Wave 1 -> **`2,446.03 CU` settled** post-Wave 2; **`0` active sessions**, `0.00 CU/hr` verified across all isolated `--config` files)  
> **Non-SLA Observation Disclaimer (Dec 8, 2026)**: All observed Colab Pro+ GPU burn rates (`G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr`), `3`-GPU concurrency limits, and the `2,500.00 CU` initial balance are **account- and date-specific point-in-time empirical observations** via `colab usage`, **NOT Google Colab SLA guarantees**.  
> **Redacted Empirical Evidence & Reconciled Ledger**: [`docs/evidence/README.md`](evidence/README.md), [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json), [`wave2_rematch_card1.json`](evidence/wave2_rematch_card1.json), [`wave2_rematch_card2.json`](evidence/wave2_rematch_card2.json), [`wave2_rematch_card3_dual.json`](evidence/wave2_rematch_card3_dual.json), [`wave2_rematch_coder30b_clean.json`](evidence/wave2_rematch_coder30b_clean.json), [`wave1_probe_results_g4.json`](evidence/wave1_probe_results_g4.json), [`wave1_probe_results_l4a.json`](evidence/wave1_probe_results_l4a.json), [`wave1_probe_results_l4b.json`](evidence/wave1_probe_results_l4b.json), [`wave1_probe_results_t4.json`](evidence/wave1_probe_results_t4.json), [`probe_pack_v2.json`](evidence/probe_pack_v2.json)

---

## 1. Executive Selection Verdict (Wave 1 Screening + Wave 2 Full-Context Workstation Rematch)

Across two live Colab Pro+ GPU campaigns spanning **4 GPU classes**, **14 candidate architectures**, and **full `32K–128K` multi-instance workstation rematches** against our hardened air-gapped LLVM-18 verifier (`mba_sub + const_enc + bcf + cff` + seeded anti-memorization AST perturbations), four production winners emerged — alongside clear empirical eliminations that save hundreds of Compute Units in Phase-3 RL.

| Role / Tier | Selected Winner | GPU & Observed Dec-8 Rate* | Production Serving Config | Wave 1 + Wave 2 Empirical Proof Highlights |
| :--- | :--- | :---: | :--- | :--- |
| **Dual-Monster Blue Backbone (`OBF-BLUE-MONSTER`) & L4 Harvester** | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** *(30.53B / 3.3B active MoE)* | **G4 96 GB** (`12.35/hr`) & **L4 24 GB** W4A16 (`2.73/hr`) | vLLM BF16 `131,072` ctx on G4/A100; Marlin W4A16 `32,768` ctx on L4 (`10K–16K` tok/turn) | **`128K` BF16**: **57.14% static compile** (`0%` trunc), `18`-turn counterexample fix loop (`4/4` local diff, **`14.74×` compiling `.text` compression** `457->31 B`, `34/44` hidden vecs), **75% Blue L2 SLA pass (`+0.483`)**, `377.5 tok/s`; **`32K` L4 W4A16 (`0.94 CU`!)**: **245 turns / 14 concurrent agents (`0` crashes)**, **130 tool calls**, **5 autonomous `compact_context` saves (`-41,056` tok / `-82.5%`)** |
| **Dual-Monster Red Backbone (`OBF-RED-MONSTER`) & Blue Co-Flagship** | **`Qwen/Qwen3.6-35B-A3B`** *(35.95B / 3.0B active Hybrid GDN MoE)* | **G4 96 GB** (`12.35 CU/hr`) | vLLM BF16, **`65,536` ctx**, `max_num_seqs=32`, `language_model_only=True`, `10K–16K` tok/turn | **`64K` Workstation Rematch**: compile jumped **`0.00% -> 42.86% (6/14)`** (`0%` trunc; `0/14` full pass@1 on max-difficulty S2), **`6.29×` compiling `.text` compression** (`10.99×` `miniz_adler32`, `8.64×` `siphash_2_4`), `62` tool calls, `7` grace auto-submits, **`474.7 tok/s` agentic / `688.4 tok/s` static**, **#1 Blue L2 (`75%` SLA pass, `+0.562` rew, `8.12x`)** |
| **Compact L4 & Dual-Engine Packing Winner** | **`Qwen/Qwen3-14B`** *(14.77B dense)* | **L4 24 GB** (`2.73/hr`) / **G4 Dual-Pack** | vLLM **FP8** `24,576` ctx on L4; BF16 **`65,536` ctx** co-packed `instances_per_gpu=2` on G4 | **35.71% static compile** (#1 native L4); **`21.43%` agentic compile (`42` tool calls)** at **`64K` BF16** while co-packed alongside `DeepSeek-R1-0528-Qwen3-8B` (**2 isolated vLLM engines, 28 concurrent agents on ONE `G4`**, `88.78%` VRAM, **`557.86 tok/s` combined peak**) |
| **Wave-1 Fast L4 Compact Baseline** | **`Qwen/Qwen3.5-4B`** *(4.66B Hybrid GDN, `enable_thinking=False`)* | **L4 24 GB** (`2.73 CU/hr`) | vLLM BF16, `32,768` ctx, `max_num_seqs=32`, `thinking_mode=none` | **`239.0 tok/s`** (**5.66×** Qwen3-14B, **17.61× KV concurrency** / `216,356` KV tokens on 24 GB L4); direct no-think ablation cut truncation **`100% -> 28.57%`** and lifted compile **`0% -> 14.29%`**. *(Note: Phase-3 commits 100% of remaining `2,446.03 CU` to the two flagship Monster Models per [`docs/roadmap.md`](roadmap.md), using `2×L4` for 30B-A3B W4A16 off-policy trajectory harvesting rather than 4B distillation.)* |

*\*Observed Dec 8, 2026 rates are account- and window-specific point-in-time observations, NOT Google Colab SLA guarantees.*

---

## 1B. Wave 2 — Full-Context (`32K–128K`), Wall-Clock Time-Budgeted, Real-Workstation & Multi-Instance Rematch (`20.36 CU`)

Following Wave 1's diagnosis that legacy `4,096`-token output caps and `4`-step batch-lockstep loops artificially truncated reasoning models (`100%` `<think>` cutoff) and aborted multi-turn agents mid-probe, we redesigned the runtime around **real Linux RE workstation semantics** (`AsyncREAgentRunner` + `AgentContextManager` in `src/obf_re_rl/orchestrator/agent_harness.py`):
- **Difficulty-aware wall-clock budgets (`TimeBudgetPolicy`, [`protocol.py:124–128`](../src/obf_re_rl/protocol.py#L124-L128))**: Canonical defaults are **`240s` easy / `420s` medium / `600s` hard / `900s` extreme + `+30s` grace-period** `BestDraftTracker` auto-submission (up to `max_steps=32`, `probe_budget=64`), with every-turn `[WORKSTATION CLOCK: remaining Xs / Ys ...]` + `[WORKSPACE: ...]` telemetry headers. *(Per-run Wave-2 audit note: `wave2_rematch_card3_dual.json` ran the exact canonical `240s/600s/900s` defaults, whereas `wave2_rematch_card1.json` used explicit `360s/660s/660s` overrides and `wave2_rematch_coder30b_clean.json` used `360s/660s/900s` overrides.)*
- **Persistent RE scratchpad & iterative compiler/counterexample feedback**: Writable `notes.md` & `draft.c`, real `clang -O2` diagnostics, and concrete mismatch diffs against `libobf.so` via `compile_and_check_c` (while keeping perturbed `liborig.so` hidden).
- **Full `32K–128K` context + dual-mode context compaction**: Agent-invoked `compact_context` meta-tool + automatic `75%` Stage-A/Stage-B folding into `<compacted_working_memory>`, paired with right-sized per-turn `max_tokens = 10,240..16,384`.
- **Three live production harness fixes (`#116`, `#118`, `#120`) verified under 14–28 concurrent streams**:
  1. Native `httpx.AsyncClient` (`agenerate`) closing TCP sockets immediately on `asyncio.wait_for` deadline so `vllm serve` aborts zombie decodes immediately (`#116`).
  2. `_repair_json_string_literals` escaping raw multi-line Python scripts inside `<tool_call>` JSON + guarding the System-1 zero-tool shortcut on `task.exported_symbol in extracted_c` so Python f-strings `{...}` never trigger premature Turn-3 exits (`#118`).
  3. Graceful `RedToolCallResponse(ok=False, error="Unknown tool ...")` + `return_exceptions=True` per-episode isolation so hallucinated tool names never abort sibling episodes (`#120`).

### 1B.1 Wave-2 Live Full-Context Rematch Results (`probe_pack_v2`, 14–28 Concurrent Async Agents)

| Rematch Run & Artifact | Hardware & Serving Mode | Model(s) & Open Context | Peak VRAM | Concurrent Agents | Turns (Mean / Max) | Real Tool Calls & Compactions | Compile Rate (**vs. 4K Wave-1**) | Best `.text` Compression & Partial Vectors | Throughput & CU Spent |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| **`rematch_card1.json`** *(Flagship Hybrid MoE)* | **G4 96 GB** (`1×vLLM` BF16, `:8001`) | **`Qwen/Qwen3.6-35B-A3B`** (`65,536` ctx, `10,240`/turn, `thinking=medium`) | `88.56 / 95.59 GiB` | **14** | `76` (`5.43` / `8`) | **`62` calls** (`emu:21, py:16, inspect:14, check_c:7, submit:4`); **`7` grace auto-submits** | **`42.86%` (`6/14`)** *(up from **`0.00%`**!)* | **`6.29×` mean** (`miniz_adler32`: **`10.99×`**, `19/85` vecs; `siphash_2_4`: **`8.64×`** [draft `12.10×`]; `tinyaes`: `8/36` vecs) | **`474.69 tok/s` agg** (`52.54 tok/s`/req) · `~4.28 CU` |
| **`rematch_card1.json`** *(Flagship Coder 128K)* | **A100-80GB** (`1×vLLM` BF16, `:8001`) | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (`131,072` ctx, `10,240`/turn) | `71.47 / 80.00 GiB` | **14** | `97` (`6.93` / **`26`**) | **`84` calls** (`inspect:51, py:13, emu:11, check_c:6, submit:2, compact:1`); **`-13,855` tok compacted** | `14.29%` (`2/14` agentic*; `57.14%` static) | `cjson_parse_hex4`: **`14.74×`** (`457->31 B`, `4/4` local diff, **`34/44` hidden vecs**); `miniz_adler32`: **`12.17×`** (`2652->218 B`, `19/85` vecs) | `177.22 tok/s` agg (`167.0s` wall, `0` timeouts) · `~3.15 CU` |
| **`rematch_coder30b_clean.json`** *(Post-`#116/#118/#120` Clean L4 MoE)* | **L4 24 GB** (`1×vLLM` Marlin W4A16, `:8001`) | **`nm-testing/Qwen3-Coder-30B-A3B-Instruct-W4A16-awq`** (`32,768` ctx, `10,240`/turn) | **`20.62 / 22.49 GiB`** (`96.8%` peak KV) | **14** | **`245`** (**`17.50`** / **`32`**) | **`130` calls** (`inspect:89, emu:22, py:13, compact:5, check_c:1`); **`5` autonomous `compact_context` (`-41,056` tok, `-82.5%`)**; **`0` crashes** | `7.14%` (`1/14` within `360–900s` L4 clock) | `tinyaes_mixcolumns`: **`2.49×`** (`319->128 B`, `1/2` local diff, saved via grace auto-submit); **`12` clean `#116` socket aborts** | `28.40 tok/s` gen (`~2,890 tok/s` prefill+gen) · **`0.94 CU`!** |
| **[`wave2_rematch_card3_dual.json`](evidence/wave2_rematch_card3_dual.json)** *(True 1-Card 2-Engine Packing)* | **G4 96 GB** (**`2×vLLM` BF16** on `:8001` & `:8002`, `0.42 + 0.49` util: `40,196 + 46,690 MiB`) | **Engine 1**: `DeepSeek-R1-0528-Qwen3-8B` (`65,536` ctx, `28,672`/turn)<br>**Engine 2**: **`Qwen/Qwen3-14B`** (`65,536` ctx, `28,672`/turn) | **`86,900 / 97,887 MiB`** (**`88.78%` packed**) | **`28` (`14 + 14`)** | `R1-8B`: `3` (`0.21`)<br>`Q3-14B`: **`45` (`3.21`)** | `R1-8B`: `2` calls (`244.5K` `<think>` tok burned @ `28K`/turn)<br>`Q3-14B`: **`42` calls**, `7` grace auto-submits | `R1-8B`: `0.00%`<br>**`Q3-14B`: `21.43%` (`3/14`)** | **`355,432` server tokens generated** across 28 simultaneous streams (`96.5%` / `76.8%` peak KV) | **`557.86 tok/s` peak** (`331.4 + 226.4`), `400.26 tok/s` avg · **`7.71 CU`** |

*\*Pre-`#118` A100 run had Python `{...}` shortcut exits on non-compiled episodes; post-`#116/#118/#120` lifted mean turns from `6.93 -> 17.50` (`245` turns, `0` premature exits, `0` crashes).*

> **Metric Honesty Callout — Strict Separation of `full pass@1 = 0/14 (0.00%)` vs. `compile_rate` & Compiling-Only Compression**:  
> Across **all** Wave-2 full-context runs on max-difficulty `probe_pack_v2` (perturbed + 4-pass obfuscated), **strict `full pass@1` (100% hidden fuzz + SLA pass) was `0/14 (0.00%)`** for every model (`Qwen3.6-35B-A3B` compiled `6/14 [42.86%]` with `6.29×` compiling-only `.text` compression; `Qwen3-Coder-30B-A3B-Instruct` reached `34/44` hidden vectors on `cjson_parse_hex4` despite `4/4` local diff pass). We never conflate `compile_rate` or compiling-only `.text` compression of failing candidates with verified `full pass@1` solves. This 0% max-difficulty cliff directly motivates our **`S0 -> S1 -> S2` curriculum**, expanding `compile_and_check_c` from `3 -> 10` stratified visible vectors (`DEFAULT_CHECK_VISIBLE_VECTORS = 10`), and Gate 3A's `S0/S1 Val full pass@1 >= 20%` exit bar (see [`docs/roadmap.md`](roadmap.md)).

### 1B.2 Four Critical Architectural Proofs from Wave 2

1. **Per-Turn `max_tokens = 10,240..16,384` Inside `64K–128K` Context Is the Multi-Turn Sweet Spot**:
   - Raising per-turn `max_tokens` from `4,096 -> 10,240` inside a `65,536` window completely eliminated `<think>` truncation on `Qwen/Qwen3.6-35B-A3B`, lifting agentic compile rate from **`0.00% -> 42.86%`** (`6.29×` `.text` compression).
   - Conversely, setting per-turn `max_tokens = 28,672` on `DeepSeek-R1-0528-Qwen3-8B` (`rematch_card3_dual.json`) allowed Turn-0 `<think>` monologues to consume `17,000–25,000` tokens per stream (~600s at 28-way sharing), starving tool iterations (`0.21` completed turns/ep). Thus **`configs/default_{g4,a100,l4}.yaml` now standardize on `generation.max_tokens: 10240..16384` inside `32K–128K` open contexts**.
2. **Autonomous `compact_context` Works Out-of-the-Box Without Fine-Tuning**:
   - Across the `128K` A100 and `32K` L4 runs, `Qwen3-Coder-30B-A3B-Instruct` autonomously invoked `compact_context` **6 times** when `[WORKSTATION CLOCK: ... | Context: ...]` signaled high context occupancy — folding bulky `radare2`/`objdump` histories by **`82.5%`** (e.g. `11,427 -> 1,665` tokens on `siphash_2_4`, `11,327 -> 1,679` on `cjson_utf16`, saving **`54,911` tokens** total with `0` context-overflow retries).
3. **True Single-GPU Multi-Engine Packing (`instances_per_gpu: 2`) Verified at `88.78%` VRAM & `557.86 tok/s`**:
   - Running two independent `vllm serve` processes (`:8001` and `:8002`) on ONE `G4` 96 GB card achieved zero OOMs, clean KV isolation (`96.5%` & `76.8%` KV utilization), and **`557.86 tok/s`** combined throughput across **28 simultaneous agent episodes** — validating simultaneous **Blue + Red co-residency on a single 96 GB GPU** during self-play.
4. **Why 30B-A3B MoE W4A16 Fits 14-Stream `32K` on a `2.73 CU/hr` 24 GB `L4` While Dense `Qwen3.8-27B-AWQ` Requires `G4`**:
   - On 24 GB `L4` (`22.49 GiB`), `nm-testing/Qwen3-Coder-30B-A3B-Instruct-W4A16-awq` (`15.56 GiB` Marlin W4A16, 4 KV heads = `96 MiB/1K tok`, pure transformer) left `~4.4 GiB` for KV cache, serving 14 concurrent `32,768`-ctx episodes (`245` turns) for just **`0.94 CU`**.
   - By contrast, live testing `cyankiwi/Qwen3.8-27B-AWQ-INT4` (`--language-model-only`) on 24 GB `L4` proved that `18.4 GiB` language weights + 48 Gated DeltaNet recurrent-state layers force vLLM `0.34.0` to align unified Mamba+KV pages to **`832` tokens (`+6.26%` padding)**, exceeding remaining L4 VRAM at `max_num_seqs=10..14`. Dense 27B DeltaNet hybrids (`Qwen3.8-27B`) should therefore run exclusively on `G4` 96 GB (`87.8 GB` BF16, `294.4 tok/s`).

---

### Why Eliminated Families Lost (Wave 1 + Wave 2 Confirmed)

1. **Single-Shot Decompilers (`AutoDecompiler-6.7B-e2e`, `AutoDecompiler-30B-e2e`) Collapsed Under Real Obfuscation**:
   - `AutoDecompiler-6.7B-e2e` compiled only **1/14 (`7.14%`)** completions (and that lone compiled function immediately crashed with **`SIGSEGV` on vector 0**), suffered `64.29%` truncation within its `4096`-token window, omitted standard C headers (`uint8_t`, `uint64_t`, `NULL`), and cannot invoke RE tools or emit Blue LLVM pass pipelines.
   - `AutoDecompiler-30B-e2e` failed **all 4 vLLM BF16 load attempts with CUDA OOM** (`94.68 / 94.97 GiB` on G4 — unlike stock `Qwen3-Coder-30B-A3B-Instruct`, which loaded cleanly in `86.08 GB` with `0` warnings), fell back to `transformers` BF16 at `93.98 GB`, and timed out at `900s` on a single 7-task batch.
2. **Gemma-4 (`gemma-4-12B-it` FP8 on L4, `gemma-4-26B-A4B-it` BF16 on A100-80GB) Stalled on `TRITON_ATTN` + Hit Training Bugs**:
   - Gemma-4's heterogeneous attention head dimensions (`sliding_attention: 256, full_attention: 512`) forced vLLM `0.34.0` onto its slow `TRITON_ATTN` fallback when FlashAttention-4 was unavailable, stalling both `gemma-4-12B-it` (timed out @`1020s` on L4) and `gemma-4-26B-A4B-it` (pivoted @`16m` on A100-80GB).
   - Live A100-80GB BF16 GSPO + `ARCH_MOD` smoke additionally exposed two real Gemma-4 training blockers (now fixed & regression-tested in `src/`): PEFT `0.22.0` rejected vision-tower `Gemma4ClippableLinear` wrappers under leaf-name LoRA matching, and tied embeddings / embedding scaling broke Step-0 identity unless resized in-place.
3. **Tesla T4 (`16 GB`, `1.32 CU/hr`) + `transformers` NF4/FP16 Is Economically Dominated by L4 vLLM**:
   - Without native BF16, FlashAttention-2, or vLLM, `Qwen3-4B-Thinking-2507` on T4 spent `356.7s` loading and hit a `1200s` kernel silence timeout on 14 static prompts (`0` completed outputs). Paying `2.07×` more per hour for `L4` (`2.73 CU/hr`) unlocks vLLM BF16 at `170.1–239.0 tok/s` (and even `30B-A3B` Marlin W4A16 at `32K` ctx!) — **>20× better tokens per CU**.
4. **Unconstrained Reasoning Models Without Per-Turn Token Governance (`DeepSeek-R1-0528-Qwen3-8B`, `Qwen3-4B-Thinking-2507`)**:
   - Under `4K` caps they hit `100%` `<think>` truncation; under uncapped `28K`/turn inside `64K` (`rematch_card3_dual.json`), `R1-8B` burned `244,538` `<think>` tokens across `0.21` turns/ep — proving reasoning agents require either `thinking_mode="medium"` + `max_tokens=10240..16384`/turn (`Qwen3.6-35B-A3B`: `42.86%` compile) or two-stage `<think>` budget-forcing.

## 2. Live Verified Colab Pro+ 2026 Hardware, Concurrency & CU Spend

### 2.1 Live-Observed Software Stack & Hardware Rates

All metrics below were captured directly from live Colab Pro+ sessions on **December 8, 2026** (`nvidia-smi` + `colab usage` differential rate measurement):

- **Colab Pro+ Runtime Stack (Dec 2026)**: Python `3.13.16`, CUDA `13.0` (driver `580.82.07`), PyTorch `2.14.0/1+cu130`, `vllm 0.34.0`, `transformers 5.22.2` (stock `5.24.1`), `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`, `triton 3.8.0`, `hf_xet` installed, `~231–236 GB` free local SSD per VM.
- **Verified Concurrency Cap**: **3 concurrent active GPU sessions** per Pro+ account (`G4 + 2×L4` ran smoothly together at exact additive rate `12.35 + 2.73 + 2.73 = 17.81 CU/hr`). Requesting a 4th GPU session returns capacity/assignment rejection until one slot frees; transient `503`/capacity busy errors on `G4`/`H100`/`A100` during peak windows resolved cleanly via automatic `G4 -> A100 --high-mem` fallback on retry round 2.

> **Non-SLA Observation Disclaimer (Dec 8, 2026)**: The CU/hr rates and hours below are **account- and date-specific point-in-time observations** measured on December 8, 2026 (`2,466.39 CU` was the post-Wave 1 snapshot; the settled post-Wave 2 balance is **`2,446.03 CU`** = `198.1 G4-h` / `896.0 L4-h` in [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json)). They are **NOT Google Colab SLA guarantees**.

| Colab Tier (`--gpu`) | Live `nvidia-smi` GPU Model | Compute Cap | Usable VRAM | Native Precision | **Observed Dec-8 CU/hr** | Prior Estimate | Hours per `2,466.39 CU` *(Post-Wave 1 Snapshot)* | Operational Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T4`** | `Tesla T4` | `sm_75` | `14.56 GiB` (`15,360 MiB`) | FP16 only (**no BF16/FP8**) | **`1.32 CU/hr`** | `1.3–1.9` | `1,868.5 h` | **Deprecate for RL/probing** — `transformers` NF4/FP16 timed out @1200s |
| **`L4`** ★ | `NVIDIA L4` | `sm_89` | `22.03 GiB` (`23,034 MiB`) | **BF16 + FP8** | **`2.73 CU/hr`** | `4.50` | **`903.4 h`** *(post-Wave 2: `896.0 h`)* | **Best Off-Policy Harvester (`2×L4` W4A16) & Compact Tier** — 40% cheaper than prior cap; `17.6×` KV conc on 4B BF16 & clean 14B FP8 |
| **`G4`** ★★ | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | `sm_120` | **`94.97 GiB`** (`97,887 MiB`) | **BF16 + FP8 + FP4** | **`12.35 CU/hr`** | `11.50` | **`199.7 h`** *(post-Wave 2: `198.1 h`)* | **Unrivaled Flagship RL Workhorse** — **cheaper than A100-80GB**, `+15.7 GiB` more VRAM, deterministic 96 GB allocation, `688 tok/s` MoE! |
| **`A100 --high-mem`** | `NVIDIA A100-SXM4-80GB` | `sm_80` | `79.25 GiB` | **BF16** (no native FP8) | **`13.10 CU/hr`** | `13.5–15.0` | `188.3 h` *(post-Wave 2: `186.7 h`)* | **Fallback Only** (`fallback_gpu_tier: A100_80GB`) — costs **`+0.75 CU/hr` more** than `G4` for `16 GB` less VRAM |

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
| **Account Reconciled Total (Wave 1)** | **4 tiers** | — | **`01:08–04:06`** | **365.1 VM-min** | **`34.49` est. / `33.61` billed** | **Exact settled Colab delta: `2,500.00 - 2,466.39 = 33.61 CU`** *(difference reflects Colab provisioning/kernel startup billing granularity)* |

### 2.3 Wave-2 (`20.36 CU`) & Cumulative (`53.97 CU`) Reconciled Ledger Summary

Exact balance checkpoints verified directly against [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json):

| Wave-2 Run / Accounting Line | GPU Tier | UTC Window (Dec 8, 2026) | Billed Delta (CU) | Settled Balance After (CU) | Evidence Artifact |
| :--- | :---: | :---: | ---: | ---: | :--- |
| **Post-Wave 1 Starting Balance** | — | `05:37:13Z` | — | `2,466.39` | [`cu_ledger.json`](evidence/cu_ledger.json) |
| `rematch_card3_dual` (2-engine packing, `0.42+0.49` util, 28 agents) | `G4` | `05:37–06:20Z` | `-7.71` | `2,458.68` | [`wave2_rematch_card3_dual.json`](evidence/wave2_rematch_card3_dual.json) |
| `rematch_card1` (pre-fix `Qwen3-Coder-30B-A3B` 128K BF16) | `A100-80GB` | `06:26–07:17Z` | `-3.15` | `2,455.53` | [`wave2_rematch_card1.json`](evidence/wave2_rematch_card1.json) |
| `rematch_card1` (post-fix `G4`: `Qwen3.6-35B-A3B` `-4.28` + teardown) | `G4` | `07:17–08:04Z` | `-5.32` | `2,450.21` | [`wave2_rematch_card1.json`](evidence/wave2_rematch_card1.json) |
| `Qwen3.8-27B-AWQ` L4 Mamba+KV trials (`-3.01`) + L4 teardown tick (`-0.23`) | `L4 / G4` | `08:04–10:27Z`, `10:49–10:51Z` | `-3.24` | *(reconciled)* | [`wave2_rematch_card2.json`](evidence/wave2_rematch_card2.json) |
| `rematch_coder30b_clean` (Marlin W4A16 32K, 245 turns, 5 compactions) | `L4` | `10:27–10:49Z` | `-0.94` | `2,446.26` | [`wave2_rematch_coder30b_clean.json`](evidence/wave2_rematch_coder30b_clean.json) |
| `rematch_card2` fail-fast abort (`47.88s`, `0.00 CU` delta) | `L4` | `10:51–10:52Z` | `0.00` | **`2,446.03`** | [`wave2_rematch_card2.json`](evidence/wave2_rematch_card2.json) |
| **Wave-2 Total / Cumulative Total (`Wave 1 + Wave 2`)** | — | — | **`20.36` / `53.97`** | **`2,446.03`** | **`Active assignments: 0`, `0.00 CU/hr`** |

---

## 3. Benchmark Suite (`probe_pack_v2`) & Full Consolidated Results

### 3.1 Locked Benchmark Pack ([`docs/evidence/probe_pack_v2.json`](evidence/probe_pack_v2.json))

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

**Auditing raw Wave-1 G4 static response traces (summarized in [`docs/evidence/wave1_probe_results_g4.json`](evidence/wave1_probe_results_g4.json)) proves this is a decoding-control failure, NOT an inability to reverse-engineer obfuscated assembly**:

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

## 5. Dual-Monster Phase-3 RL & Toolchain Roadmap (`2,446.03 CU` Budget)

With **`2,446.03 CU` remaining** after Wave 1 (`33.61 CU`) and Wave 2 (`20.36 CU`) — equivalent to **`198.1 G4-hours`** at the Dec 8 observed `12.35 CU/hr` rate or **`896.0 L4-hours`** at `2.73 CU/hr` *(point-in-time non-SLA observations, NOT Google Colab SLA guarantees)* — we commit **100% of remaining CU to two architecturally heterogeneous flagship Monster Models** (`0 CU` spent on 4B/14B edge distillation) powering a production **3-Mode Heuristic Adversarial Binary Obfuscation & RE Toolchain** (`obf-re-rl re`/`deobfuscate`, `obf-re-rl obfuscate --mode standard`, `obf-re-rl obfuscate --mode boost|adversarial|hybrid`). See **[`docs/roadmap.md`](roadmap.md)** for the full specification and 10-point Gate 3A checklist.

### 5.1 Dual-Monster Native `vllm v0.34.0` Stack (`G4 96 GB` + `2×L4 24 GB` Harvesters)

- **`OBF-RED-MONSTER` (Multi-Turn x86-64 RE Agent)**: `Qwen/Qwen3.6-35B-A3B` (`65,536` ctx BF16 on `G4`, `max_num_seqs: 32`, `language_model_only: true`, `kv_cache_dtype: auto`, `max_tokens: 16384`/turn) + **`ARCH-1+`** `native_shared_expert_width_expansion` (`target_intermediate_size: 1536` default / `2048` ablation, `expand_mtp: true` unlocking lossless `qwen3_5_mtp` speculative decoding) + **`ARCH-3`** `semantic_domain_vocab_extension` + **`ARCH-5`** `aux_verifier_value_head` (training-only, stripped on vLLM export). *(Screened alongside `Qwen3-Coder-30B-A3B` & `<= 6 CU` `Nanbeige4.3-33B` FP8 in Gate 3A.)*
- **`OBF-BLUE-MONSTER` (Adaptive 9-Pass Compiler-IR & Hybrid Obfuscator)**: `Qwen/Qwen3-Coder-30B-A3B-Instruct` (`131,072` ctx BF16 on `G4`, `max_num_seqs: 64`) + **`ARCH-2`** `native_qwen3_moe_shared_expert_injection` (`shared_expert_intermediate_size: 1024`, native `vllm v0.34.0` + standalone HF `auto_map`) + ablation-gated **`ARCH-4`** `dense_top_block_expansion` (`num_new_layers: 2`) + **`ARCH-6`** 0-CU LLVM-18 IR/CFG `<cfg_profile>` + **9-pass LLVM-18 v0.4** (`mba_sub`, `const_enc` v2, `bcf` w/ entry-block `alloca`, `cff` w/ `mba_state=1`, `ind_br`, `bb_split`, `inst_sub` w/ `poly_mba`, `opaque_loop`, `stack_alias`; zero §B.8 anti-agent text notices) + vLLM **XGrammar** constrained JSON decoding + **`ARCH-3`** + **`ARCH-5`**.
- **Off-Policy Trajectory Harvesting (`2×L4 24 GB`, `5.46 CU/hr` combined observed Dec 8)**: `nm-testing/Qwen3-Coder-30B-A3B-Instruct-W4A16-awq` (`32,768` ctx, 14 concurrent agents/L4 = 28 streams) harvesting verified `split == "train"` trajectories for RFT and Truncated Importance Sampling (`C=2.0`) replay on `G4`.
- **Training Integrity & Frontier RL Stack**:
  - Fail-closed `save_arch_mod_state` / `load_arch_mod_state` (`arch_mods_weights.pt` + SHA-256 `arch_mods_manifest.json`), `disable_arch_mods(model)` zero-drift KL isolation, and IEEE-754 unbiased `fair_cast_export_bf16`.
  - Persistent single-`G4` in-place `Rollout -> Stop vLLM (< 500 MiB VRAM, HF cache preserved) -> Train -> Reload` (`reuse_session_for_training: true`).
  - Segmented `trajectory_segments` compaction loss ($w_k = N_k / N_{\text{ep}}$), **SAPO** / **GSPO** (`eps_low=3e-4, eps_high=4e-4`, frozen routers, DAPO, Dr.GRPO) / **Seq-CISPO**, Train-only **HDPO/DualOPSD**, **SuffiCE**, **TriGRPO** + progress-aware regression penalty, and **PSRO/PFSP/Nash-Elo + PAIRED** co-evolution.

### 5.2 Reconciled `2,446.03 CU` Stage-Gated Portfolio Allocation

Matches [`docs/roadmap.md`](roadmap.md) and [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json) verbatim:

| Phase / Milestone | GPU Tier & Config | Budget Cap (CU) | Est. GPU-Hours *(Dec-8 Non-SLA Rates)* | Concrete Objectives & Mandatory Go/No-Go Gate |
| :--- | :--- | ---: | :--- | :--- |
| **M1–M3 & E2E — Local Pre-GPU Hardening** | Local CPU + Docker ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) | **`0.00 CU`** | Local | 9-pass TSan LLVM-18 v0.4, 92-fn triple-disjoint corpus (`58/14/20` locked) + synthetic Train + `CC0-1.0` bridge, `ARCH_MOD` v2 fail-closed persistence, segmented RL engine + CPU oracle, single-`G4` handoff, 3-mode toolchain, CI & redacted evidence. |
| **M4 — Gate 3A (Hardened 10-Point Live `G4` Gate)** | `G4` + `L4` ([`phase3a_gate_g4.yaml`](../configs/phase3a_gate_g4.yaml)) | **`<= 40.00 CU`** | `~3.0 G4-h` + `~1.0 L4-h` | `<= 6 CU` micro-screen (`Nanbeige4.3-33B` FP8 vs `Qwen3.6-35B-A3B` & `Qwen3-Coder-30B-A3B`), Vanilla Split-rsLoRA 2-step `G4` smoke FIRST, then `ARCH-1+` (+ `qwen3_5_mtp`) & `ARCH-2` 2-step smoke + `save->reload->forward` + native `vllm v0.34.0` parity (`>= 350 tok/s`) + S0/S1 Val `full pass@1 >= 20%`. |
| **M5 — Phase 3B (Cliff-Breaking RFT, DualOPSD, Blue Foundation & Arch Ablation)** | `1×G4` + `2×L4` ([`phase3b_rft_dualopsd_g4.yaml`](../configs/phase3b_rft_dualopsd_g4.yaml), [`phase3b_l4_harvester.yaml`](../configs/phase3b_l4_harvester.yaml)) | **`<= 240.00 CU`** | `~16 G4-h` + `~15 L4-h` | `S0->S1->S2` 4-pillar `BinMirror`/Z3/Unicorn mining + Hindsight Repair + GRPO-RoC -> Red RFT + Train-only HDPO/DualOPSD (`Val S2 full pass@1 >= 30%`); Blue 9-pass + `<cfg_profile>` + XGrammar (`Val SLA >= 96%`); matched-budget `ARCH_MOD` ablation vs Vanilla Split-rsLoRA. |
| **M6 — Phase 3C (Core Dual-Monster Frontier RL & PSRO Co-Evolution)** | `1×G4` + `2×L4` ([`phase3c_psro_dual_monster_g4.yaml`](../configs/phase3c_psro_dual_monster_g4.yaml)) | **`<= 1,320.00 CU`** | `~95 G4-h` + `~54 L4-h` | Asymmetric `OBF-RED-MONSTER` mastery (MTP-3 TriGRPO + regression penalty + SAPO/GSPO + HDPO + SuffiCE + Fair Cast + `-O0..-Os` & Polaris/OLLVM dialects + `2×L4` TIS Replay) -> 12–15 Gen Coupled Blue↔Red PSRO/PFSP/Nash-Elo + Frozen Anchors + PAIRED Purple + Blue L2.5 Hybrid C+IR -> gated frontier sprint. |
| **M7 — Phase 3D (E2E Tiers 1–5, 3-Mode Toolchain & Blind Held-Out Gauntlet)** | `G4` + `L4` ([`phase3d_eval_toolchain.yaml`](../configs/phase3d_eval_toolchain.yaml)) | **`<= 400.00 CU`** | `~30 G4-h` + `~11 L4-h` | 100% E2E Tiers 1–4 + Tier 5 hardening -> live 3-mode toolchain validation (`re`, `obfuscate --mode standard`, `obfuscate --mode boost\|hybrid`) -> ONE-TIME unlock of 20-fn `final_held_out` (`100` fuzz + `-O3`/`-Os`) + `CC0-1.0` `decompile-eval` bridge vs open-weight flagships & published frontier cyber benchmarks (incl. `GPT-6 Cyber`) + turnkey `eval-frontier-api` CLI -> archival & clean push. |
| **Contingency & Capacity Reserve (18.2%)** | Any | **`446.03 CU`** | — | Unallocated safety buffer for Colab `HTTP 503` retries, rate surges, or extended Phase 3C/3D runs. |
| **Total Reconciled Remaining Budget** | — | **`2,446.03 CU`** | — | **`0.00 + 40.00 + 240.00 + 1,320.00 + 400.00 + 446.03 = 2,446.03 CU`; strict `Active assignments: 0` on every run.** |
