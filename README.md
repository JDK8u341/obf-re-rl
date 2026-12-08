# `obf-re-rl`

**Portable RL Self-Play for Binary Obfuscation (Level-1 C & Level-2 LLVM-18 Pass Pipelines) ↔ Multi-Turn Tool-Augmented & Static Reverse Engineering on Real Open-Source C Projects.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
**Repository**: <https://github.com/JDK8u341/obf-re-rl>

`obf-re-rl` strictly separates **local deterministic binary verification & offline RE workstation execution** from **cloud GPU inference and customizable RL post-training**:
- **Local Air-Gapped Docker (`docker/Dockerfile.verifier`)** owns the pre-baked real open-source C corpus (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`), anti-memorization AST/token perturbation, **Blue Level-2 LLVM-18 New-Pass-Manager obfuscation plugins** (`mba_sub`, `const_enc`, `bcf`, `cff` hooked at `OptimizerLastEP` to survive `clang -O2`), **Red's real-world offline RE workstation** (`radare2`, optional `r2ghidra`, `capstone`, `unicorn`, `z3-solver` over read-only stripped `libobf.so` + `abi.h` plus persistent per-session `notes.md` & `draft.c`, real `clang -O2` diagnostics & concrete counterexample diffs), `seccomp-bpf`/`rlimit` differential `.so` verification (ASan/UBSan), anti-cheat & `.rodata`/bytecode-smuggling guards, and wall-clock **time-efficiency** reward scoring (`time_efficiency_shaper`).
- **Async Multi-Instance, Time-Budgeted, Context-Compacting Agent Runtime (`src/obf_re_rl/orchestrator/agent_harness.py`)** drives **16–32 concurrent live RE episodes** (`AsyncREAgentRunner` + `AgentContextManager`) with difficulty-aware wall-clock deadlines (`240s` easy / `420s` medium / `600s` hard / `900s` extreme + `+30s` submit grace & automatic grace-period finalization of the best verified `draft.c`), live per-turn `[WORKSTATION CLOCK: ...]` + `[WORKSPACE: ...]` telemetry headers with `<60s` / `<25%` urgency warnings, **64K–128K open max contexts** (no artificial 4K token / 4-step / 8-probe caps), and **dual-mode context compaction** (agent-invoked `compact_context` meta-tool + automatic Stage-A observation pruning & Stage-B LLM summary fold into `<compacted_working_memory>`).
- **Cloud GPU (`src/obf_re_rl/cloud/`)** runs **only** model inference and RL post-training via the Google Colab Pro+ CLI (`T4`, `L4`, **`G4` 96 GB Blackwell**, `A100-80GB`, with isolated per-worker `--config` concurrency) or any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama) — supporting **Single-GPU Multi-Instance execution** (Mode 1: shared continuous-batching vLLM with prefix caching & `max_num_seqs=32..64`; Mode 2: `instances_per_gpu: 2..3` isolated `vllm serve` processes packed onto one 80–96 GB GPU with disjoint ports & split `gpu_memory_utilization`), **MoE Split-LoRA GSPO** (sequence-level IS ratio, `eps_low=3e-4`/`eps_high=4e-4`, frozen routers), **512-token chunked `lm_head` log-probs**, and **strict `<tool_response>` token masking** in both policy gradient and KL loss.
- **Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY`)** lets you declaratively modify model architecture before RL/SFT via `ModelSpec.arch_mods` (including Step-0-identity **LLaMA-Pro block expansion**, **zero-initialized gated MoE shared domain expert adapters**, **domain special-token embedding resize**, and **YaRN/NTK RoPE context scaling**) with portable `arch_mods_manifest.json` serialization.
- **12 Typed Plugin Registries (`src/obf_re_rl/registry.py`)** let you plug in new compiler toolchains, LLVM passes, RE tools, sandboxes, anti-cheat rules, reward metrics, architecture mods, prompt strategies, and cloud/RL backends via YAML without modifying core loops.

---

## Repository Layout

```text
obf-re-rl/
├── LICENSE                         # Apache License 2.0 (Copyright 2026 JDK8u341)
├── pyproject.toml                  # Python >=3.12 package & [dev,verifier,cloud] extras
├── configs/                        # Right-sized GPU, open-context & multi-instance YAML profiles
│   ├── default_t4.yaml             # Tesla T4 16GB (FP16/NF4/MXFP4, 1.32 CU/hr live-verified)
│   ├── default_l4.yaml             # NVIDIA L4 24GB (24K-32K open ctx, Qwen3-14B FP8 + Qwen3.5-4B, 2.73 CU/hr)
│   ├── default_a100.yaml           # NVIDIA A100-80GB (64K open ctx, instances_per_gpu=2 packing, 13.10 CU/hr)
│   ├── default_g4.yaml             # Colab Pro+ G4 96GB Blackwell (64K-128K open ctx, 28-way async, 12.35 CU/hr)
│   └── probe_sweep_2026.yaml       # <15 CU 4-way concurrent Static + Agentic RE probe matrix
├── docker/
│   ├── Dockerfile.verifier         # Portable Ubuntu 24.04 offline verifier + LLVM-18 pass + RE tools
│   ├── docker-compose.yml          # Local HTTP verifier & air-gapped runner configs
│   └── entrypoint.sh
├── docs/
│   ├── probe_results.md            # Live Colab Pro+ empirical model selection report & Phase-3 RL roadmap
│   ├── architecture.md             # Full architecture: real RE workstation, time budgets, compaction, GSPO & ARCH_MOD_REGISTRY
│   ├── model_survey.md             # Compact 2B–9B baseline survey (T4/L4)
│   └── research/                   # Dec 2026 deep research reports
│       ├── re_agent_and_toolchains.md    # Static vs Agentic RE, LLVM-18/xollvm, offline tool sandbox
│       ├── large_scale_rl_economics.md   # Colab G4 96GB, MoE Split-LoRA GSPO, 2,500 CU budget
│       ├── large_models_2026.md          # Live-verified 12B–36B Dense & 16B–57B MoE audit
│       └── re_and_agentic_models.md      # Decompiler specialists vs agentic coders
├── src/obf_re_rl/
│   ├── protocol.py                 # Strict Pydantic v2 schemas (extra="forbid"), TimeBudgetPolicy & HTTP API contracts
│   ├── registry.py                 # 12 typed PluginRegistry[T] extension points
│   ├── corpus/                     # Real C manifest, fetcher, slicer & composable AST perturber
│   ├── verifier/                   # Compiler, llvm_passes/ (LLVM-18 NPM plugin), red_tools.py, seccomp sandbox, scorer, FastAPI server
│   ├── cloud/                      # Colab G4/multi-instance CLI, OpenAI-compat, mock backend, arch_mods/, remote vLLM/GSPO workers
│   └── orchestrator/               # AsyncREAgentRunner, AgentContextManager, config loader, prompt strategies & workflows
└── tests/                          # Protocol, offline Docker E2E, agentic toolchain, time-budget harness, arch_mods & 0-CU cloud tests
```

---

## 1. Local Installation (Host / Dev)

Requires **Python >= 3.12** and **Docker**.

```bash
git clone https://github.com/JDK8u341/obf-re-rl.git
cd obf-re-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,verifier,cloud]"
```

Inspect all 12 registered plugin namespaces and validate YAML/hardware guardrails (0 CU):

```bash
obf-re-rl list-plugins
obf-re-rl check-config --config configs/default_g4.yaml
pytest
```

---

## 2. Build & Run the Portable Offline Docker Verifier

The verifier image pre-bakes 7 real C tasks across 5 pinned permissive-licensed open-source C libraries (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`), compiles the Apache-2.0 **LLVM-18 NPM obfuscation plugin** (`libObfPass.so`: `mba_sub`, `const_enc`, `bcf`, `cff`), and bundles the native/Python **offline Red RE workstation stack** (`radare2`, `r2pipe`, `capstone`, `unicorn`, `z3-solver`, plus optional `r2ghidra` — zero JVM, zero `ptrace`) so everything runs **100% offline** as non-root `uid 10001` with read-only rootfs, `cap_drop: [ALL]`, and `no-new-privileges`.

### Build & Offline Selftest (`--network none`)

```bash
docker build -f docker/Dockerfile.verifier -t obf-re-rl-verifier:latest .

# Strictly air-gapped selftest (tests corpus, Level-1/Level-2 LLVM passes, Red workstation & anti-cheat)
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true --tmpfs /tmp:rw,nosuid,size=512m \
  obf-re-rl-verifier:latest selftest
```

### Start the Local Verifier Service via Docker Compose

```bash
# 1. Default localhost HTTP API (127.0.0.1:8787; optional OBF_RE_RL_TOKEN / X-Verifier-Token)
docker compose -f docker/docker-compose.yml up --build -d verifier
curl -s http://127.0.0.1:8787/health | jq .

# 2. Air-gapped HTTP over Unix Domain Socket (--network none, zero network namespace)
mkdir -p artifacts/run && chmod 777 artifacts/run
docker compose -f docker/docker-compose.yml --profile airgap up -d verifier-airgap
curl --unix-socket artifacts/run/verifier.sock http://v/health | jq .

# 3. Air-gapped one-shot batch JSONL job runner (--network none)
docker compose -f docker/docker-compose.yml --profile job run --rm verifier-job
```

### Verifier HTTP Endpoints (`obf_re_rl.protocol.VERIFIER_ENDPOINTS`)

- `GET /health` — verifier readiness, toolchain versions, loaded corpus count, active plugins (12 registries), and available RE tools
- `GET /v1/corpus/tasks` — list sliced real C targets (7 tasks / 5 repos)
- `POST /v1/corpus/sample` — sample a target and apply validated anti-memorization perturbation (cached server-side; set HTTP timeout >= 120s for cold first-call ASan validation)
- `POST /v1/verify/obfuscation` — compile/strip/disassemble/sandbox-test Blue Level-1 C **or** Level-2 `PassPipelineSpec` (`clang -O2 -fpass-plugin=...`)
- `POST /v1/verify/deobfuscation` — verify Red recovered C against hidden perturbed `liborig.so`, score compression & time-efficiency reward, and compute coupled Blue reward
- `POST /v1/score/episode` — compute coupled Blue↔Red adversarial rewards
- `POST /v1/session/red/start` — provision an isolated offline RE workstation exposing read-only stripped `libobf.so` + `abi.h` and writable persistent `notes.md` / `draft.c`, auto-classifying `difficulty_tier` & wall-clock `time_budget_sec` from binary complexity
- `POST /v1/session/red/tool` — execute one bounded RE tool call (`inspect_binary` including `mode="notes"|"draft"`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c` returning real `clang -O2` diagnostics & concrete counterexample diffs) with live wall-clock enforcement & `+30s` submit grace
- `POST /v1/session/red/submit` — tear down the ephemeral session and grade `recovered_c_code` authoritatively against hidden perturbed `liborig.so`

---

## 3. Real-World RE Workstation, Time Governance & Context Compaction

Rather than throttling agents with toy 4-step / 8-probe / 4K-token caps, `obf-re-rl` simulates a realistic air-gapped Linux reverse-engineering workstation governed by wall-clock time:

- **Real Workstation State & Iterative Compiler/Diff Feedback**: Every Red session opens with stripped `libobf.so`, target `abi.h`, ELF/binary triage metadata, and writable scratchpad files (`notes.md`, `draft.c`) persisted across `run_python_analysis` (`z3`/`capstone`/`unicorn`) and `compile_and_check_c` (which returns real `clang -O2` warnings/errors, `.text` compression ratio, and exact concrete input/output mismatch counterexamples vs `libobf.so`, while keeping the hidden perturbed `liborig.so` & fuzz suite unseen until final grading). Default safety nets are generous (`max_steps: 32`, `probe_budget: 64`, `session_ttl_sec: 1800.0`).
- **Difficulty-Aware Wall-Clock Time Budgets (`TimeBudgetPolicy`)**: `estimate_task_time_budget()` auto-assigns per-task deadlines from obfuscated binary complexity (`text_bytes`, `disasm_lines`, `cfg_blocks`, `size_ratio`) unless explicitly overridden:
  - `easy` (`<150` asm lines, e.g. `pico_*`, `tinyaes_mixcolumns`, `cjson_parse_hex4`): **`240s` (4 min)**
  - `medium` (`150–650` asm lines, e.g. `miniz_adler32`, `cjson_utf16_literal_to_utf8`): **`420s` (7 min)**
  - `hard` (`>650` asm lines / full 4-pass CFF+MBA, e.g. `siphash_2_4`): **`600s` (10 min)**
  - `extreme`: **`900s` (15 min)**, all with a **`+30s` submit grace window** and **automatic grace-period finalization** of the best verified `compile_and_check_c` draft (`BestDraftTracker`) so verified work is never lost to a last-second clock tick.
  - `time_efficiency_shaper` (`exp(-0.8 * elapsed_sec / time_budget_sec)`) rewards fast wall-clock completion without penalizing helpful exploratory tool calls inside budget.
- **Live Per-Turn Clock & Context Headers**: Every turn begins with exact workstation telemetry:
  `[WORKSTATION CLOCK: remaining 312s / 420s (74% left) | Difficulty: MEDIUM | Context: 18,420 / 131,072 tok (14%) | Turn 4 | Probes left: 62/64]`
  `[WORKSPACE: Workspace files: abi.h, libobf.so, notes.md, draft.c | Best draft: compiles=yes, local_diff=3/3 match, comp=2.45x]`
  When `<60s` or `<25%` remains, an explicit `URGENT:` warning prompts immediate finalization (`compile_and_check_c` -> `submit_final_c`).
- **Dual-Mode Context Compaction (`AgentContextManager`)**:
  1. **Agent-Invoked `compact_context` Meta-Tool** (zero sandbox cost): The model explicitly folds bulky older disassembly/stdout dumps into a `<compacted_working_memory>` checkpoint while preserving pinned `abi.h`, binary triage digest, `notes.md`, latest verified `draft.c`, confirmed invariants, and live clock.
  2. **Automatic Dual-Stage Compaction** at `compact_trigger_ratio * max_context_tokens` (default `0.75`): *Stage A* losslessly prunes bulky older tool observations to digests + SHA-256/line counts while keeping recent turns verbatim; if context stays above `compact_stage_b_ratio` (`0.65`), *Stage B* invokes the live LLM (`build_compaction_summarizer_messages`) to synthesize a fresh `<compacted_working_memory>` checkpoint and opens a new RL trajectory segment.
- **Full Open Contexts & Async Multi-Instance Concurrency (`AsyncREAgentRunner`)**: Opens **64K–128K** context on `G4`/`A100-80GB` (`Qwen3-Coder-30B-A3B` 128K takes only ~12 GiB KV cache!) and **24K–32K** on `L4`, dynamically sizing per-turn `max_tokens` to fill available context (no 4K cap) and executing **16–32 concurrent async RE episodes** (`7 tasks × n` parallel instances) via `asyncio` + `httpx.AsyncClient` without batch-lockstep stalls.

### 0-CU Offline End-to-End Dry Runs (Static & Async Multi-Turn Agentic)

Exercise the full orchestrator against the real local Docker verifier (including Level-2 LLVM-18 passes and real `r2`/`capstone`/`z3`/`unicorn` Red tool calls) at **0 Colab CU** using the deterministic mock backend:

```bash
# Static v1 self-play dry run (0 CU)
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_l4.yaml \
  --backend mock \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --tasks-per-step 2 --group-size 2 --no-train

# Async time-budgeted Agentic RE + Level-2 LLVM-18 pass self-play dry run (0 CU)
python3 -m obf_re_rl.orchestrator.loop agentic-self-play \
  --config configs/default_g4.yaml \
  --backend mock \
  --mock-strategy agentic \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --tasks-per-step 2 --group-size 2 --max-concurrent 16 --no-train

# Explicit compact_context + compile_and_check_c dry run (0 CU)
python3 -m obf_re_rl.orchestrator.loop agentic-probe \
  --config configs/default_g4.yaml \
  --backend mock \
  --mock-strategy agentic_compact \
  --verifier-url http://127.0.0.1:8787 \
  --num-tasks 2 --max-concurrent 14
```

---

## 4. Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY`)

Post-training in `obf-re-rl` is not restricted to fixed-graph LoRA. Declare composable architecture mutations directly on `ModelSpec.arch_mods` in any YAML profile; `grpo_step.py` applies them prior to optimizer initialization, verifies Step-0 numerical identity (`atol <= 1e-5`) where applicable, reports added/trainable parameters in `TrainStepResult.arch_mod_reports`, and persists `arch_mods_manifest.json` alongside checkpoints:

```yaml
red_model:
  model_id: Qwen/Qwen3-Coder-30B-A3B-Instruct
  architecture: moe
  params_b: 30.53
  active_params_b: 3.3
  dtype: bfloat16
  max_model_len: 131072
  arch_mods:
    - name: special_tokens_resize        # Adds RE/tool/pass tokens with mean-embedding init
      params: { train_new_embeddings: true }
    - name: moe_shared_expert_adapter    # Zero-init gated residual shared domain expert + freeze_routers
      params: { intermediate_size: 512, freeze_routers: true }
    - name: identity_block_expansion     # LLaMA-Pro zero-init residual decoder layer insertion (BF16 & 4-bit BnB)
      enabled: false
      params: { layer_indices: [11, 23, 35, 47] }
    - name: rope_yarn_scale              # YaRN / dynamic NTK extended context for long disasm/tool traces
      enabled: false
      params: { factor: 2.0, original_max_position_embeddings: 8192 }
```

---

## 5. Cloud Inference, Single-GPU Multi-Instance Serving & MoE GSPO

### Free Read-Only Pre-Flight Checks (0 CU)

```bash
colab usage
colab sessions
obf-re-rl check-config --config configs/default_g4.yaml --check-colab-usage
```

### Single-GPU Multi-Instance Execution (`serve_vllm.py` & `colab_backend.py`)

High-spec 80–96 GB GPUs (`G4`, `A100-80GB`, `H100`) support two zero-public-port multi-instance modes:
- **Mode 1 — Shared-Engine Continuous Batching (`instances_per_gpu: 1`)**: Launches one persistent `vllm serve` daemon on `127.0.0.1:8000` with **64K–128K** context, `--enable-prefix-caching`, and `max_num_seqs=32..64`, serving **16–32 concurrent async RE agent episodes** via multiplexed micro-batched RPC (`use_persistent_vllm_server: true`).
- **Mode 2 — Multi-Engine Packing on ONE High-Spec GPU (`instances_per_gpu: 2..3`)**: Packs multiple isolated `vllm serve` processes onto a SINGLE `G4` 96 GB or `A100-80GB` card with disjoint TCP ports (`8000`, `8001`, …) and cleanly split `--gpu-memory-utilization` (e.g. `0.44 + 0.44` for dual 8B–14B or simultaneous Red+Blue models on one card, or weighted `0.55 + 0.33` for FP8 30B MoE + 8B):

```bash
# Dry-run single-GPU dual-instance packing plan (0 CU)
python3 src/obf_re_rl/cloud/remote_worker/serve_vllm.py \
  --gpu-tier G4 --instances-per-gpu 2 --port 8000 --gpu-memory-utilization 0.90 \
  --instance-model Qwen/Qwen3.5-9B \
  --instance-model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B \
  --dry-run
```

### GPU Right-Sizing Guide (Live-Verified Dec 2026 Colab Pro+)

| Tier | Config | Live Rate | Open Context & Concurrency | Precision / Training Stack | Best For |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **T4 (16 GB)** | `configs/default_t4.yaml` | **`1.32 CU/hr`** | `4K–8K` ctx | FP16 / NF4 / MXFP4 (**no BF16/FP8**) | Legacy fallback only — use L4 vLLM instead |
| **L4 (24 GB)** ★ | `configs/default_l4.yaml` | **`2.73 CU/hr`** | **`24K–32K` ctx**, `16`-way async | **Native BF16 + FP8** / 4-bit QLoRA | **Compact & Distillation Tier** (~903 h / 2,466 CU): **`Qwen/Qwen3-14B`** FP8 (`24K` ctx) & **`Qwen/Qwen3.5-4B`** BF16 no-think (`32K` ctx, `239.0 tok/s`) |
| **A100-80GB** | `configs/default_a100.yaml` | **`13.10 CU/hr`** | **`64K` ctx**, `instances_per_gpu: 2`, `24`-way async | **Native BF16** (no native FP8) | Automatic fallback (`fallback_gpu_tier: A100_80GB`) & dual-model 8B–14B single-card packing |
| **G4 (96 GB Blackwell)** ★★ | `configs/default_g4.yaml` | **`12.35 CU/hr`** | **`64K–128K` ctx**, `instances_per_gpu: 1..3`, `28`-way async | **Native BF16 + FP8**, Unsloth **Split-LoRA GSPO** (`eps_low=3e-4, eps_high=4e-4`, frozen routers, `kv_cache_dtype=auto`, `max_num_seqs=64` std / `32` hybrid) | **Primary Flagship RL Tier (+16 GB & cheaper than A100-80GB)**: **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (`128K` ctx, `377.5 tok/s`) & **`Qwen/Qwen3.6-35B-A3B`** (`64K` ctx, `688.4 tok/s`) |

### Running Cloud Probes or OpenAI-Compatible Endpoints

```bash
# Any local/remote OpenAI-compatible server (vLLM / SGLang / Ollama)
python3 -m obf_re_rl.orchestrator.loop agentic-self-play \
  --config configs/default_g4.yaml \
  --backend openai_compat \
  --set openai_compat.base_url=http://127.0.0.1:8000/v1 \
  --red-model Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --max-concurrent 28 --no-train
```

> **Colab Concurrency Safety**: Live Pro+ concurrency cap is **3 active GPU sessions** (`G4 + 2×L4 = 17.81 CU/hr`). `colab_backend.py` isolates each worker via `--config /tmp/colab_worker_<id>.json`, enforces global `max_total_cu` guardrails, supports automatic `G4 -> A100_80GB` fallback, and guarantees `colab stop` teardown in `finally` blocks.

---

## 6. Empirical Model Selection & Full-Context Workstation Rematch (Live Colab Pro+)

Two live Colab Pro+ GPU waves (**Wave 1**: 14-model 4-tier screening, `33.61 CU`; **Wave 2**: Full-Context `32K–128K`, wall-clock time-budgeted, real-workstation & 1-card 2-engine 28-agent rematch, `20.36 CU`; **`53.97 CU` cumulative**, **`2,446.03 CU` remaining**, **`0` active sessions**) evaluated candidate models on the locked **`probe_pack_v2`** suite (7 real C tasks with anti-memorization AST perturbations + LLVM-18 4-pass obfuscation verified under our air-gapped Docker verifier). Full benchmark tables, 4K vs. 64K–128K before/after ablations, and the `2,446.03 CU` Phase-3 RL roadmap are published in **[`docs/probe_results.md`](docs/probe_results.md)**.

| Role | Live-Verified Winner | Tier & Rate | Headline Empirical Metrics (Wave 1 + Wave 2 Full-Context Rematch) |
| :--- | :--- | :---: | :--- |
| **Flagship Red RL (Day-1 GSPO)** | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** | `G4 96 GB` (`12.35/hr`) & `L4 24 GB` W4A16 (`2.73/hr`) | **`128K` BF16**: `57.14%` static compile (`0%` trunc), `18`-turn counterexample loop (`4/4` local diff, **`14.74×` `.text` compression**, `34/44` hidden vecs), **75%** Blue L2 pass (`+0.483`), `377.5 tok/s`; **`32K` L4 W4A16**: **245 turns / 14 concurrent agents (`0` crashes)**, **130 tool calls**, **5 autonomous `compact_context` saves (`-41,056` tok / `-82.5%`)** in **`0.94 CU`**! |
| **Blue L2 Winner & Red Co-Flagship** | **`Qwen/Qwen3.6-35B-A3B`** | `G4 96 GB` (`12.35 CU/hr`) | **`64K` BF16 Workstation Rematch**: compile jumped **`0.00% -> 42.86% (6/14)`**, **`6.29×` mean `.text` compression** (`10.99×` `miniz_adler32`, `8.64×` `siphash_2_4`), `62` tool calls, `7` grace auto-submits, **`474.7 tok/s` agentic / `688.4 tok/s` static**, **#1 Blue L2 (`75%` pass, `+0.562` rew)** |
| **Compact L4 / Dual-Packing Winner** | **`Qwen/Qwen3-14B`** *(FP8 on L4 / BF16 2-Engine G4)* | `L4 24 GB` (`2.73/hr`) / `G4` Dual | **35.71%** static compile on L4 FP8; **`21.43%` agentic compile (`42` tool calls)** at **`64K` BF16** while co-packed with `R1-8B` (**2 engines, 28 concurrent agents on ONE `G4`**, `88.8%` VRAM, **`557.9 tok/s` combined**) |
| **Ultra-Fast L4 Edge Student** | **`Qwen/Qwen3.5-4B`** *(`enable_thinking=False`)* | `L4 24 GB` (`2.73 CU/hr`) | **`239.0 tok/s`**, **`17.61×` KV concurrency**, direct ablation cut truncation `100% -> 28.57%` & lifted compile `0% -> 14.29%` |

**Key Empirical Takeaways** (see [`docs/probe_results.md`](docs/probe_results.md) for full tables & Phase-3 plan):
- **Opening `64K–128K` context + right-sized per-turn `max_tokens` (`10K–16K`) + real workstation tools completely eliminated the 4K `<think>` truncation cliff**: `Qwen3.6-35B-A3B` leaped from `0.00% -> 42.86%` compile (`6.29×` `.text` compression), while unconstrained `max_tokens=28672` on `DeepSeek-R1-0528-Qwen3-8B` proved that uncapped single-turn thinking monologues starve multi-turn tool calls (`244.5K` `<think>` tokens across `0.21` turns/ep).
- **Single-GPU Multi-Instance Packing (`instances_per_gpu: 2`) works cleanly in production**: ONE 96 GB `G4` simultaneously served two isolated 64K BF16 `vllm serve` engines (`R1-8B` + `Qwen3-14B`, `86.9 / 97.9 GiB` = `88.78%` VRAM) driving **28 concurrent async RE agents** at **`557.86 tok/s`** peak generation throughput.
- **Autonomous `compact_context` + Grace-Period Auto-Submit work autonomously on real models**: `Qwen3-Coder-30B-A3B-Instruct` invoked `compact_context` 6 times across live runs (compressing trajectories by **`82.5%`**, e.g. `11,427 -> 1,665` tokens, saving `54,911` cumulative tokens with `0` context overflows), while `BestDraftTracker` grace finalization preserved verified `draft.c` builds at wall-clock expiry.
- **MoE W4A16 beats Dense 27B Hybrid on 24 GB `L4`**: `Qwen3-Coder-30B-A3B-Instruct` Marlin W4A16 (`15.6 GiB`, 4 KV heads) ran 14 concurrent `32K`-ctx agents (`245` turns) on a single `2.73 CU/hr` `L4`, whereas dense `Qwen3.8-27B-AWQ-INT4` (`18.4 GiB` + 48 Gated DeltaNet layers requiring vLLM `832`-token unified Mamba+KV pages) requires `G4` 96 GB for 14-stream 32K–64K serving.
- **Single-shot decompilers (`AutoDecompiler-*`) collapsed** (`AutoDecompiler-6.7B-e2e`: `7.14%` compile / `SIGSEGV`; `AutoDecompiler-30B-e2e`: 4× vLLM CUDA OOM on G4), and **Blue Level-2 LLVM-18 pass pipelines work on Day 1** (`100%` parse, `75%` SLA pass, `+0.483..+0.562` reward).

---

## Documentation & License

- **[Empirical Model Selection Report & Phase-3 RL Roadmap (Live Colab Pro+ Sweep)](docs/probe_results.md)**
- [Architecture: Real RE Workstation, Time Budgets, Context Compaction, MoE GSPO & `ARCH_MOD_REGISTRY`](docs/architecture.md)
- [RE Agents, LLVM-18 Obfuscation Toolchains & Offline Sandbox Research](docs/research/re_agent_and_toolchains.md)
- [Large-Scale RL, Colab Pro+ `G4` & MoE GSPO Economics](docs/research/large_scale_rl_economics.md)
- [Live-Verified 12B–36B Dense & 16B–57B MoE Survey (Dec 2026)](docs/research/large_models_2026.md)
- [RE-Specialized vs. Agentic Coding Models Audit](docs/research/re_and_agentic_models.md)
- [Compact 2B–9B Baseline Survey](docs/model_survey.md)
- Licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 JDK8u341).
