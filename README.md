# `obf-re-rl`

**Portable RL Self-Play for Binary Obfuscation (Level-1 C & Level-2 LLVM-18 Pass Pipelines) ↔ Multi-Turn Tool-Augmented & Static Reverse Engineering on Real Open-Source C Projects.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
**Repository**: <https://github.com/JDK8u341/obf-re-rl>

`obf-re-rl` strictly separates **local deterministic binary verification & offline RE tool execution** from **cloud GPU inference and customizable RL post-training**:
- **Local Air-Gapped Docker (`docker/Dockerfile.verifier`)** owns the pre-baked real open-source C corpus (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`), anti-memorization AST/token perturbation, **Blue Level-2 LLVM-18 New-Pass-Manager obfuscation plugins** (`mba_sub`, `const_enc`, `bcf`, `cff` hooked at `OptimizerLastEP` to survive `clang -O2`), **Red's offline RE tool sandbox** (`radare2`, optional `r2ghidra`, `capstone`, `unicorn`, `z3-solver` over read-only stripped `libobf.so` + `abi.h` only), `seccomp-bpf`/`rlimit` differential `.so` verification (ASan/UBSan), anti-cheat & `.rodata`/bytecode-smuggling guards, and cognitive-economy reward scoring.
- **Cloud GPU (`src/obf_re_rl/cloud/`)** runs **only** model inference and RL post-training via the Google Colab Pro+ CLI (`T4`, `L4`, **`G4` 96 GB Blackwell**, `A100`, with isolated per-worker `--config` concurrency) or any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama) — supporting **MoE Split-LoRA GSPO** (sequence-level IS ratio, `eps_low=3e-4`/`eps_high=4e-4`, frozen routers), **512-token chunked `lm_head` log-probs**, and **strict `<tool_response>` token masking** in both policy gradient and KL loss.
- **Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY`)** lets you declaratively modify model architecture before RL/SFT via `ModelSpec.arch_mods` (including Step-0-identity **LLaMA-Pro block expansion**, **zero-initialized gated MoE shared domain expert adapters**, **domain special-token embedding resize**, and **YaRN/NTK RoPE context scaling**) with portable `arch_mods_manifest.json` serialization.
- **12 Typed Plugin Registries (`src/obf_re_rl/registry.py`)** let you plug in new compiler toolchains, LLVM passes, RE tools, sandboxes, anti-cheat rules, reward metrics, architecture mods, prompt strategies, and cloud/RL backends via YAML without modifying core loops.

---

## Repository Layout

```text
obf-re-rl/
├── LICENSE                         # Apache License 2.0 (Copyright 2026 JDK8u341)
├── pyproject.toml                  # Python >=3.12 package & [dev,verifier,cloud] extras
├── configs/                        # Right-sized GPU, model & concurrent probe YAML profiles
│   ├── default_t4.yaml             # Tesla T4 16GB (FP16/NF4/MXFP4, 1.32 CU/hr live-verified)
│   ├── default_l4.yaml             # NVIDIA L4 24GB (Qwen3-14B FP8 + Qwen3.5-4B no-think, 2.73 CU/hr live-verified)
│   ├── default_a100.yaml           # NVIDIA A100 40/80GB (BF16 fallback, 13.10 CU/hr 80GB live-verified)
│   ├── default_g4.yaml             # Colab Pro+ G4 96GB Blackwell (Qwen3-Coder-30B-A3B + Qwen3.6-35B-A3B, 12.35 CU/hr live-verified)
│   └── probe_sweep_2026.yaml       # <15 CU 4-way concurrent Static + Agentic RE probe matrix
├── docker/
│   ├── Dockerfile.verifier         # Portable Ubuntu 24.04 offline verifier + LLVM-18 pass + RE tools
│   ├── docker-compose.yml          # Local HTTP verifier & air-gapped runner configs
│   └── entrypoint.sh
├── docs/
│   ├── probe_results.md            # Live Colab Pro+ empirical model selection report & Phase-3 RL roadmap
│   ├── architecture.md             # Full Phase-2 architecture, security, GSPO, ARCH_MOD_REGISTRY & roadmap
│   ├── model_survey.md             # Compact 2B–9B baseline survey (T4/L4)
│   └── research/                   # Dec 2026 deep research reports
│       ├── re_agent_and_toolchains.md    # Static vs Agentic RE, LLVM-18/xollvm, offline tool sandbox
│       ├── large_scale_rl_economics.md   # Colab G4 96GB, MoE Split-LoRA GSPO, 2,500 CU budget
│       ├── large_models_2026.md          # Live-verified 12B–36B Dense & 16B–57B MoE audit
│       └── re_and_agentic_models.md      # Decompiler specialists vs agentic coders
├── src/obf_re_rl/
│   ├── protocol.py                 # Strict Pydantic v2 schemas (extra="forbid") & HTTP API contracts
│   ├── registry.py                 # 12 typed PluginRegistry[T] extension points
│   ├── corpus/                     # Real C manifest, fetcher, slicer & composable AST perturber
│   ├── verifier/                   # Compiler, llvm_passes/ (LLVM-18 NPM plugin), red_tools.py, seccomp sandbox, scorer, FastAPI server
│   ├── cloud/                      # Colab G4/concurrent CLI, OpenAI-compat, mock backend, arch_mods/, remote GSPO/GRPO workers
│   └── orchestrator/               # Config loader, tool/model prompt strategies & static/agentic workflows
└── tests/                          # Protocol, offline Docker E2E, agentic toolchain, arch_mods & 0-CU cloud tests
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

The verifier image pre-bakes 7 real C tasks across 5 pinned permissive-licensed open-source C libraries (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`), compiles the Apache-2.0 **LLVM-18 NPM obfuscation plugin** (`libObfPass.so`: `mba_sub`, `const_enc`, `bcf`, `cff`), and bundles the native/Python **offline Red RE tool stack** (`radare2`, `r2pipe`, `capstone`, `unicorn`, `z3-solver`, plus optional `r2ghidra` — zero JVM, zero `ptrace`) so everything runs **100% offline** as non-root `uid 10001` with read-only rootfs, `cap_drop: [ALL]`, and `no-new-privileges`.

### Build & Offline Selftest (`--network none`)

```bash
docker build -f docker/Dockerfile.verifier -t obf-re-rl-verifier:latest .

# Strictly air-gapped selftest (tests corpus, Level-1/Level-2 LLVM passes, Red tool sandbox & anti-cheat)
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
- `POST /v1/verify/deobfuscation` — verify Red recovered C against hidden perturbed `liborig.so`, score compression & cognitive-economy reward, and compute coupled Blue reward
- `POST /v1/score/episode` — compute coupled Blue↔Red adversarial rewards
- `POST /v1/session/red/start` — create an ephemeral, isolated offline Red tool sandbox exposing **only** stripped `libobf.so` + `abi.h`
- `POST /v1/session/red/tool` — execute one bounded RE tool call (`inspect_binary`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c`) with step/probe budgets & cost telemetry
- `POST /v1/session/red/submit` — tear down the ephemeral session and grade `recovered_c_code` authoritatively against hidden perturbed `liborig.so`

---

## 3. 0-CU Offline End-to-End Dry Runs (Static & Multi-Turn Agentic)

Exercise the full orchestrator against the real local Docker verifier (including Level-2 LLVM-18 passes and real `r2`/`capstone`/`z3`/`unicorn` Red tool calls) at **0 Colab CU** using the deterministic mock backend:

```bash
# Static v1 self-play dry run (0 CU)
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_l4.yaml \
  --backend mock \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --tasks-per-step 2 --group-size 2 --no-train

# Multi-turn Agentic RE + Level-2 LLVM-18 pass self-play dry run (0 CU)
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_g4.yaml \
  --set workflow=agentic_self_play \
  --backend mock \
  --mock-strategy agentic \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --tasks-per-step 2 --group-size 2 --no-train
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
  max_model_len: 16384
  arch_mods:
    - name: special_tokens_resize        # Adds RE/tool/pass tokens with mean-embedding init
      params: { train_new_embeddings: true }
    - name: moe_shared_expert_adapter    # Zero-init gated residual shared domain expert + freeze_routers
      params: { intermediate_size: 512, freeze_routers: true }
    - name: identity_block_expansion     # LLaMA-Pro zero-init residual decoder layer insertion
      enabled: false
      params: { layer_indices: [11, 23, 35, 47] }
    - name: rope_yarn_scale              # YaRN / dynamic NTK extended context for long disasm/tool traces
      enabled: false
      params: { factor: 2.0, original_max_position_embeddings: 8192 }
```

---

## 5. Cloud Inference, Colab Pro+ `G4` (96 GB) & MoE GSPO

### Free Read-Only Pre-Flight Checks (0 CU)

```bash
colab usage
colab sessions
obf-re-rl check-config --config configs/default_g4.yaml --check-colab-usage
```

### GPU Right-Sizing Guide (Live-Verified Dec 2026 Colab Pro+)

| Tier | Config | Live Rate | Precision / Training Stack | Best For |
| :--- | :--- | :---: | :--- | :--- |
| **T4 (16 GB)** | `configs/default_t4.yaml` | **`1.32 CU/hr`** | FP16 / NF4 / MXFP4 (**no BF16/FP8**) | Legacy fallback only — `transformers` NF4 timed out @1200s; use L4 vLLM instead |
| **L4 (24 GB)** ★ | `configs/default_l4.yaml` | **`2.73 CU/hr`** | **Native BF16 + FP8** / 4-bit QLoRA | **Compact & Distillation Tier** (~903 h / 2,466 CU): **`Qwen/Qwen3-14B`** FP8 (`35.7%` compile) & **`Qwen/Qwen3.5-4B`** BF16 no-think (`239.0 tok/s`, `17.6×` KV concurrency @ 12K) |
| **A100-80GB** | `configs/default_a100.yaml` | **`13.10 CU/hr`** | **Native BF16** (no native FP8) | Automatic fallback (`fallback_gpu_tier: A100_80GB`); costs `+0.75 CU/hr` more than G4 for `16 GB` less VRAM |
| **G4 (96 GB Blackwell)** ★★ | `configs/default_g4.yaml` | **`12.35 CU/hr`** | **Native BF16 + FP8**, Unsloth **Split-LoRA GSPO** (`eps_low=3e-4, eps_high=4e-4`, frozen routers, `kv_cache_dtype=auto`, `max_num_seqs=32`, 512-tok chunked masked `lm_head`) | **Primary Flagship RL Tier (+16 GB & cheaper than A100-80GB)**: **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (Day-1 Red GSPO winner, `377.5 tok/s`) & **`Qwen/Qwen3.6-35B-A3B`** (Blue L2 winner & co-flagship, `688.4 tok/s`) |

### Running Cloud Probes or OpenAI-Compatible Endpoints

```bash
# Any local/remote OpenAI-compatible server (vLLM / SGLang / Ollama)
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_g4.yaml \
  --set workflow=agentic_self_play \
  --backend openai_compat \
  --set openai_compat.base_url=http://127.0.0.1:8000/v1 \
  --red-model Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 --no-train
```

> **Colab Concurrency Safety**: Live Pro+ concurrency cap is **3 active GPU sessions** (`G4 + 2×L4 = 17.81 CU/hr`). `colab_backend.py` isolates each worker via `--config /tmp/colab_worker_<id>.json`, enforces global `max_total_cu` guardrails, supports automatic `G4 -> A100_80GB` fallback, and guarantees `colab stop` teardown in `finally` blocks.

---

## 6. Empirical Model Selection Results (Live Colab Pro+ Sweep)

A completed 4-tier live Colab Pro+ sweep (**`33.61 / 40.00 CU` spent**, **`2,466.39 CU` remaining**, `0` leaked sessions) evaluated 14 models on the locked **`probe_pack_v2`** suite (7 real C tasks with anti-memorization AST perturbations + LLVM-18 4-pass obfuscation verified under our air-gapped Docker verifier). Full benchmark tables, raw trace audits, and the `2,466.39 CU` Phase-3 RL roadmap are published in **[`docs/probe_results.md`](docs/probe_results.md)**.

| Role | Live-Verified Winner | Tier & Rate | Headline Metrics |
| :--- | :--- | :---: | :--- |
| **Flagship Red RL (Day-1 GSPO)** | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** | `G4 96 GB` (`12.35 CU/hr`) | **57.14%** static compile (`0%` trunc), real RL variance (`grp_std=0.0097`, `28.6%` non-zero), **89.47%** tool parse (`17` sandbox calls), **75%** Blue L2 pass (`+0.483`), `377.5 tok/s` |
| **Blue L2 Winner & Red Co-Flagship** | **`Qwen/Qwen3.6-35B-A3B`** | `G4 96 GB` (`12.35 CU/hr`) | **`688.4 tok/s`** (`1.82×` faster), **#1 Blue L2 (`75%` pass, `+0.562` rew, `8.12x`)**, `10` agentic tool calls (`max_num_seqs=32`); unlocks Red RL with two-stage `<think>` budget-forcing |
| **Compact L4 Capability Winner** | **`Qwen/Qwen3-14B`** *(vLLM FP8)* | `L4 24 GB` (`2.73 CU/hr`) | **35.71%** static compile (#1 on L4), `28.57%` trunc, real RL variance (`grp_std=0.0016`), `20.5 GB` peak VRAM @ `12,288` ctx |
| **Ultra-Fast L4 Edge Student** | **`Qwen/Qwen3.5-4B`** *(`enable_thinking=False`)* | `L4 24 GB` (`2.73 CU/hr`) | **`239.0 tok/s`**, **`17.61×` KV concurrency** (`216K` KV tokens @ `12,288` ctx), direct ablation cut truncation `100% -> 28.57%` & lifted compile `0% -> 14.29%` |

**Key Empirical Takeaways** (see [`docs/probe_results.md`](docs/probe_results.md) for raw traces & Phase-3 plan):
- **Unconstrained `<think>` exhausts token budgets (`100%` truncation)** on `Qwen3.6-35B-A3B`, `Qwen3.8-27B` (which correctly deduced Adler-32/SipHash mid-thought before cutoff), `DeepSeek-R1-0528-Qwen3-8B`, and `Qwen3-4B-Thinking-2507`; use non-thinking `Qwen3-Coder-30B-A3B-Instruct`, `thinking_mode: none` (`enable_thinking=False`), or two-stage `<think>` budget-forcing.
- **Blue Level-2 LLVM-18 pass pipelines work on Day 1** (`100%` JSON parse, `75%` SLA pass, `+0.483` to `+0.562` reward on both flagship MoEs).
- **Single-shot decompilers (`AutoDecompiler-*`) collapsed** (`AutoDecompiler-6.7B-e2e`: `7.14%` compile / `0%` pass / `SIGSEGV`; `AutoDecompiler-30B-e2e`: 4× vLLM CUDA OOM on G4), confirming agentic coder MoEs strictly dominate under real obfuscation.
- **Live GPU hardware fixes baked into defaults**: `max_num_seqs: 32` for hybrid Mamba/DeltaNet vLLM on G4/L4, `session_ttl_sec: 1800.0` for multi-turn batches, `kv_cache_dtype: auto` on `sm_120`, and verified `Gemma4ClippableLinear` / BnB `Params4bit` guardrails.

---

## Documentation & License

- **[Empirical Model Selection Report & Phase-3 RL Roadmap (Live Colab Pro+ Sweep)](docs/probe_results.md)**
- [Phase-2 Architecture, Tool Sandbox, MoE GSPO & `ARCH_MOD_REGISTRY`](docs/architecture.md)
- [RE Agents, LLVM-18 Obfuscation Toolchains & Offline Sandbox Research](docs/research/re_agent_and_toolchains.md)
- [Large-Scale RL, Colab Pro+ `G4` & MoE GSPO Economics](docs/research/large_scale_rl_economics.md)
- [Live-Verified 12B–36B Dense & 16B–57B MoE Survey (Dec 2026)](docs/research/large_models_2026.md)
- [RE-Specialized vs. Agentic Coding Models Audit](docs/research/re_and_agentic_models.md)
- [Compact 2B–9B Baseline Survey](docs/model_survey.md)
- Licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 JDK8u341).
