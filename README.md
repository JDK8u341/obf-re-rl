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
│   ├── default_t4.yaml             # Tesla T4 16GB (FP16/NF4/MXFP4, ~1.3–1.9 CU/hr)
│   ├── default_l4.yaml             # NVIDIA L4 24GB (BF16/FP8/QLoRA, ~1.9–4.5 CU/hr)
│   ├── default_a100.yaml           # NVIDIA A100 40/80GB (BF16 fallback & high-throughput)
│   ├── default_g4.yaml             # Colab Pro+ G4 96GB Blackwell (BF16/FP8 MoE Split-LoRA GSPO)
│   └── probe_sweep_2026.yaml       # <15 CU 4-way concurrent Static + Agentic RE probe matrix
├── docker/
│   ├── Dockerfile.verifier         # Portable Ubuntu 24.04 offline verifier + LLVM-18 pass + RE tools
│   ├── docker-compose.yml          # Local HTTP verifier & air-gapped runner configs
│   └── entrypoint.sh
├── docs/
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

### GPU Right-Sizing Guide (Late-2026 Colab Pro+)

| Tier | Config | Precision / Training Stack | Best For |
| :--- | :--- | :--- | :--- |
| **T4 (16 GB)** | `configs/default_t4.yaml` | FP16 / NF4 / MXFP4 (**no BF16/FP8**) | Ultra-cheap (~1.3–1.9 CU/hr) `<=4.5B` probes (`Qwen3-4B-Thinking-2507`, `Spark-X2.6-4B`) & `openai/gpt-oss-20b` MXFP4 inference; no GRPO |
| **L4 (24 GB)** | `configs/default_l4.yaml` | **Native BF16 + FP8** / 4-bit QLoRA / MXFP4 | Compact (~1.9–4.5 CU/hr) **4B–14B Dense** probing & QLoRA GRPO (`DeepSeek-R1-0528-Qwen3-8B`, `Qwen3.5-9B`, `Seed-Coder-8B-Reasoning-bf16`, `gemma-4-12B-it`, `Qwen3-14B-FP8`) + `gpt-oss-20b` 4-bit MoE RL |
| **A100 (40/80 GB)** | `configs/default_a100.yaml` | **Native BF16** (no native FP8) | Fallback GPU tier (`fallback_gpu_tier: A100`) and 14B–30B BF16 LoRA |
| **G4 (96 GB Blackwell)** ★ | `configs/default_g4.yaml` | **Native BF16 + FP8**, Unsloth **Split-LoRA GSPO** (`eps_low=3e-4, eps_high=4e-4`, frozen routers, BF16 KV cache, 512-tok chunked masked `lm_head`) | **Primary flagship tier (~10.5–12 CU/hr, +16 GB over A100/H100)**: 24B–36B Dense & Sparse MoE multi-turn agentic RE (`Qwen3-Coder-30B-A3B-Instruct`, `Qwen3.6-35B-A3B`, `gemma-4-26B-A4B-it`, `Qwen3.8-27B`, `gemma-4-31B-it`, `Devstral-Small-2507`, `Qwen4-35B-A3B-FP8` teacher) |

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

> **Colab Concurrency Safety**: When launching multi-tier probe sweeps (`configs/probe_sweep_2026.yaml`, `< 15 CU` budget cap), `colab_backend.py` isolates each worker via `--config /tmp/colab_worker_<id>.json`, enforces global `max_total_cu` guardrails, supports automatic `G4 -> A100` fallback, and guarantees `colab stop` teardown in `finally` blocks.

---

## Documentation & License

- [Phase-2 Architecture, Tool Sandbox, MoE GSPO & `ARCH_MOD_REGISTRY`](docs/architecture.md)
- [RE Agents, LLVM-18 Obfuscation Toolchains & Offline Sandbox Research](docs/research/re_agent_and_toolchains.md)
- [Large-Scale RL, Colab Pro+ `G4` & MoE GSPO Economics](docs/research/large_scale_rl_economics.md)
- [Live-Verified 12B–36B Dense & 16B–57B MoE Survey (Dec 2026)](docs/research/large_models_2026.md)
- [RE-Specialized vs. Agentic Coding Models Audit](docs/research/re_and_agentic_models.md)
- [Compact 2B–9B Baseline Survey](docs/model_survey.md)
- Licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 JDK8u341).
