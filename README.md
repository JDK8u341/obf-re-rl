# `obf-re-rl`

**Portable RL Self-Play for Binary Obfuscation ↔ Static Reverse Engineering on Real Open-Source C Projects.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
**Repository**: <https://github.com/JDK8u341/obf-re-rl>

`obf-re-rl` strictly separates **local deterministic binary verification** from **cloud GPU inference/RL updates**:
- **Local Docker (`docker/Dockerfile.verifier`)** owns the pre-baked real open-source C corpus (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`), anti-memorization AST/token perturbation, `clang -O2` compilation & symbol stripping, `objdump` Intel disassembly, offline `seccomp-bpf`/`rlimit` differential `.so` verification (ASan/UBSan), anti-cheat screening, and reward/compression scoring.
- **Cloud GPU (`src/obf_re_rl/cloud/`)** runs **only** LLM inference and optional LoRA/GRPO updates via the Google Colab CLI (`T4`, `L4`, `A100`) or any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama).
- **First-Class Extensibility (`src/obf_re_rl/registry.py`)** lets you plug in new target architectures, compiler toolchains, sandboxes (e.g., QEMU/Unicorn/Z3), perturbation passes, anti-cheat rules, reward metrics, prompt strategies, and cloud/RL backends via YAML without modifying core loops.

---

## Repository Layout

```text
obf-re-rl/
├── LICENSE                         # Apache License 2.0 (Copyright 2026 JDK8u341)
├── pyproject.toml                  # Python >=3.12 package & [dev,verifier,cloud] extras
├── configs/                        # Right-sized GPU & model YAML profiles
│   ├── default_t4.yaml             # Tesla T4 16GB (FP16/4-bit only, ~1.9 CU/hr)
│   ├── default_l4.yaml             # NVIDIA L4 24GB (BF16 sweet spot, ~4.5 CU/hr)
│   └── default_a100.yaml           # NVIDIA A100 40/80GB (BF16 high-throughput)
├── docker/
│   ├── Dockerfile.verifier         # Portable Ubuntu 24.04 offline verifier image
│   ├── docker-compose.yml          # Local HTTP verifier & air-gapped runner configs
│   └── entrypoint.sh
├── docs/
│   ├── architecture.md             # Full architecture, security, plugin system & roadmap
│   └── model_survey.md             # Late-2026 2B-9B model survey & <10 CU probe plan
├── src/obf_re_rl/
│   ├── protocol.py                 # Shared Pydantic v2 schemas & HTTP API contracts
│   ├── registry.py                 # Typed PluginRegistry[T] & subsystem extension points
│   ├── corpus/                     # Real C manifest, fetcher, slicer & composable AST perturber
│   ├── verifier/                   # Pluggable clang toolchain, seccomp sandbox, diff harness, scorer, FastAPI server
│   ├── cloud/                      # Pluggable Colab CLI, OpenAI-compat, mock backends & remote GPU scripts
│   └── orchestrator/               # Config loader, pluggable prompt strategies & probe/self-play workflows
└── tests/                          # Protocol, offline Docker E2E, anti-cheat & 0-CU cloud tests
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

Inspect registered plugins and validate YAML/hardware guardrails (0 CU):

```bash
obf-re-rl list-plugins
obf-re-rl check-config --config configs/default_l4.yaml
pytest
```

---

## 2. Build & Run the Portable Local Docker Verifier

The verifier image pre-bakes 7 real C tasks across 5 pinned permissive-licensed open-source C libraries (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c` in `src/obf_re_rl/corpus/manifest.yaml`) during build so all verification runs **100% offline** as non-root `uid 10001` with read-only rootfs, `cap_drop: [ALL]`, and `no-new-privileges`.

### Build the Image

```bash
docker build -f docker/Dockerfile.verifier -t obf-re-rl-verifier:latest .
```

### Run Strictly Offline Selftest (Air-Gapped, `--network none`)

```bash
docker run --rm --network none obf-re-rl-verifier:latest selftest
# or via Docker Compose:
docker compose -f docker/docker-compose.yml --profile test run --rm verifier-selftest
```

### Start the Local Verifier Service via Docker Compose

Three portable run modes are provided in `docker/docker-compose.yml`:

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

Key Verifier HTTP endpoints (matching `obf_re_rl.protocol.VERIFIER_ENDPOINTS`):
- `GET /health` — verifier readiness, toolchain versions, loaded corpus count, active plugins
- `GET /v1/corpus/tasks` — list sliced real C targets (7 tasks / 5 repos)
- `POST /v1/corpus/sample` — sample a target and apply validated anti-memorization perturbation (cached server-side; set HTTP timeout >= 120s for cold first-call ASan validation)
- `POST /v1/verify/obfuscation` — compile/strip/disassemble/sandbox-test Blue C code (`clang -O2 -fPIC -shared -nostartfiles`)
- `POST /v1/verify/deobfuscation` — verify Red recovered C against perturbed `liborig.so`, score compression ratio, and compute coupled Blue reward
- `POST /v1/score/episode` — compute coupled Blue↔Red adversarial rewards

---

## 3. Local Offline Verification & 0-CU End-to-End Dry Run

Validate the entire orchestrator pipeline against the real local Docker verifier with **0 Colab Compute Units** using the deterministic mock backend:

```bash
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_l4.yaml \
  --backend mock \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 \
  --tasks-per-step 2 \
  --group-size 2 \
  --no-train
```

---

## 4. Cloud Inference & Colab CLI Integration

`obf-re-rl` uses the authenticated `colab` CLI (or any OpenAI-compatible HTTP endpoint) strictly for model inference and optional LoRA GRPO steps.

### Free Read-Only Pre-Flight Checks (0 CU)

```bash
colab usage
colab sessions
obf-re-rl check-config --config configs/default_l4.yaml --check-colab-usage
```

### Model Probing Mode (< 10 CU Plan — see `docs/model_survey.md`)

Swap any Hugging Face model or GPU tier via YAML (`configs/default_t4.yaml`, `configs/default_l4.yaml`, `configs/default_a100.yaml`):

```bash
# Example: Probe a 4B model cheaply on T4 (FP16/NF4) or 8B model on L4 (native BF16)
# NOTE: Running with --backend colab allocates a Colab GPU runtime and consumes CU!
python3 -m obf_re_rl.orchestrator.loop probe \
  --config configs/default_l4.yaml \
  --backend colab \
  --role red \
  --model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B \
  --verifier-url http://127.0.0.1:8787 \
  --num-tasks 10
```

### Any OpenAI-Compatible Endpoint (vLLM / SGLang / Ollama)

```bash
python3 -m obf_re_rl.orchestrator.loop self-play \
  --config configs/default_l4.yaml \
  --backend openai_compat \
  --set openai_compat.base_url=http://127.0.0.1:8000/v1 \
  --blue-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --red-model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B \
  --verifier-url http://127.0.0.1:8787 \
  --steps 1 \
  --no-train
```

### GPU Right-Sizing Guide

| Tier | Config | Precision | Best For |
| :--- | :--- | :--- | :--- |
| **T4 (16GB)** | `configs/default_t4.yaml` | FP16 / 4-bit NF4 only (**no BF16/FA2**) | Low-cost (~1.9 CU/hr) `<=4.5B` probing inference (`Qwen3-4B-Thinking-2507`, `Spark-X2.6-4B`, `Phi-4-mini-reasoning`); no GRPO |
| **L4 (24GB)** | `configs/default_l4.yaml` | **Native BF16 + FA2** / QLoRA | Recommended (~4.5 CU/hr) 4B–9B probing & Unsloth/TRL LoRA GRPO (`DeepSeek-R1-0528-Qwen3-8B`, `Qwen3.5-4B`/`9B`, `Seed-Coder-8B-Reasoning-bf16`, `gemma-4-E4B-it`) |
| **A100 (40/80GB)** | `configs/default_a100.yaml` | **Native BF16** | High-throughput parallel GRPO batches (`G >= 8`) or 12B–14B models (`gemma-4-12B-it`, `Qwen3-14B`) |

---

## 5. Git Remote & Publishing

This repository is configured with `origin` pointing to `https://github.com/JDK8u341/obf-re-rl.git` on branch `main`, with a `.gitignore` excluding compiled binaries, runtime artifacts, corpus caches, and credentials:

```bash
git status
git add .
git commit -m "Initial obf-re-rl release: offline Docker verifier, plugin registry, and cloud RL infra"
git push -u origin main
```

---

## Documentation & License

- [Architecture, Security & Extensibility Design](docs/architecture.md)
- [Model Survey & < 10 CU Probing Plan](docs/model_survey.md)
- Licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 JDK8u341).
