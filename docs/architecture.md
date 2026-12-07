# `obf-re-rl` Architecture

> **Portable, model-agnostic Reinforcement Learning self-play framework for Binary Obfuscation ↔ Static Reverse Engineering on real open-source C projects.**
> **Repository**: <https://github.com/JDK8u341/obf-re-rl> · **License**: Apache-2.0

---

## 1. Design Principles & Strict Separation of Concerns

`obf-re-rl` enforces a hard architectural boundary between **local deterministic verification** and **cloud GPU model execution**:

1. **Cloud = Model Compute Only**: Only LLM inference (batch rollout generation, model probing) and optional GPU LoRA/GRPO policy updates run in the cloud — via Google Colab (`colab` CLI on T4/L4/A100) or any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama).
2. **Local Docker = Complete Verification & Corpus Environment**: Open-source C corpus caching, function slicing, AST/token semantic perturbation, `clang -O2` compilation, symbol stripping, `objdump` disassembly, offline `seccomp-bpf`/`rlimit` differential `.so` testing (with optional ASan/UBSan), anti-cheat screening, and reward calculation live strictly inside a portable, air-gapped Docker container (`docker/Dockerfile.verifier`).
3. **Model & GPU Agnosticism**: No lock-in to a single model family or expensive GPU tier. Any 1.5B–9B+ open-weight model can be swapped via YAML config and right-sized to T4 (16GB FP16/4-bit), L4 (24GB BF16), or A100 (40/80GB BF16).
4. **Zero Information Leakage**: Cloud workers never receive `liborig.so`, unperturbed original C source, or test harnesses during Red-team inference — only the stripped x86-64 Intel disassembly and standardized ABI header (`target_fn`).

### System Topology

```mermaid
flowchart LR
    subgraph LocalHost["Local Host / Portable Docker Environment (0 CU, Offline-Capable)"]
        direction TB
        Orch["Orchestrator Loop<br/>(obf_re_rl.orchestrator)"]
        subgraph DockerVerifier["Docker Verifier Container (network_mode: none / localhost HTTP)"]
            Corpus["Pre-Baked Real C Corpus<br/>(miniz, SipHash, cJSON, picohttpparser, tiny-AES-c)"]
            Perturb["Slicer + AST/Token<br/>Semantic Perturber"]
            Compile["clang -O2 + Strip<br/>+ objdump -d -M intel"]
            Sandbox["seccomp-bpf + rlimit<br/>Differential .so Harness<br/>(ASan / UBSan)"]
            Score["Anti-Cheat Gate +<br/>Reward & Compression Scorer"]
            API["Verifier HTTP API<br/>(/health, /v1/...)"]
            Corpus --> Perturb --> Compile --> Sandbox --> Score --> API
        end
        Orch <-->|"Pydantic v2 JSON<br/>(protocol.py)"| API
    end

    subgraph CloudGPU["Cloud GPU Layer (Colab T4 / L4 / A100 or OpenAI-Compat Endpoint)"]
        direction TB
        Infer["Batch Inference Worker<br/>(probe_model.py / serve_vllm.py)"]
        GRPO["GRPO LoRA Trainer<br/>(grpo_step.py + HoF Snapshots)"]
    end

    Orch -->|"Prompts JSONL / OpenAI HTTP<br/>(Blue C or Red Intel Disasm)"| Infer
    Infer -->|"Completions JSONL + VRAM/Latency Telemetry"| Orch
    Orch -->|"Locally-Scored RolloutBatch JSONL"| GRPO
    GRPO -->|"Updated LoRA Checkpoints + TrainStepResult"| Orch
```

### Trust & Data Boundary Matrix

| Artifact / Operation | Local Docker Verifier | Local Orchestrator | Cloud GPU Worker |
| :--- | :---: | :---: | :---: |
| Pre-baked upstream C repos & `manifest.yaml` | Owns & reads offline | Metadata only | **Never sent** |
| Perturbed ground-truth C & `liborig.so` | Compiles & isolates | Reference only (Blue prompt receives perturbed C) | Blue sees perturbed C; **Red never sees it** |
| Untrusted candidate C compilation (`clang -O2`) | Runs isolated | Dispatches | **Never runs** |
| Untrusted `.so` execution (`seccomp`/`rlimit`) | Runs isolated (pipe IPC) | Receives `VerificationResult` | **Never runs** |
| Stripped Intel x86-64 disassembly (`objdump`) | Produces | Forwards to Red prompt | Red reads disassembly |
| `RewardBreakdown` & SLA / anti-cheat scoring | Computes authoritatively | Aggregates into `RolloutBatch` | Consumes scalar rewards only |
| LLM weights, KV cache, LoRA GRPO gradients | Never touches | Configures via `ModelSpec` | **Runs exclusively here** |

---

## 2. Shared Protocol Contracts (`src/obf_re_rl/protocol.py`)

All cross-boundary messages use strict Pydantic v2 models (`ProtocolModel` with `extra="forbid"`) defined in [`src/obf_re_rl/protocol.py`](../src/obf_re_rl/protocol.py) and re-exported from [`src/obf_re_rl/__init__.py`](../src/obf_re_rl/__init__.py):

### Core Domain Schemas
- **Corpus & Perturbation**: `TargetFunctionSpec` (with `.ground_truth_c_code` helper), `PerturbationSpec`, `PerturbationEdit`, `TestVector`, `StaticMetrics`, `AntiCheatReport`.
- **Agent Submissions & Grading**: `ObfuscationSubmission` (Blue), `DeobfuscationSubmission` (Red), `VerificationResult`, `RewardBreakdown`.
- **Hardware & Cloud Inference**: `HardwareProfile` (includes a Pydantic validator rejecting native `bfloat16` on NVIDIA T4 Turing GPUs), `ModelSpec` (supports `dense`, `moe`, and `hybrid` architectures plus `thinking_mode` / `thinking_budget_tokens`), `InferenceRequest`, `InferenceResponse`.
- **RL Training & Logging**: `RolloutSample`, `RolloutBatch`, `TrainStepResult`, `EpisodeRecord`.

### Local Docker Verifier HTTP API (`VERIFIER_ENDPOINTS`)

| Method | Endpoint | Request Model | Response Model | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `HealthResponse` | Liveness, offline mode status, `clang`/`objdump` versions, loaded corpus count |
| `GET` | `/v1/corpus/tasks` | — | `ListTasksResponse` | Enumerate available sliced open-source C targets (`TaskSummary`) |
| `POST` | `/v1/corpus/sample` | `SampleTaskRequest` | `SampleTaskResponse` | Sample a target function and optionally apply seeded semantic perturbation |
| `POST` | `/v1/verify/obfuscation` | `VerifyObfuscationRequest` | `VerifyObfuscationResponse` | Verify Blue candidate C, compile/strip/disassemble, return `VerificationResult` + solo `RewardBreakdown` |
| `POST` | `/v1/verify/deobfuscation` | `VerifyDeobfuscationRequest` | `VerifyDeobfuscationResponse` | Verify Red candidate C against perturbed `liborig.so`, compute compression ratio + coupled Blue/Red rewards |
| `POST` | `/v1/score/episode` | `ScoreEpisodeRequest` | `ScoreEpisodeResponse` | Compute coupled adversarial `(blue_reward, red_reward)` from verification results |

---

## 3. Portable Docker Verifier & Air-Gapped Execution

The verification stack is packaged as a self-contained Ubuntu 24.04 container (`docker/Dockerfile.verifier` + `docker/docker-compose.yml` + `docker/entrypoint.sh`):

- **Toolchain & Hardening**: `clang`, `lld`, `binutils` (`objdump`, `strip`, `nm`), `libseccomp`, Python 3.12, and `obf-re-rl[verifier]`. Runs strictly as non-root `uid 10001` with `read_only: true` rootfs, `cap_drop: [ALL]`, `no-new-privileges:true`, `pids_limit: 512`, and an isolated `/tmp` `tmpfs` (`nosuid`) for compiling/running ephemeral `.so` artifacts.
- **Build-Time Corpus Baking**: `fetch_corpus.py` verifies SHA-256 checksums for all 5 pinned repos (7 sliced tasks) from `src/obf_re_rl/corpus/manifest.yaml` and runs the offline verifier selftest at image build time. Runtime requires **zero internet access**.
- **Three Runtime Modes**:
  1. **Localhost HTTP Service Mode** (`docker compose up verifier`): Exposes FastAPI/Uvicorn strictly on `127.0.0.1:8787` (with optional `OBF_RE_RL_TOKEN` / `X-Verifier-Token` shared-secret auth) while keeping all untrusted `.so` test runs inside `seccomp-bpf` + `rlimit` subprocesses.
  2. **Air-Gapped Unix Socket Mode** (`docker compose --profile airgap up verifier-airgap`): Runs with `network_mode: none` (no network namespace at all) and serves the exact same HTTP API over a bind-mounted Unix Domain Socket (`--uds /run/verifier/verifier.sock`, consumed by `httpx.HTTPTransport(uds=...)`).
  3. **Air-Gapped One-Shot Job / Selftest Mode** (`--profile job` / `--profile test`, `network_mode: none`): Processes JSONL batches (`{"endpoint": "<VERIFIER_ENDPOINTS key>", "payload": {...}}`) or runs the full offline adversarial selftest with zero sockets.
- **Unprivileged Portability**: The non-root user and `seccomp-bpf` + `rlimit` sandbox do not require `--privileged` or nested user namespaces, so the exact same image runs unchanged on Docker Desktop, Linux workstations, CI runners, and cloud VMs.

---

## 4. Real Open-Source C Corpus & Anti-Memorization Design

Synthetic toy functions (e.g. `add(a, b)`) fail to teach realistic reverse engineering, whereas raw unperturbed functions from GitHub suffer from **pre-training memorization**: an LLM recognizes `XXH32_avalanche` or `LZ4` constants from disassembly and recites memorized source without actually analyzing the obfuscated control flow.

### Mitigation Pipeline
1. **Curated Real C Corpus (`src/obf_re_rl/corpus/manifest.yaml`)**: 7 self-contained tasks across 5 small, permissive-licensed, zero-dependency C libraries pinned by exact commit and SHA-256 checksum: `miniz` (MIT), `SipHash` (CC0-1.0), `cJSON` (MIT), `picohttpparser` (MIT), and `tiny-AES-c` (Unlicense).
2. **Self-Contained Function Slicing (`slicer.py`)**: Extracts 20–120 line self-contained functions with clean C ABI headers, standardized exported symbol `target_fn`, and structured unit/edge/fuzz test harnesses.
3. **Seeded Semantic Perturbation (`perturb.py`)**: Before each episode, the verifier applies deterministic, seeded AST/token perturbations (`PerturbationSpec`) to magic constants, prime multipliers, bit-shift widths, loop thresholds, or operator/struct parameters, validating the perturbed build (including ASan/UBSan) and caching server-side to produce `perturbed_c_code`.
4. **Perturbed Ground Truth (`liborig.so`)**: `liborig.so` is compiled from `perturbed_c_code`. Unmodified upstream GitHub code **fails** differential verification against `liborig.so`, guaranteeing that both Blue (obfuscation) and Red (deobfuscation) must preserve the exact episode-specific semantics rather than reciting memorized code.

---

## 5. Anti-Cheating, Sandbox Isolation & Reward Mechanics

RL policies aggressively exploit any loophole in reward functions. `obf-re-rl` closes common reward-hacking vectors in layers:

### 5.1 Static Anti-Cheat Gate (`scoring.py`)
Before compilation, candidate C code is screened and rejected (`failure_category="anti_cheat"`, reward `-2.0`) for:
- Inline assembly (`asm`, `__asm`, `__asm__`) that bypasses C-level analysis or smuggles raw syscalls.
- `#pragma` directives and attribute smuggling (`constructor`, `destructor`, `alias`, `section`, `optnone`).
- `#include` path traversal, macro-include tricks, or headers outside the strict allowlist (`stdint`, `stddef`, `stdbool`, `limits`, `string`, `stdlib`, `ctype`, `assert`, `inttypes`, `stdalign`, `stdarg`, `math`, and auto-provided `"abi.h"`).
- Forbidden dynamic/process/IO/memory symbols (`dlopen`, `dlsym`, `system`, `popen`, `exec*`, `fork`, `vfork`, `clone`, `socket`, `connect`, `open`, `fopen`, `mmap`, `syscall`).
- Compiler flag injection: only an explicit safe subset (`-fwrapv`, `-fno-strict-aliasing`, `-fno-builtin`, `-fno-inline`, `-fno-unroll-loops`, `-fno-vectorize`, `-fno-slp-vectorize`) is accepted on top of mandatory `clang -O2 -fPIC -shared -nostartfiles`.

### 5.2 Compilation, Stripping & Sanitization (`compiler.py`)
- Compiles candidate C with `clang -O2 -fPIC -shared -nostartfiles` and strips all non-ABI symbols so only `target_fn` is exported.
- Extracts deterministic labelled Intel-syntax x86-64 disassembly (`objdump -d -M intel`, `target_fn:` / `.L1:`) and measures `StaticMetrics`: `.text` byte size, instruction count, basic block count, source lines, token count, and cyclomatic complexity.
- Builds and runs an **ASan/UBSan** instrumented shared object to catch undefined behavior, out-of-bounds accesses, and memory corruption that might accidentally pass a subset of inputs.

### 5.3 Offline `seccomp-bpf` + `rlimit` Differential Sandbox (`sandbox.py` & `diff_harness.py`)
- Untrusted `libobf.so` / `libred.so` runs in a dedicated child worker process with:
  - Strict `RLIMIT_CPU` (defeats `while (1) {}`), `RLIMIT_AS` (defeats OOM `malloc` bombs), `RLIMIT_NPROC=0` (defeats fork bombs), and `RLIMIT_FSIZE=0` (blocks disk writes).
  - `seccomp-bpf` syscall filter blocking networking (`socket`, `connect`, etc.), process execution (`execve`), and host file opening (`open`/`openat` after `.so` load).
  - Wall-clock watchdog kill from the parent process.
  - Pipe-only IPC: `liborig.so` and `candidate.so` run in separate isolated invocations; the candidate binary never sees `liborig.so`, ground-truth source, or test answers in memory or on disk.
- Differential testing compares outputs across visible test vectors plus **hidden fuzz vectors seeded from the submission hash** so candidates cannot overfit to fixed inputs.

### 5.4 Self-Play Reward Decomposition (`RewardBreakdown`)

```mermaid
sequenceDiagram
    participant Orch as Local Orchestrator
    participant Blue as Cloud Blue Model
    participant Ver as Local Docker Verifier
    participant Red as Cloud Red Model

    Orch->>Ver: POST /v1/corpus/sample (seed -> perturbed liborig.so)
    Ver-->>Orch: TargetFunctionSpec (perturbed C + ABI)
    Orch->>Blue: Prompt: obfuscate perturbed C under -O2
    Blue-->>Orch: ObfuscationSubmission (candidate C)
    Orch->>Ver: POST /v1/verify/obfuscation
    Ver-->>Orch: VerificationResult (passed, Intel disasm, metrics) + solo Blue reward
    alt Blue passes hard SLA
        Orch->>Red: Prompt: recover clean C from stripped Intel disasm + ABI only
        Red-->>Orch: DeobfuscationSubmission (recovered C)
        Orch->>Ver: POST /v1/verify/deobfuscation
        Ver-->>Orch: VerificationResult (compression_ratio) + Red reward + coupled Blue reward
    end
```

- **Hard SLA Gate**: Any anti-cheat failure (`-2.0`), compile/crash/sanitizer/mismatch failure (`-1.0`, with partial pass shaping `+0.5 * pass_frac` on mismatches), budget violation (`-0.5`), or collapse (`-0.3`) sets `sla_passed=False`.
- **Blue (Obfuscator) Shaping**:
  - **Anti-`-O2`-collapse floor**: Compiled `.text` expansion must satisfy `size_ratio >= min_obf_expansion_ratio` (default `1.25`, else `collapse_detected`, `-0.3`).
  - **Overhead budget cap**: Must stay within `max_size_ratio` (default `8.0x` `.text` bytes) and `max_runtime_ratio` (default `10.0x`), else `budget_exceeded` (`-0.5`).
  - **Solo & coupled reward**: Passing solo reward `0.2 + 0.8 * strength - rt_penalty`; coupled adversarial self-play reward once Red runs: `0.4 * solo + 0.6 * (1 - red_recovery)`.
- **Red (Deobfuscator) Shaping**:
  - **Functional equivalence**: Must pass 100% of visible + hidden differential tests against the **perturbed** `liborig.so` and remain ASan/UBSan clean.
  - **Compression ratio gate & bonus**: Must compress Blue's obfuscated `.text` (`obf.text_bytes / red.text_bytes >= 1.10x`, else `budget_exceeded`, `-0.25`), rewarding clean high-level C recovery (~`1.0`) over lazy 1:1 register-to-variable transliteration.

---

## 6. Cloud Inference, Model Flexibility & GPU Tiering

See [`docs/model_survey.md`](model_survey.md) for the live-verified late-2026 model audit (51+ HF repos verified via API/config/chat templates) and the **6.45 CU** (`< 10 CU` cap) 2-wave probing shortlist.

### Backend Abstraction (`src/obf_re_rl/cloud/`)
- `InferenceBackend` & `RLTrainerBackend` ABCs (`base.py`): Uniformly accept `InferenceRequest` / `RolloutBatch` and return `InferenceResponse` / `TrainStepResult`.
- `colab_backend.py`: Wraps the `colab` CLI (e.g. `~/.local/bin/colab`) with:
  - Pre-flight CU balance check (`colab usage`) and hard `max_cu_budget` / `min_balance_cu` guards.
  - Ephemeral execution (`colab run --gpu <T4|L4|A100>`) for batch probing (`probe_model.py`) and decoupled GRPO updates (`grpo_step.py`).
  - Persistent session mode (`colab new` / `upload` / `exec` / `download`) for multi-step vLLM serving (`serve_vllm.py`) wrapped in guaranteed `try...finally: colab stop` teardown so GPUs are never left idling.
- `openai_compat.py`: Connects to any local or remote OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama, cloud inference APIs) with zero code changes.
- `mock_backend.py`: Deterministic 0-CU backend (`mock` inference + `mock` trainer) for full local CI and E2E testing against the real Docker verifier.

### Right-Sized Colab GPU Tiering (2,500 CU Budget Protection)

| Hardware Profile | Config File | GPU & VRAM | Precision / Quantization | Approx. CU/hr | Primary Role & Verified Candidate Models |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `colab_t4_16gb` | `configs/default_t4.yaml` | Tesla T4 (16GB, Turing `sm_75`, 300 GB/s) | **FP16 / 4-bit NF4 only** (NO native BF16 or FlashAttention-2 — enforced by `HardwareProfile`) | ~1.9 CU/hr | Ultra-cheap (~2.3x tok/CU vs L4) **probing inference only** for <=4.5B models (`Qwen/Qwen3-4B-Thinking-2507`, `XHToken/Spark-X2.6-4B` with `trust_remote_code: true`, `microsoft/Phi-4-mini-reasoning`); **avoid GRPO on T4** due to FP16 overflow risk |
| `colab_l4_24gb` | `configs/default_l4.yaml` | NVIDIA L4 (24GB, Ada `sm_89`, 300 GB/s) | **Native BF16 + FA2** / 4-bit QLoRA | ~4.5 CU/hr | **Primary sweet spot**: 4B–9B probing & stable Unsloth/PEFT/TRL LoRA GRPO (`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` QLoRA, `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16`, `Qwen/Qwen2.5-Coder-7B-Instruct`, `google/gemma-4-E4B-it` ungated Apache-2.0; plus raw-asm Red baselines `AutoDecompiler/AutoDecompiler-6.7B-e2e` and `LLM4Binary/llm4decompile-6.7b-v1.6` — note `llm4decompile-*-v2` targets Ghidra pseudo-C, not raw `objdump` asm) |
| `colab_a100_40gb` / `80gb` | `configs/default_a100.yaml` | NVIDIA A100 (40/80GB, Ampere `sm_80`) | **Native BF16**, high batch throughput | ~12–15 CU/hr | Reserved for 12B–14B stretch models (`google/gemma-4-12B-it` ungated Apache-2.0, `Qwen/Qwen3-14B`), full-BF16 LoRA on `Qwen/Qwen3.5-9B`, or large parallel GRPO groups (`G >= 8`) |

### Decoupled Self-Play GRPO Loop
1. **Rollout Generation (Cloud GPU)**: Sample `G` completions per task (`n=G`) for Blue (or Red) in a single batched JSONL/HTTP inference call.
2. **Authoritative Verification (Local Docker, 0 CU)**: Compile, sandbox-test, and score all `G` candidates locally; group-normalize rewards into GRPO advantages.
3. **Policy Update (Cloud GPU)**: Upload only the compact scored `RolloutBatch` JSONL to `grpo_step.py` (Unsloth/PEFT/TRL LoRA with KL anchor `kl_coef`), download updated LoRA adapter weights, and periodically archive **Hall-of-Fame** snapshots to prevent co-evolutionary cycling or collapse.

---

## 7. Plugin & Registry Extensibility Architecture (`src/obf_re_rl/registry.py`)

`obf-re-rl` treats extensibility as a first-class invariant: every major subsystem is decoupled behind an Abstract Base Class (ABC) and registered in a lightweight typed [`PluginRegistry[T]`](../src/obf_re_rl/registry.py), while [`protocol.py`](../src/obf_re_rl/protocol.py) carries explicit typed extension hooks (`target_arch`, `representation`, `task_mode`, `toolchain`, `sandbox_backend`, `prompt_strategy`, `trainer_backend`, `workflow`, `plugin_params`, `metadata`) without relaxing `extra="forbid"`.

### Standard Extension Registries

| Registry (`obf_re_rl.registry`) | Subsystem Owner | v1 Built-in Plugins | Plug-in Future Extensions (Zero Core-Loop Edits) |
| :--- | :--- | :--- | :--- |
| `PERTURBER_REGISTRY` | `corpus/perturb.py` | Composable constant, multiplier, bitshift & threshold mutators | Tree-sitter AST control-flow rewriters, struct layout randomizers, LLVM IR mutators |
| `TOOLCHAIN_REGISTRY` | `verifier/compiler.py` | `x86_64_clang` (`clang -O2` + strip + Intel `objdump`) | `aarch64_clang`, `riscv64_clang`, `gcc_o2`, `llvm_ir_opt`, Ghidra P-Code lifter |
| `SANDBOX_REGISTRY` | `verifier/sandbox.py` | `seccomp_rlimit` (pipe IPC + `seccomp-bpf` + `rlimit`) | `qemu_user` (cross-arch), `unicorn` (CPU emulation), `z3_smt` (formal equivalence) |
| `ANTICHEAT_REGISTRY` | `verifier/scoring.py` | Inline `asm` ban, `#include` traversal ban, forbidden syscall/symbol ban, constructor attribute ban | AST taint checks, entropy/fingerprint anomaly detectors |
| `REWARD_METRIC_REGISTRY` | `verifier/scoring.py` | SLA gate, `-O2` collapse detector, `.text`/runtime budget cap, Red compression ratio | CFG cyclomatic recovery score, Halstead complexity, decompiler readability judge |
| `INFERENCE_BACKEND_REGISTRY` | `cloud/` | `colab`, `openai_compat`, `mock` | `modal`, `runpod`, `sglang_native`, `vllm_local`, `litellm` |
| `TRAINER_BACKEND_REGISTRY` | `cloud/` | `colab_grpo`, `noop`, `mock` | `dpo`, `ppo`, `reinforce_pp`, `ray_verl`, `modal_grpo` |
| `PROMPT_STRATEGY_REGISTRY` | `orchestrator/prompts.py` | `default`, `spark`, `qwen3`, `deepseek_r1`, `gemma`, `phi4`, `llm4decompile` | Any new model chat template, tool-calling format, or thinking-budget wrapper |
| `WORKFLOW_REGISTRY` | `orchestrator/loop.py` | `probe`, `self_play` | `asymmetric_red`, `hall_of_fame_league`, `curriculum_scheduler`, `multi_turn_refine` |

### Registering a New Extension

Any new backend, architecture toolchain, sandbox verifier, or reward metric registers cleanly via decorator and is selectable through YAML config or HTTP request fields (`plugin_params`):

```python
from obf_re_rl.registry import SANDBOX_REGISTRY, INFERENCE_BACKEND_REGISTRY

@SANDBOX_REGISTRY.register("unicorn")
class UnicornSandboxBackend:
    """Drop-in CPU-emulated sandbox selected via TargetFunctionSpec.sandbox_backend='unicorn'."""
    ...

@INFERENCE_BACKEND_REGISTRY.register("modal")
class ModalInferenceBackend:
    """Drop-in cloud provider selected via HardwareProfile.backend_kind='modal'."""
    ...
```

At runtime, `GET /health` returns `HealthResponse.registered_plugins` (via `describe_registries()`), giving orchestrators and CI full visibility into active verifier plugins.

### Typed Protocol Extension Axes

| Axis | Protocol Field | v1 Default | Example Future Values |
| :--- | :--- | :--- | :--- |
| Target Architecture | `target_arch` | `"x86_64"` | `"aarch64"`, `"riscv64"`, `"wasm32"` |
| Binary Representation | `representation` | `"x86_64_intel_asm"` | `"aarch64_asm"`, `"llvm_ir"`, `"ghidra_pcode"`, `"cfg_json"` |
| Task Mode | `task_mode` | `"c_func_deobf"` | `"ir_obf"`, `"multi_func_re"`, `"struct_recovery"`, `"vuln_patch"` |
| Compiler Toolchain | `toolchain` | `"x86_64_clang"` | `"aarch64_clang"`, `"x86_64_gcc"`, `"llvm_pass_pipeline"` |
| Sandbox / Equivalence Engine | `sandbox_backend` | `"seccomp_rlimit"` | `"qemu_user"`, `"unicorn"`, `"z3_smt"` |
| Prompt Adapter | `prompt_strategy` | `"default"` | `"spark"`, `"qwen3"`, `"deepseek_r1"`, `"gemma"`, `"phi4"`, `"llm4decompile"` |
| Cloud / RL Backends | `backend_kind` / `trainer_backend` | `"colab"` / `"colab_grpo"` | `"openai_compat"`, `"modal"`, `"runpod"` / `"noop"`, `"mock"`, `"ppo"` |
| Episode Workflow | `workflow` | `"self_play"` | `"probe"`, `"league"`, `"curriculum"` |

---

## 8. Phased Roadmap

| Phase | Budget | Objective | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 0: Foundation & Offline Verification** | **0 CU** | Build Docker verifier, real C corpus + perturber, `seccomp`/`rlimit` differential harness, anti-cheat suite, plugin registries, cloud adapters, and mocked E2E loop | `docker build` passes; `--network none` E2E & adversarial cheat tests 100% green; 0-CU orchestrator dry run green |
| **Phase 1: Model Probing & Selection** | **< 10 CU** (~6.45 CU planned) | Run 2-wave `probe` benchmark on Colab T4 (4B NF4) & L4 (BF16 4B–9B: `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3.5-4B`/`9B`, `Seed-Coder-8B-Reasoning-bf16`, `Qwen2.5-Coder-7B-Instruct`, `Spark-X2.6-4B`, `gemma-4-E4B-it`, `AutoDecompiler-6.7B-e2e` / `llm4decompile-6.7b-v1.6`) verified locally | Ranked baseline table (SLA pass rate, semantic equivalence under perturbation, compression ratio, tok/sec per CU) selects primary RL base model |
| **Phase 2: Asymmetric RL Warm-Up** | **20–100 CU** | Independent LoRA GRPO warm-up on L4: Red against fixed obfuscation transforms; Blue against fixed Red evaluator | Verified upward trend in Red deobfuscation equivalence + compression and Blue SLA-passing obfuscation survival under `-O2` |
| **Phase 3: Coupled Blue↔Red Self-Play** | **100–500 CU** | Alternating GRPO self-play with Hall-of-Fame opponent pool, KL anchoring, and expanded C corpus perturbation schedules | Sustained arms-race progression measured against frozen held-out C functions and Hall-of-Fame checkpoints |
| **Phase 4: Multi-Arch & Scale** | Optional | Plug in `aarch64_clang` + `qemu_user`/`unicorn`/`z3_smt` verifiers, multi-function call-graph task modes, and self-hosted vLLM/SGLang or Modal/RunPod backends via registries | Portable cross-architecture benchmarks with zero changes to core orchestrator or `protocol.py` |
