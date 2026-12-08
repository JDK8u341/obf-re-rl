# `obf-re-rl` Architecture

> **Portable, model-agnostic Reinforcement Learning self-play framework for Binary Obfuscation (Level-1 C & Level-2 LLVM-18 Pass Pipelines) ↔ Multi-Turn Tool-Augmented & Static Reverse Engineering on real open-source C projects.**
> **Repository**: <https://github.com/JDK8u341/obf-re-rl> · **License**: Apache-2.0

---

## 1. Design Principles & Strict Separation of Concerns

`obf-re-rl` enforces a hard architectural boundary between **local deterministic verification / offline RE tool execution** and **cloud GPU model compute**:

1. **Cloud = Model Compute & Customizable Post-Training Only**: Only LLM inference (single-turn or batched multi-turn rollouts, concurrent multi-tier probing) and GPU RL/post-training updates (GRPO / **MoE Split-LoRA GSPO** + **deep architecture customization via `ARCH_MOD_REGISTRY`**) run in the cloud — via Google Colab Pro+ (`T4` / `L4` / **`G4` 96 GB Blackwell** / `A100`) or any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama).
2. **Local Docker = Complete Verification, LLVM-18 Pass Pipeline & Offline RE Tool Sandbox**: Open-source C corpus caching, function slicing, AST/token semantic perturbation, `clang -O2` compilation + **out-of-tree LLVM-18 New-Pass-Manager obfuscation plugins (`-fpass-plugin`)**, symbol stripping, `objdump` disassembly, the **ephemeral offline Red RE tool sandbox** (`radare2`, optional `r2ghidra`, `capstone`, `unicorn`, `z3-solver`), offline `seccomp-bpf`/`rlimit` differential `.so` testing (ASan/UBSan), anti-cheat screening, and cognitive-economy reward scoring live strictly inside a portable, air-gapped Docker container (`docker/Dockerfile.verifier`).
3. **Model, GPU & Architecture Agnosticism**: Any 1.5B–35B+ dense, hybrid (Gated DeltaNet / SWA), or sparse MoE open-weight model can be swapped via YAML config, right-sized to `T4` (16 GB FP16/NF4), `L4` (24 GB BF16/MXFP4), `A100` (40/80 GB BF16), or **`G4` (96 GB Blackwell BF16/FP8)**, and deeply customized during post-training through declarative `ARCH_MOD_REGISTRY` plugins.
4. **Zero Information Leakage**: Cloud workers and the ephemeral Red tool sandbox **never** receive `liborig.so`, unperturbed or perturbed ground-truth C source, corpus manifests, or verifier hidden fuzz vectors — Red's sandbox contains **only** stripped `libobf.so` and `abi.h`, and final grading always evaluates clean recovered C from scratch against the unseen perturbed `liborig.so`.

### System Topology

```mermaid
flowchart LR
    subgraph LocalHost["Local Host / Portable Docker Environment (0 CU, Air-Gap Capable)"]
        direction TB
        Orch["Orchestrator Loop<br/>(obf_re_rl.orchestrator:<br/>probe / self_play / agentic_re_probe / agentic_self_play)"]
        subgraph DockerVerifier["Docker Verifier Container (network_mode: none, read_only, cap_drop: ALL, uid 10001)"]
            Corpus["Pre-Baked Real C Corpus<br/>(miniz, SipHash, cJSON, picohttpparser, tiny-AES-c)<br/>+ Seeded AST/Token Perturber"]
            BluePipe["Blue Compiler & Level-2 LLVM-18 NPM Pass Plugin<br/>(clang -O2 -fpass-plugin=libObfPass.so @ OptimizerLastEP:<br/>mba_sub, const_enc, bcf, cff) + Strip + objdump"]
            RedTools["Ephemeral Offline Red RE Tool Sandbox<br/>(read-only stripped libobf.so + abi.h ONLY;<br/>r2 / r2ghidra / capstone / unicorn / z3;<br/>seccomp-bpf + rlimit + TTL cleanup)"]
            Sandbox["Authoritative Verifier Zone<br/>(seccomp-bpf + rlimit Differential .so Harness<br/>vs unseen liborig.so + ASan/UBSan + Hash Fuzz)"]
            Score["Anti-Cheat Gate + .rodata/Bytecode Guards +<br/>Cognitive-Economy & Compression Scorer"]
            API["Verifier HTTP API<br/>(/health, /v1/corpus/*, /v1/verify/*,<br/>/v1/score/episode, /v1/session/red/*)"]
            Corpus --> BluePipe --> Sandbox --> Score --> API
            BluePipe -. "stripped libobf.so + abi.h only" .-> RedTools
            RedTools -->|"final clean C"| Sandbox
            RedTools <--> API
        end
        Orch <-->|"Strict Pydantic v2 JSON<br/>(protocol.py, extra=forbid)"| API
    end

    subgraph CloudGPU["Cloud GPU Layer (Colab T4 / L4 / G4-96GB / A100 or OpenAI-Compat Endpoint)"]
        direction TB
        Infer["Batch & Multi-Turn Inference Worker<br/>(probe_model.py / vLLM + isolated --config)"]
        ArchMod["Architecture Customization Engine<br/>(ARCH_MOD_REGISTRY + Step-0 Identity Check)"]
        RL["Multi-Turn GRPO / MoE Split-LoRA GSPO Trainer<br/>(grpo_step.py: 512-tok chunked masked lm_head,<br/>tool-token masking, frozen routers, HoF Snapshots)"]
        ArchMod --> RL
    end

    Orch -->|"Prompts / Multi-Turn Tool Trajectories"| Infer
    Infer -->|"Completions / Tool Calls + Telemetry"| Orch
    Orch -->|"Locally-Scored RolloutBatch<br/>(assistant_token_mask + turns)"| RL
    RL -->|"LoRA + arch_mods_manifest.json + TrainStepResult"| Orch
```

### Trust & Data Boundary Matrix

| Artifact / Operation | Authoritative Verifier Zone | Ephemeral Red Tool Sandbox | Local Orchestrator | Cloud GPU Worker |
| :--- | :---: | :---: | :---: | :---: |
| Pre-baked upstream C repos & `manifest.yaml` | Owns & reads offline | **Never mounted** | Metadata only | **Never sent** |
| Perturbed ground-truth C & `liborig.so` | Compiles & isolates | **Never mounted** | Reference only (Blue prompt receives perturbed C) | Blue sees perturbed C; **Red never sees it** |
| Level-1 C / Level-2 LLVM-18 pass compilation (`clang -O2`) | Runs isolated | Draft self-test only (`compile_and_check_c` vs `libobf.so`) | Dispatches | **Never runs** |
| Stripped `libobf.so`, `abi.h`, Intel disassembly | Produces & strips | **Read-only mount** (`r2`, `capstone`, `unicorn`, `z3`) | Forwards triage & tool outputs | Red reads disassembly & bounded tool outputs |
| Hidden submission-hash fuzz suite & ASan/UBSan | Runs in `seccomp`/`rlimit` child | **Never exposed** | Receives `VerificationResult` | **Never runs** |
| `RewardBreakdown` & anti-cheat / cognitive-economy scoring | Computes authoritatively | Cannot alter | Aggregates into `RolloutBatch` | Consumes scalar rewards & advantages only |
| Model weights, `ARCH_MOD_REGISTRY` mutations, GSPO/GRPO grads | Never touches | Never touches | Configures via `ModelSpec` | **Runs exclusively here** |

---

## 2. Shared Protocol Contracts (`src/obf_re_rl/protocol.py`)

All cross-boundary messages use strict Pydantic v2 models (`ProtocolModel` with `extra="forbid"`) defined in [`src/obf_re_rl/protocol.py`](../src/obf_re_rl/protocol.py) and re-exported from [`src/obf_re_rl/__init__.py`](../src/obf_re_rl/__init__.py). Every Phase-2 addition is strictly backward-compatible with v1 single-turn callers.

### Core Domain Schemas
- **Corpus & Perturbation**: `TargetFunctionSpec` (with `.ground_truth_c_code`), `PerturbationSpec`, `PerturbationEdit`, `TestVector`, `StaticMetrics` (now including `rodata_bytes` for `.rodata` bloat checks), `AntiCheatReport`.
- **Blue Level-1 & Level-2 Submissions**:
  - `ObfPassStep(name, enabled=True, params={})` and `PassPipelineSpec(passes, seed=0, max_text_ratio=8.0, pipeline_stage="optimizer_last", toolchain=None)` specify structured LLVM-18 pass pipelines.
  - `ObfuscationSubmission` preserves `c_code` (Level-1 hand-written C) while adding optional `pass_pipeline: PassPipelineSpec | None = None` (Level-2 pass composition; `c_code` defaults to `""` when submitting a pure pipeline).
- **Red Submissions, Verification & Cognitive-Economy Telemetry**:
  - `DeobfuscationSubmission`, `VerificationResult`, and `EpisodeRecord` carry optional `tool_steps`, `tool_cost`, and `tool_trace` fields (`EpisodeRecord.mode` supports `"agentic_probe_red"` and `"agentic_self_play"` in addition to v1 modes).
  - `RewardBreakdown` adds `efficiency_bonus` alongside `functional_score`, `adversarial_score`, `complexity_score`, `budget_penalty`, `anti_cheat_penalty`, and `format_penalty`.
- **Hardware & Colab `G4` Support**:
  - `GPUTier` adds **`"G4"`** (Colab Pro+ 96 GB NVIDIA RTX PRO 6000 Blackwell).
  - `QuantizationMode` adds **`"fp8"`** and **`"mxfp4"`** (for native Blackwell FP8 and `openai/gpt-oss-20b` MXFP4).
  - `HardwareProfile` adds `supports_fp8: bool = False` (forbidden on Turing `T4`, matching the existing `bfloat16` guard) and `fallback_gpu_tier: GPUTier | None = None` (e.g., `G4 -> A100`).
- **Deep Post-Training Architecture Customization**:
  - `ArchModSpec(name, enabled=True, params={})` on `ModelSpec.arch_mods`.
  - `ArchModReport(name, applied, added_params=0, trainable_params=0, identity_verified=False, details={})` on `TrainStepResult.arch_mod_reports`.
- **Multi-Turn GSPO & MoE Training**:
  - `RolloutSample` adds optional `turns: list[dict[str, Any]]`, `assistant_token_mask: list[int] | None`, `action_token_spans: list[tuple[int, int]]`, `tool_steps`, and `tool_cost` for strict `<tool_response>` masking.
  - `RolloutBatch` and `TrainStepResult` add validated `algorithm` (`grpo`, `gspo`, `dapo`, `dr_grpo`, `sapo`, `sft`, `dpo` — `RLAlgorithm` / `SUPPORTED_RL_ALGORITHMS`), `importance_sampling_level` (`"token"` | `"sequence"`), `eps_low`, `eps_high`, `freeze_routers`, `aux_loss_coef`, `peak_vram_gb`, plus batch-level `filter_zero_variance_groups`, `length_norm_mode`, `chunk_size_tokens=512`, and `mask_tool_tokens=True`. When `algorithm="gspo"` is selected without explicit overrides, `RolloutBatch` automatically resolves `importance_sampling_level="sequence"` and tight sequence clip bounds (`eps_low=3e-4`, `eps_high=4e-4`) so GRPO's `0.2` clip window cannot silently disable GSPO clipping.

### Local Docker Verifier HTTP API (`VERIFIER_ENDPOINTS`)

| Method | Endpoint Key | Path | Request Model | Response Model | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `health` | `/health` | — | `HealthResponse` | Liveness, offline status, `clang`/`objdump` versions, `registered_plugins` (all 12 registries), and `available_tools` (`r2`/`r2ghidra`/`capstone`/`unicorn`/`z3`/LLVM plugin) |
| `GET` | `list_tasks` | `/v1/corpus/tasks` | — | `ListTasksResponse` | Enumerate available sliced open-source C targets (`TaskSummary`) |
| `POST` | `sample_task` | `/v1/corpus/sample` | `SampleTaskRequest` | `SampleTaskResponse` | Sample a target function and optionally apply seeded semantic perturbation |
| `POST` | `verify_obfuscation` | `/v1/verify/obfuscation` | `VerifyObfuscationRequest` | `VerifyObfuscationResponse` | Verify Blue Level-1 C **or** Level-2 `PassPipelineSpec`, compile/strip/disassemble, return `VerificationResult` + solo `RewardBreakdown` |
| `POST` | `verify_deobfuscation` | `/v1/verify/deobfuscation` | `VerifyDeobfuscationRequest` | `VerifyDeobfuscationResponse` | Verify Red candidate C against perturbed `liborig.so`, score compression & cognitive-economy reward + coupled Blue reward |
| `POST` | `score_episode` | `/v1/score/episode` | `ScoreEpisodeRequest` | `ScoreEpisodeResponse` | Compute coupled adversarial `(blue_reward, red_reward)` |
| `POST` | `red_session_start` | `/v1/session/red/start` | `StartRedSessionRequest` | `StartRedSessionResponse` | Provision an ephemeral, zero-leakage offline Red tool sandbox containing **only** stripped `libobf.so` + `abi.h`; return `session_id`, `available_tools`, budgets, and initial triage summary |
| `POST` | `red_session_tool` | `/v1/session/red/tool` | `RedToolCallRequest` | `RedToolCallResponse` | Execute one bounded RE tool call (`inspect_binary`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c`) inside the session sandbox; return truncated output, `elapsed_ms`, `remaining_steps`, `remaining_probes`, and `tool_cost` |
| `POST` | `red_session_submit` | `/v1/session/red/submit` | `SubmitRedSessionRequest` | `VerifyDeobfuscationResponse` | Destroy the ephemeral session directory and run authoritative grading of `recovered_c_code` against hidden perturbed `liborig.so` with cognitive-economy reward breakdown |

---

## 3. Portable Docker Verifier: Level-2 LLVM-18 Blue ↔ Offline Tool-Box Red

Research across 2024–2026 RE benchmarks (`Decompile-Diverge`, `AutoDecompiler`, `SRE-Bench`, `CyberBinGym`, `NDSS BAR 2026`; detailed in [`docs/research/re_agent_and_toolchains.md`](research/re_agent_and_toolchains.md)) establishes that pure single-shot static decompilation hits an irreducible ceiling under real binary protections (algebraic MBA, CFG flattening, opaque predicates, custom VMs), whereas **tool-augmented multi-turn RE** (System-1 visual intuition + System-2 `r2`/`capstone`/`unicorn`/`z3` script synthesis) paired with **real compiler pass pipelines** unlocks transferable reverse-engineering skill.

### 3.1 Blue Level-2 LLVM-18 Pass Pipeline (`src/obf_re_rl/verifier/llvm_passes/`)

Hand-written C obfuscations (Level 1) suffer high syntax/UB failure rates and frequently collapse under `clang -O2` canonicalization. `obf-re-rl` adds a clean, fork-free, Apache-2.0 **LLVM-18 New-Pass-Manager (NPM) C++ plugin** (`libObfPass.so`) built out-of-tree in a multi-stage Docker build against Ubuntu 24.04 `llvm-18-dev` and loaded via `clang -O2 -fpass-plugin=/opt/obf/libObfPass.so`:

- **Surviving `-O2` by Construction (`OptimizerLastEP`)**: Passes hook LLVM's `registerOptimizerLastEPCallback` so transformations run *after* `-O2` scalar optimizations (`InstCombine`, `SimplifyCFG`, `GVN`, `SCCP`), guaranteeing deterministic survival into stripped x86-64 machine code while keeping baseline code optimized.
- **4 Parameterizable, Semantics-Preserving IR Passes (`OBF_PASS_REGISTRY` + `TOOLCHAIN_REGISTRY["x86_64_clang18_obfpass"]`)**:
  1. **`mba_sub`**: Mixed Boolean-Arithmetic substitution of integer `add`/`sub`/`xor` instructions using proven algebraic identities (parameterized by seed, application probability, and depth).
  2. **`const_enc`**: Constant obfuscation splitting integer immediates into opaque runtime arithmetic expressions that survive machine lowering.
  3. **`bcf`**: Bogus Control Flow inserting mathematically invariant opaque predicates (e.g., `((x * (x + 1)) & 1) == 0` / quadratic residues) paired with dead bogus blocks.
  4. **`cff`**: Control-Flow Flattening transforming multi-block CFGs into a state-variable `switch` dispatcher loop.
- **Backward Compatibility & Hybrid Progression**: Blue can submit either Level-1 hand-written C (`c_code`, `toolchain="x86_64_clang"`) or Level-2 structured JSON (`pass_pipeline: PassPipelineSpec`, `toolchain="x86_64_clang18_obfpass"`), both verified through the identical differential `.so` harness, ASan/UBSan check, `.text`/runtime budget caps, and collapse checks. Optional third-party plugins (e.g., `und3ath/xollvm` Apache-2.0 or held-out research-only `Tigress`) snap cleanly into `TOOLCHAIN_REGISTRY`.

### 3.2 Offline Red RE Tool Sandbox (`src/obf_re_rl/verifier/red_tools.py`)

Rather than shipping heavyweight JVM Ghidra Headless (10–30 s cold boot, 1+ GB RAM) or `gdb` (`ptrace` blocked under `cap_drop: [ALL]`), `Dockerfile.verifier` bakes a lean, native, **sub-500 ms** offline RE stack running cleanly under `--network none --read-only --cap-drop ALL --security-opt no-new-privileges:true` as non-root `uid 10001`:

- **Pre-Baked Native/Python RE Stack**: `binutils` (`objdump`, `readelf`, `nm`, `strip`), `radare2` + `r2pipe` (strictly launched with `-e cfg.sandbox=true` to disable shell escapes, plus native C++ `r2ghidra` decompiler when present with graceful `pdc`/`pdf` + `objdump` fallback reported in `/health`), `capstone` (x86-64 decoding), `unicorn` (userspace QEMU-TCG emulation with hard instruction `count` caps — zero `ptrace` required), and `z3-solver` (bitvector SMT equivalence and MBA simplification).
- **5 Bounded, Composable Tools (`RED_TOOL_REGISTRY` + `SANDBOX_REGISTRY["red_re_tool_sandbox"]`)**:
  1. **`inspect_binary`**: Read-only static analysis (`objdump`/`readelf`/`nm`/`r2` CFG, disassembly slices, `.rodata` hex, section tables, and `r2ghidra`/`pdc` pseudocode if available) strictly on the session's stripped `libobf.so`.
  2. **`run_python_analysis`**: Executes Red-synthesized Python 3.12 scripts (`capstone`, `unicorn`, `z3`, `r2pipe` importable) inside a strict `seccomp-bpf` + `rlimit` + wall-clock-timeout child process whose working directory contains **only** stripped `libobf.so` and `abi.h` (stdout deterministically truncated, e.g., <= 16 KB).
  3. **`probe_emulate`**: Emulates `target_fn` inside `libobf.so` on bounded user-supplied inputs via isolated `Unicorn`/seccomp runner with hard instruction & timeout limits, capped at `probe_budget <= 8` calls per session so Red can falsify hypotheses without black-box table extraction.
  4. **`compile_and_check_c`**: Compiles a draft C candidate with `clang -O2` (with static anti-cheat applied) and differentially self-tests it **only against `libobf.so` on Red's own inputs** — zero leakage of `liborig.so` or hidden fuzz vectors.
  5. **`submit_final_c`**: Terminates the session, cleans up the ephemeral `/tmp` session directory (with automatic TTL reaping for abandoned sessions), and grades clean C via `/v1/verify/deobfuscation` against hidden perturbed `liborig.so`.

### 3.3 Three Portable Docker Runtime Modes

1. **Localhost HTTP Service Mode** (`docker compose up verifier`): FastAPI/Uvicorn bound strictly to `127.0.0.1:8787` (optional `OBF_RE_RL_TOKEN` / `X-Verifier-Token`).
2. **Air-Gapped Unix Socket Mode** (`docker compose --profile airgap up verifier-airgap`): `network_mode: none` serving HTTP over a bind-mounted Unix Domain Socket (`--uds /run/verifier/verifier.sock`).
3. **Air-Gapped One-Shot Job / Selftest Mode** (`--profile job` / `--profile test`, `network_mode: none`): Processes JSONL batches or runs the full offline selftest (including LLVM-18 passes, Red tool sandbox, and adversarial escape tests) with zero sockets.

---

## 4. Real Open-Source C Corpus & Anti-Memorization Design

Synthetic toy functions fail to teach realistic reverse engineering, whereas unmodified GitHub functions suffer from pre-training memorization:

1. **Curated Real C Corpus (`src/obf_re_rl/corpus/manifest.yaml`)**: 7 self-contained tasks across 5 permissive-licensed, zero-dependency C libraries pinned by exact commit and SHA-256 checksum: `miniz` (MIT), `SipHash` (CC0-1.0), `cJSON` (MIT), `picohttpparser` (MIT), and `tiny-AES-c` (Unlicense).
2. **Self-Contained Function Slicing (`slicer.py`)**: Extracts 20–120 line self-contained functions with clean C ABI headers (`target_fn`) and structured unit/edge/fuzz harnesses.
3. **Seeded Semantic Perturbation (`perturb.py`)**: Before each episode, the verifier applies deterministic, seeded AST/token perturbations (`PerturbationSpec`) to magic constants, prime multipliers, bit-shift widths, loop thresholds, or operator/struct parameters, validating the perturbed build with ASan/UBSan and compiling `liborig.so` from `perturbed_c_code`.
4. **Anti-Memorization Guarantee**: Unmodified upstream source fails differential verification against `liborig.so`, forcing both Blue and Red to operate on the exact episode-specific semantics.

---

## 5. Anti-Cheating, Sandbox Isolation & Cognitive-Economy Reward

### 5.1 Layered Anti-Cheat Gates (`ANTICHEAT_REGISTRY` in `scoring.py`)

Before and after compilation, candidate C code and artifacts are screened (`failure_category="anti_cheat"`, reward `-2.0`) against both v1 and Phase-2 tool-era exploits:
- **Static C Source Bans (v1)**: Inline assembly (`asm`, `__asm`, `__asm__`), `#pragma` and attribute smuggling (`constructor`, `destructor`, `alias`, `section`, `optnone`), `#include` path traversal or non-allowlisted headers, forbidden process/IO/dynamic symbols (`dlopen`, `dlsym`, `system`, `popen`, `exec*`, `fork`, `socket`, `open`, `mmap`, `syscall`), and non-allowlisted compiler flags.
- **Tool-Era Anti-Cheat Guards (Phase 2)**:
  - **`rodata_bloat_guard`**: Rejects candidates with oversized `.rodata` sections (`StaticMetrics.rodata_bytes`) designed to smuggle black-box lookup tables harvested via `probe_emulate`.
  - **`bytecode_smuggling_guard`**: Rejects raw machine-code byte arrays, embedded `.so` dumps, or lifted bytecode blobs smuggled from `libobf.so` into Red's final C source.
  - **Session Sandbox Containment**: Ephemeral Red workspaces mount **only** stripped `libobf.so` + `abi.h`; `run_python_analysis` enforces `seccomp-bpf` (blocking network/exec/escape), `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_NPROC`, `RLIMIT_FSIZE`, and parent process-group `SIGKILL` watchdogs; `radare2` runs strictly with `-e cfg.sandbox=true`; `probe_emulate` enforces `probe_budget <= 8` and deterministic instruction `count` caps.

### 5.2 Multi-Turn Agentic Self-Play Flow

```mermaid
sequenceDiagram
    participant Orch as Local Orchestrator
    participant Blue as Cloud Blue Model
    participant Ver as Local Docker Verifier
    participant Red as Cloud Red Model

    Orch->>Ver: POST /v1/corpus/sample (seed -> perturbed liborig.so)
    Ver-->>Orch: TargetFunctionSpec (perturbed C + ABI)
    Orch->>Blue: Prompt: Level-1 C or Level-2 PassPipelineSpec JSON
    Blue-->>Orch: ObfuscationSubmission (c_code or pass_pipeline)
    Orch->>Ver: POST /v1/verify/obfuscation (clang -O2 [-fpass-plugin])
    Ver-->>Orch: VerificationResult (passed, Intel disasm, metrics) + solo Blue reward
    alt Blue passes hard SLA
        Orch->>Ver: POST /v1/session/red/start (provisions read-only libobf.so + abi.h)
        Ver-->>Orch: StartRedSessionResponse (session_id, tools, budgets, triage summary)
        loop Turn t = 1 .. max_steps (until submit_final_c)
            Orch->>Red: Messages + tool observations (masked with assistant_token_mask=0)
            Red-->>Orch: Assistant turn (reasoning + tool_call, mask=1)
            Orch->>Ver: POST /v1/session/red/tool (inspect_binary / python+z3 / probe_emulate / compile_and_check_c)
            Ver-->>Orch: RedToolCallResponse (bounded stdout, elapsed_ms, tool_cost, budgets)
        end
        Orch->>Ver: POST /v1/session/red/submit (recovered_c_code -> destroys session)
        Ver-->>Orch: VerifyDeobfuscationResponse (diff test vs liborig.so + cognitive-economy Red & Blue rewards)
    end
```

### 5.3 Cognitive-Economy Reward Shaping (`RewardBreakdown`)

To cultivate **System-1 visual intuition first, System-2 tool synthesis when needed** without discouraging exploratory tool use on hard protections:

- **Hard SLA Gate ($S \in \{0, 1\}$)**: Anti-cheat violation (`-2.0`), compile/crash/sanitizer failure (`-1.0`), differential mismatch (`-1.0 + 0.5 * pass_frac`), `.text`/CFG compression failure (`-0.25`), or Blue collapse/budget failure (`-0.3` / `-0.5`) sets `sla_passed=False`. Step penalties are **never** stacked onto SLA failures.
- **Red Passing Reward ($S = 1$)**: Correctness and structural compression strictly dominate, while `efficiency_bonus` ($E_{\text{tool}} = \exp(-\alpha C_{\text{ep}})$) softly rewards solving easy binaries in 0–1 turns and concise 2–4 turn `r2`/`z3`/`unicorn` scripts over meandering trajectories:
  $$R_{\text{Red}} = 0.60 + 0.25 \cdot Q_{\text{comp}} + 0.15 \cdot \exp(-\alpha C_{\text{ep}})$$
  Passing with 4 tool calls ($R_{\text{Red}} \approx 0.90\text{--}0.95$) always crushes failing with a 1-turn guess ($R_{\text{Red}} \le -0.50$), while within passing GRPO/GSPO rollouts for the same task, cleaner and more tool-efficient solutions win positive relative advantage.
- **Coupled Blue Reward**: Rewards SLA-compliant obfuscation that both reduces Red's recovery quality and amplifies Red's analysis cost $C_{\text{ep}}$ within `.text` (`<= 8x`) and runtime (`<= 10x`) budgets:
  $$R_{\text{Blue}} = 0.25 \cdot R_{\text{solo}} + 0.55 \cdot \bigl(1 - S_{\text{Red}}(0.5 + 0.5 Q_{\text{comp}})\bigr) + 0.20 \cdot \bigl(1 - \exp(-\alpha C_{\text{ep}})\bigr)$$

---

## 6. Cloud Compute: Colab Pro+ `G4` (96 GB), MoE Split-LoRA GSPO & Multi-Turn Token Masking

See [`docs/research/large_models_2026.md`](research/large_models_2026.md), [`docs/research/re_and_agentic_models.md`](research/re_and_agentic_models.md), [`docs/research/large_scale_rl_economics.md`](research/large_scale_rl_economics.md), and [`docs/model_survey.md`](model_survey.md) for the complete live-verified Hugging Face audits, VRAM math, and 2,500 CU portfolio economics.

### 6.1 Colab Pro+ GPU Tiering (Including `G4` 96 GB Blackwell)

| Hardware Profile | Config File | GPU & Usable VRAM | Precision / Quantization | Approx. CU/hr *(Surged / Cap)* | Primary Role & Live-Verified Candidate Models |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `colab_t4_16gb` | `configs/default_t4.yaml` | Tesla T4 (16 GB, Turing `sm_75`) | **FP16 / NF4 / MXFP4 only** (NO native BF16 or FP8 — enforced by `HardwareProfile`) | ~1.3 / 1.9 | Cheap `<=4.5B` dense probing (`Qwen/Qwen3-4B-Thinking-2507`, `XHToken/Spark-X2.6-4B`) + `openai/gpt-oss-20b` native **MXFP4** (`12.82 GiB`, pass `ignore_patterns=["original/*"]`); **no GRPO** |
| `colab_l4_24gb` | `configs/default_l4.yaml` | NVIDIA L4 (24 GB, Ada `sm_89`) | **Native BF16 + FP8 + FA2** / 4-bit QLoRA / MXFP4 | ~1.9 / 4.5 | Compact **4B–14B Dense** probing & QLoRA GRPO (`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, `Qwen/Qwen3.5-9B`, `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16`, `google/gemma-4-12B-it`, `Qwen/Qwen3-14B-FP8`, `AutoDecompiler/AutoDecompiler-6.7B-e2e` static control, plus `openai/gpt-oss-20b` 4-bit MoE RL via Unsloth FlexAttn) |
| `colab_a100_40gb` / `80gb` | `configs/default_a100.yaml` | NVIDIA A100 (40 / 80 GB, Ampere `sm_80`) | **Native BF16** (**no native FP8** Tensor Cores) | ~7.0–9.5 / 12–15 | Fallback tier (`fallback_gpu_tier: A100`) & 14B–30B BF16 LoRA (always check `nvidia-smi` for 40 GB vs 80 GB allocation!) |
| **`colab_g4_96gb`** ★ | **`configs/default_g4.yaml`** | **NVIDIA RTX PRO 6000 Blackwell (96 GB ECC GDDR7, `sm_120`, 176 GB DDR5 RAM, 1,597 GB/s)** | **Native BF16 + FP8 + FP4** *(keep vLLM KV cache in BF16 on `sm_120`!)* | **~10.5 / 12.0** *(~½ H100 cost, +16 GB more VRAM!)* | **Flagship 24B–36B Dense & Sparse MoE workhorse**: BF16 Split-LoRA **GSPO** on **`Qwen/Qwen3-Coder-30B-A3B-Instruct`**, **`Qwen/Qwen3.6-35B-A3B`** (zero PLE, `0.86 GiB` 8K KV), **`google/gemma-4-26B-A4B-it`** (zero PLE), **`Qwen/Qwen3.8-27B`**, **`google/gemma-4-31B-it`**, **`mistralai/Devstral-Small-2507`** (text BF16), `AutoDecompiler/AutoDecompiler-30B-e2e` A/B arm, and **`Qwen/Qwen4-35B-A3B-FP8`** (`56.03 GiB` FP8 teacher; note BF16 is `105.84 GiB` due to 20.5B Layer-2 PLE and OOMs single 96 GB GPUs) |

### 6.2 Safe Concurrent Multi-Worker Colab Execution (`colab_backend.py`)

To run multi-tier probe sweeps (such as the 4-way concurrent `< 15 CU` matrix in `configs/probe_sweep_2026.yaml`: `1×T4 + 2×L4 + 1×G4` in ~35 min wall-clock) safely without corrupting local CLI state or leaking CU:
- **Isolated State Configs**: Every concurrent worker passes a dedicated `--config /tmp/colab_worker_<id>.json` so parallel `colab new`/`exec`/`stop` calls never race on `~/.config/colab-cli/sessions.json`.
- **Automatic Fallback & Serialization**: Supports `HardwareProfile.fallback_gpu_tier` (e.g., `G4 -> A100` on HTTP 400/503 scarcity) and automatically serializes remaining workers if Colab's concurrent assignment cap is reached.
- **Hard Global Budget & Teardown**: `run_concurrent_probe_sweep` enforces a global `max_total_cu` cap via pre-flight `colab usage` checks and wraps every worker in `try...finally: colab stop`. Only 1 `colab ssh` tunnel per VM is ever opened (avoiding HTTP 429).

### 6.3 MoE Split-LoRA GSPO & Multi-Turn Token Masking (`remote_worker/grpo_step.py`)

Scaling from single-turn 4B–8B dense GRPO to **multi-turn 16K agentic trajectories and 30B–35B-A3B Sparse MoEs** requires five critical upgrades now baked into the protocol and trainer:

1. **GSPO Replaces Token-Level GRPO on MoE**: Because ~10% of routed MoE experts flip after a single gradient step, token-level GRPO importance ratios explode. `grpo_step.py` supports **GSPO** (`algorithm="gspo"`, `importance_sampling_level="sequence"`) computing the sequence-level geometric-mean importance ratio over unmasked assistant tokens $M_i$:
   $$s_i(\theta) = \exp\!\left(\frac{1}{|M_i|}\sum_{t \in M_i} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)$$
   with mandatory tight GSPO clip bounds (**`eps_low = 3e-4`, `eps_high = 4e-4`** — auto-enforced by `RolloutBatch`), **frozen MoE routers (`freeze_routers=True`)**, **`aux_loss_coef=0.0`**, **DAPO zero-variance group filtering**, **Dr.GRPO length-bias normalization**, and `adamw_8bit`.
2. **Unsloth Split-LoRA (BF16) for MoE**: Standard PEFT materializes `B @ A.T` across all $E$ experts (+56–66 GiB instant OOM), and BnB 4-bit QLoRA does not cleanly support `transformers v5` 3D packed expert tensors (`gate_up_proj`). On `G4` (96 GB), **BF16 Unsloth Split-LoRA** fits `Qwen3-Coder-30B-A3B` (~63–72 GiB) and `Qwen3.6-35B-A3B` (~76–84 GiB) comfortably while matching rollout and learner precision in BF16 (eliminating FP8↔BF16 routing drift).
3. **512-Token Chunked Masked `lm_head` Projection (Fixes the 32 GiB Logit OOM Bomb)**: Materializing full-sequence `shift_logits.float()` + `log_softmax` at 16K context on 248K–262K vocabularies (`Qwen3.5/3.6`, `Gemma 4`) spikes **30–32 GiB** for a single trajectory. Computing `lm_head` log-probs in **`chunk_size_tokens=512`** chunks strictly over `assistant_token_mask == 1` indices keeps peak logit memory **< 1.2 GiB** while matching dense `log_softmax` to `< 1e-5`.
4. **Strict `<tool_response>` Masking in BOTH Policy Gradient & KL Loss**: Prompt tokens and all local Docker tool outputs (`<tool_response>...</tool_response>`, `objdump`/`r2`/`unicorn`/`z3` stdout) receive `assistant_token_mask = 0` and contribute **zero policy gradient and zero KL penalty**, preventing the policy from wasting capacity predicting hex dumps or suffering KL explosions on variable tool outputs.
5. **Zero-Idle Pipelined Multi-Turn Rollouts**: Persistent Colab `vLLM` serving (`--enable-prefix-caching`, BF16 KV cache on `G4`) stays alive across turns `1..T` while the local Docker pool executes `< 500 ms` tool calls concurrently across $B = 16\text{--}64$ in-flight episodes.

---

## 7. Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY`)

Standard post-training frameworks treat the pretrained Transformer graph as immutable (allowing only LoRA rank/alpha tweaks). `obf-re-rl` makes **deep architectural customization during post-training a first-class, reproducible, schema-validated capability** via [`ARCH_MOD_REGISTRY`](../src/obf_re_rl/registry.py) and [`src/obf_re_rl/cloud/arch_mods/`](../src/obf_re_rl/cloud/arch_mods/):

### Design Invariants
1. **Declarative Configuration (`ModelSpec.arch_mods`)**: Architecture mutations are declared as ordered `ArchModSpec(name, enabled=True, params={})` entries in YAML or Python — zero core-trainer forks required.
2. **Step-0 Numerical Identity Guarantee (`verify_step0_identity`)**: Capacity-expanding plugins initialize residual output projections to exact zero so the modified model produces numerically identical logits (`atol <= 1e-5`) to the untouched pretrained checkpoint at Step 0 while letting non-zero RL/SFT gradients flow into the newly added parameters on Step 1.
3. **Portable Checkpoint Manifests (`arch_mods_manifest.json`)**: `grpo_step.py` applies all enabled `arch_mods` before optimizer creation, emits typed `ArchModReport` records (`applied`, `added_params`, `trainable_params`, `identity_verified`, `details`) inside `TrainStepResult.arch_mod_reports`, and writes `arch_mods_manifest.json` alongside saved adapter/custom weights so modified checkpoints reload deterministically for inference and Hall-of-Fame evaluation.

### Built-In `ARCH_MOD_REGISTRY` Plugins (`src/obf_re_rl/cloud/arch_mods/`)

| Plugin Name | Architectural Mutation | Step-0 Identity Mechanism | Target Use Case in `obf-re-rl` |
| :--- | :--- | :--- | :--- |
| **`special_tokens_resize`** | Adds RE/tool/pipeline special tokens (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<re_plan>`, `<obf_pipeline>`, etc.), resizes `embed_tokens` & `lm_head`, and optionally unfreezes targeted embedding rows | Mean-of-existing-embeddings initialization (preserves Step-0 output distribution on existing tokens) | Clean token boundaries for multi-turn tool calling, loss masking, and Level-2 pass specs |
| **`identity_block_expansion`** | **LLaMA-Pro style** residual Transformer decoder block cloning & insertion at configured `layer_indices` | Zero-initializes output projections (`o_proj`, `down_proj`) of every inserted block → exact Step-0 residual identity | Injects dedicated high-capacity reasoning layers for binary deobfuscation without forgetting base C/coding priors |
| **`moe_shared_expert_adapter`** | Wraps MoE or dense MLP blocks with a **zero-initialized gated residual domain expert** (`gate * W_down(SiLU(W_up(x)))`) + optional MoE router freezing (`freeze_routers`) and PLE freezing (`freeze_ple`) | `W_down = 0` initialization → exact Step-0 residual identity | Adds a dedicated RE/tool domain expert across MoE layers with tiny checkpoint footprint and zero router destabilization |
| **`rope_yarn_scale`** | Patches `config.rope_scaling` (YaRN / dynamic NTK scaling factor & original context length) | Preserves short-context positional geometry while extending usable sequence range | Extends context cleanly for heavily flattened/virtualized multi-thousand-line x86-64 disassemblies and 8-turn tool traces |

### Declarative YAML & Custom Plugin Example

```yaml
# configs/default_g4.yaml (excerpt)
red_model:
  model_id: Qwen/Qwen3-Coder-30B-A3B-Instruct
  architecture: moe
  params_b: 30.53
  active_params_b: 3.3
  dtype: bfloat16
  max_model_len: 16384
  arch_mods:
    - name: special_tokens_resize
      enabled: true
      params:
        tokens: ["<re_plan>", "</re_plan>", "<obf_pipeline>", "</obf_pipeline>"]
        train_new_embeddings: true
    - name: moe_shared_expert_adapter
      enabled: true
      params:
        intermediate_size: 512
        freeze_routers: true
        layer_stride: 2
    - name: identity_block_expansion
      enabled: false
      params:
        layer_indices: [11, 23, 35, 47]
```

Registering a brand-new architectural customization requires only a decorator on `ARCH_MOD_REGISTRY`:

```python
from obf_re_rl.cloud.arch_mods.base import ArchModPlugin
from obf_re_rl.protocol import ArchModReport
from obf_re_rl.registry import ARCH_MOD_REGISTRY

@ARCH_MOD_REGISTRY.register("cfg_cross_attn_bridge")
class CFGCrossAttentionBridge(ArchModPlugin):
    """Custom zero-initialized cross-layer residual bridge injected before GSPO/GRPO."""
    def apply(self, model, tokenizer, params) -> ArchModReport:
        ...
```

---

## 8. Plugin & Registry Extensibility Architecture (`src/obf_re_rl/registry.py`)

`obf-re-rl` decouples every subsystem behind typed [`PluginRegistry[T]`](../src/obf_re_rl/registry.py) namespaces (`ALL_REGISTRIES`, now **12 canonical registries** exposed live via `GET /health` → `HealthResponse.registered_plugins`):

| Registry (`obf_re_rl.registry`) | Subsystem Owner | Built-In Plugins (v1 + Phase 2) | Future Drop-In Extensions |
| :--- | :--- | :--- | :--- |
| `PERTURBER_REGISTRY` | `corpus/perturb.py` | Constant, multiplier, bitshift & threshold mutators | Tree-sitter AST rewriters, struct-layout randomizers |
| `TOOLCHAIN_REGISTRY` | `verifier/compiler.py`, `verifier/llvm_passes/` | `x86_64_clang`, **`x86_64_clang18_obfpass`** | `x86_64_xollvm`, `x86_64_tigress`, `aarch64_clang`, `riscv64_clang` |
| `OBF_PASS_REGISTRY` *(New)* | `verifier/llvm_passes/` | **`mba_sub`**, **`const_enc`**, **`bcf`**, **`cff`** | `split_bb`, `vm_virtualize`, `adec`, `shield`, custom Level-3 synthesized passes |
| `SANDBOX_REGISTRY` | `verifier/sandbox.py`, `verifier/red_tools.py` | `seccomp_rlimit`, **`red_re_tool_sandbox`** | `qemu_user`, `unicorn_arm64`, warm `angr` SAILR daemon |
| `RED_TOOL_REGISTRY` *(New)* | `verifier/red_tools.py` | **`inspect_binary`**, **`run_python_analysis`**, **`probe_emulate`**, **`compile_and_check_c`**, **`submit_final_c`** | `cobra_mba_simplify`, `angr_slice`, `binary_diff` |
| `ANTICHEAT_REGISTRY` | `verifier/scoring.py` | Inline `asm`, `#include`, forbidden symbol, attr bans + **`rodata_bloat_guard`**, **`bytecode_smuggling_guard`** | AST VM-transliteration detector, entropy fingerprint checks |
| `REWARD_METRIC_REGISTRY` | `verifier/scoring.py` | SLA gate, `-O2` collapse, `.text`/runtime budget, Red compression + **cognitive-economy tool shaper** | CFG basic-block compression ratio, coverage-guided `Decompile-Diverge` fuzz score |
| `INFERENCE_BACKEND_REGISTRY` | `cloud/` | `colab` (now w/ `G4` + isolated concurrent `--config`), `openai_compat`, `mock` (w/ `agentic` mode) | `modal`, `runpod`, `sglang_native`, `litellm` |
| `TRAINER_BACKEND_REGISTRY` | `cloud/` | `colab_grpo` (now w/ **MoE GSPO**, chunked masked `lm_head`, tool masking, `arch_mods`), `noop`, `mock` | `ray_verl`, `modal_gspo`, `dpo`, `opd` |
| `ARCH_MOD_REGISTRY` *(New)* | `cloud/arch_mods/` | **`special_tokens_resize`**, **`identity_block_expansion`**, **`moe_shared_expert_adapter`**, **`rope_yarn_scale`** | Custom attention sinks, auxiliary value/verifier heads, dual-stream ASM encoders |
| `PROMPT_STRATEGY_REGISTRY` | `orchestrator/prompts.py` | `default`, `spark`, `qwen3`, `deepseek_r1`, `gemma`, `phi4`, `llm4decompile` + **`gemma4`**, **`qwen3_coder`**, **`gpt_oss`** | Any new model chat template, XML/JSON tool parser, or reasoning-effort wrapper |
| `WORKFLOW_REGISTRY` | `orchestrator/loop.py` | `probe`, `self_play` + **`agentic_re_probe`**, **`agentic_self_play`** | `hall_of_fame_league`, `teacher_rft_distill`, `curriculum_pass_league` |

---

## 9. Phased Roadmap & 2,500 CU Portfolio Strategy

| Phase | Budget | Objective | Exit Criteria |
| :--- | :---: | :--- | :--- |
| **Phase 0–0.5: Foundation + Phase-2 Offline Tool & Arch-Mod Upgrade** | **0 CU** | Hardened offline Docker verifier with Level-2 LLVM-18 NPM passes (`mba_sub`, `const_enc`, `bcf`, `cff`), offline Red tool sandbox (`r2`/`capstone`/`unicorn`/`z3`), `G4` + concurrent worker isolation, chunked masked `lm_head` + GSPO trainer, and `ARCH_MOD_REGISTRY` | Offline `--network none --read-only --cap-drop ALL` Docker selftest, adversarial escape/smuggling suite, Step-0 identity + gradient tests for all 4 `arch_mods`, and 0-CU `agentic_self_play` E2E dry run 100% green |
| **Phase 1: 4-Way Concurrent Multi-Tier Probe Sweep** | **< 15 CU** (~8.8–12.8 CU est.) | Launch `1×T4 + 2×L4 + 1×G4` concurrently (`configs/probe_sweep_2026.yaml`, ~35 min wall-clock) benchmarking 4B–35B-A3B candidates on **Static RE + Multi-Turn Tool RE** + 1-step QLoRA/Split-LoRA **GSPO** smoke | Ranked empirical table selecting Compact Red Student (`8B–14B`), Flagship Teacher/MoE (`27B–35B-A3B`), and verified peak VRAM |
| **Phase 2: Teacher RFT & Cold-Start SFT** | **~85 CU** | Generate verified multi-turn `r2`/`z3`/`unicorn` traces from `27B–35B-A3B` Teacher on `G4` → warm-start Compact `8B–14B` Red Student (optionally with `ARCH_MOD_REGISTRY` customizations) | 1,500–2,500 verified multi-turn RE trajectories; breaks cold-start zero-variance GRPO plateau |
| **Phase 3: Asymmetric Multi-Turn Red RL vs. 0-CU LLVM Pass Blue** | **~600 CU** | Curriculum L1→L4 (`-O2` → `mba_sub`+`const_enc` → `bcf`+`cff` → full pipeline + perturbation) with cognitive-economy rewards and strict tool-output loss masking | High equivalence + compression on held-out obfuscated C; calibrated System-1 vs System-2 tool escalation |
| **Phase 4: Coupled Level-2 Blue↔Red Self-Play & HoF League** | **~700 CU** | Co-evolve Neural Blue pass-pipeline composer + Red tool agent with Hall-of-Fame snapshots and KL anchoring | Sustained arms-race progression measured against frozen HoF checkpoints and held-out functions |
| **Phase 5: Flagship MoE GSPO Ceiling + Eval/Reserve** | **~1,100 CU** *(550 MoE + 150 Eval + 400 Reserve)* | Train flagship `30B–35B-A3B` MoE via BF16 Split-LoRA **GSPO** on `G4` (with `moe_shared_expert_adapter` / OPD distillation to portable 8–16 GB GGUF Student) + held-out eval | State-of-the-art open-weight Agentic RE MoE + portable quantized local Red agent |

### Supporting Research Reports
- [`docs/research/re_agent_and_toolchains.md`](research/re_agent_and_toolchains.md) — Static vs. agentic RE evidence, LLVM-18/`xollvm` Blue toolchains, offline Red sandbox & anti-cheat architecture, cognitive-economy reward math.
- [`docs/research/large_scale_rl_economics.md`](research/large_scale_rl_economics.md) — Colab Pro+ `G4` 96 GB economics, MoE Split-LoRA + GSPO stability stack, 32 GiB logit OOM root-cause & chunked fix, 2,500 CU portfolio & `< 15 CU` 4-way probe plan.
- [`docs/research/large_models_2026.md`](research/large_models_2026.md) — Live-verified Dec 2026 12B–36B dense & 16B–57B MoE model audit (66 repos checked, PLE/FP8/FP32/401 traps).
- [`docs/research/re_and_agentic_models.md`](research/re_and_agentic_models.md) — Domain decompiler (`LLM4Binary`, `AutoDecompiler-30B-e2e`) vs. general agentic coder head-to-head audit.
- [`docs/model_survey.md`](model_survey.md) — Compact 2B–9B baseline survey for T4/L4 tiers.
