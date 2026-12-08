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
- **Corpus & Perturbation**: `TargetFunctionSpec` (with `.ground_truth_c_code`), `PerturbationSpec`, `PerturbationEdit`, `TestVector`, `StaticMetrics` (including `rodata_bytes` for `.rodata` bloat checks), `AntiCheatReport`.
- **Difficulty-Aware Wall-Clock Time Budgets (`TimeBudgetPolicy`, `DifficultyTier`)**:
  - `DifficultyTier = Literal["easy", "medium", "hard", "extreme"]` and `TimeBudgetPolicy` replace artificial tiny step/4K token caps with real-world, complexity-scaled wall-clock deadlines (`estimate_task_time_budget` over `text_bytes`, `disasm_lines`, `cfg_blocks`, `size_ratio`):
    - **`easy`** (`<150` asm lines, e.g. `pico_*`, `tinyaes_mixcolumns`, `cjson_parse_hex4`): `240s` (4 min)
    - **`medium`** (`150–650` asm lines, e.g. `miniz_adler32`, `cjson_utf16_literal_to_utf8`): `420s` (7 min)
    - **`hard`** (`>650` asm lines / full 4-pass CFF+MBA, e.g. `siphash_2_4`): `600s` (10 min)
    - **`extreme`** (`>1800` asm lines / massive obfuscated CFG): `900s` (15 min)
  - Explicit `time_budget_sec` / `difficulty_tier` overrides are always honored; `max_steps` defaults to a generous runaway safety net (`DEFAULT_RED_MAX_STEPS = 32`, up to `256`), `probe_budget` defaults to `64` (up to `256`), and every session receives a `+30s` (`DEFAULT_RED_SUBMIT_GRACE_SEC`) grace submission window after wall-clock expiry so verified C drafts are never lost to a last-second clock tick.
- **Blue Level-1 & Level-2 Submissions**:
  - `ObfPassStep(name, enabled=True, params={})` and `PassPipelineSpec(passes, seed=0, max_text_ratio=8.0, pipeline_stage="optimizer_last", toolchain=None)` specify structured LLVM-18 pass pipelines.
  - `ObfuscationSubmission` preserves `c_code` (Level-1 hand-written C) while adding optional `pass_pipeline: PassPipelineSpec | None = None` (Level-2 pass composition; `c_code` defaults to `""` when submitting a pure pipeline).
- **Red Submissions, Verification & Time-Budgeted Workstation Telemetry**:
  - `StartRedSessionRequest` / `StartRedSessionResponse`, `RedToolCallResponse`, `SubmitRedSessionRequest`, `DeobfuscationSubmission`, `VerificationResult`, `RolloutSample`, and `EpisodeRecord` carry `difficulty_tier`, `time_budget_sec`, `elapsed_sec`, `remaining_sec`, `submit_grace_sec`, `in_grace_window`, `time_expired`, `workspace_files`, `best_draft_status`, `compaction_count`, `compaction_events`, and `auto_submitted` alongside `tool_steps`, `tool_cost`, and `tool_trace`.
  - `RewardBreakdown` carries `efficiency_bonus` driven by wall-clock time efficiency (`time_efficiency_shaper`: `exp(-0.8 * elapsed_sec / time_budget_sec)`) alongside `functional_score`, `adversarial_score`, `complexity_score`, `budget_penalty`, `anti_cheat_penalty`, and `format_penalty`.
- **Hardware & Colab `G4` Single-GPU Multi-Instance Support**:
  - `GPUTier` includes **`"G4"`** (Colab Pro+ 96 GB NVIDIA RTX PRO 6000 Blackwell).
  - `QuantizationMode` includes **`"fp8"`** and **`"mxfp4"`** (for native Blackwell FP8 and `openai/gpt-oss-20b` MXFP4).
  - `HardwareProfile` includes `supports_fp8: bool = False` (forbidden on Turing `T4`, matching the existing `bfloat16` guard), `fallback_gpu_tier: GPUTier | None = None` (e.g., `G4 -> A100`), and **`instances_per_gpu: int = 1`** (`1..8`) for multi-engine packing on a single high-spec card.
- **Deep Post-Training Architecture Customization**:
  - `ArchModSpec(name, enabled=True, params={})` on `ModelSpec.arch_mods`.
  - `ArchModReport(name, applied, added_params=0, trainable_params=0, identity_verified=False, details={})` on `TrainStepResult.arch_mod_reports`.
- **Multi-Turn GSPO & MoE Training**:
  - `RolloutSample` includes `turns: list[dict[str, Any]]`, `assistant_token_mask: list[int] | None`, `action_token_spans: list[tuple[int, int]]`, `tool_steps`, `tool_cost`, `difficulty_tier`, `time_budget_sec`, `elapsed_sec`, and `compaction_count` for strict `<tool_response>` and compacted-checkpoint masking.
  - `RolloutBatch` and `TrainStepResult` enforce validated `algorithm` (`grpo`, `gspo`, `dapo`, `dr_grpo`, `sapo`, `sft`, `dpo` — `RLAlgorithm` / `SUPPORTED_RL_ALGORITHMS`), `importance_sampling_level` (`"token"` | `"sequence"`), `eps_low`, `eps_high`, `freeze_routers`, `aux_loss_coef`, `peak_vram_gb`, plus batch-level `filter_zero_variance_groups`, `length_norm_mode`, `chunk_size_tokens=512`, and `mask_tool_tokens=True`. When `algorithm="gspo"` is selected without explicit overrides, `RolloutBatch` automatically resolves `importance_sampling_level="sequence"` and tight sequence clip bounds (`eps_low=3e-4`, `eps_high=4e-4`) so GRPO's `0.2` clip window cannot silently disable GSPO clipping.

### Local Docker Verifier HTTP API (`VERIFIER_ENDPOINTS`)

| Method | Endpoint Key | Path | Request Model | Response Model | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `health` | `/health` | — | `HealthResponse` | Liveness, offline status, `clang`/`objdump` versions, `registered_plugins` (all 12 registries), and `available_tools` (`r2`/`r2ghidra`/`capstone`/`unicorn`/`z3`/LLVM plugin) |
| `GET` | `list_tasks` | `/v1/corpus/tasks` | — | `ListTasksResponse` | Enumerate available sliced open-source C targets (`TaskSummary`) |
| `POST` | `sample_task` | `/v1/corpus/sample` | `SampleTaskRequest` | `SampleTaskResponse` | Sample a target function and optionally apply seeded semantic perturbation |
| `POST` | `verify_obfuscation` | `/v1/verify/obfuscation` | `VerifyObfuscationRequest` | `VerifyObfuscationResponse` | Verify Blue Level-1 C **or** Level-2 `PassPipelineSpec`, compile/strip/disassemble, return `VerificationResult` + solo `RewardBreakdown` |
| `POST` | `verify_deobfuscation` | `/v1/verify/deobfuscation` | `VerifyDeobfuscationRequest` | `VerifyDeobfuscationResponse` | Verify Red candidate C against perturbed `liborig.so`, score compression & time-budgeted reward + coupled Blue reward |
| `POST` | `score_episode` | `/v1/score/episode` | `ScoreEpisodeRequest` | `ScoreEpisodeResponse` | Compute coupled adversarial `(blue_reward, red_reward)` |
| `POST` | `red_session_start` | `/v1/session/red/start` | `StartRedSessionRequest` | `StartRedSessionResponse` | Provision an ephemeral offline RE workstation containing read-only `libobf.so` + `abi.h` (and writable scratch `notes.md`/`draft.c`); auto-compute `difficulty_tier` & wall-clock `time_budget_sec` (+30s submit grace) |
| `POST` | `red_session_tool` | `/v1/session/red/tool` | `RedToolCallRequest` | `RedToolCallResponse` | Execute one bounded RE tool call (`inspect_binary`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c`) while enforcing the session's wall-clock deadline; return truncated output, `elapsed_sec`, `remaining_sec`, `time_expired`, `in_grace_window`, `workspace_files`, and `best_draft_status` |
| `POST` | `red_session_submit` | `/v1/session/red/submit` | `SubmitRedSessionRequest` | `VerifyDeobfuscationResponse` | Accepted up through `deadline + submit_grace_sec`; destroys the ephemeral session directory and runs authoritative grading of `recovered_c_code` against hidden perturbed `liborig.so` with time-efficiency reward breakdown |

---

## 3. Portable Docker Verifier: Level-2 LLVM-18 Blue ↔ Real RE Workstation Red

Research across 2024–2026 RE benchmarks (`Decompile-Diverge`, `AutoDecompiler`, `SRE-Bench`, `CyberBinGym`, `NDSS BAR 2026`; detailed in [`docs/research/re_agent_and_toolchains.md`](research/re_agent_and_toolchains.md)) establishes that pure single-shot static decompilation hits an irreducible ceiling under real binary protections (algebraic MBA, CFG flattening, opaque predicates, custom VMs), whereas **tool-augmented multi-turn RE** (System-1 visual intuition + System-2 `r2`/`capstone`/`unicorn`/`z3` script synthesis + real compiler/diff iteration) paired with **real compiler pass pipelines** unlocks transferable reverse-engineering skill.

### 3.1 Blue Level-2 LLVM-18 Pass Pipeline (`src/obf_re_rl/verifier/llvm_passes/`)

Hand-written C obfuscations (Level 1) suffer high syntax/UB failure rates and frequently collapse under `clang -O2` canonicalization. `obf-re-rl` adds a clean, fork-free, Apache-2.0 **LLVM-18 New-Pass-Manager (NPM) C++ plugin** (`libObfPass.so`) built out-of-tree in a multi-stage Docker build against Ubuntu 24.04 `llvm-18-dev` and loaded via `clang -O2 -fpass-plugin=/opt/obf/libObfPass.so`:

- **Surviving `-O2` by Construction (`OptimizerLastEP`)**: Passes hook LLVM's `registerOptimizerLastEPCallback` so transformations run *after* `-O2` scalar optimizations (`InstCombine`, `SimplifyCFG`, `GVN`, `SCCP`), guaranteeing deterministic survival into stripped x86-64 machine code while keeping baseline code optimized.
- **4 Parameterizable, Semantics-Preserving IR Passes (`OBF_PASS_REGISTRY` + `TOOLCHAIN_REGISTRY["x86_64_clang18_obfpass"]`)**:
  1. **`mba_sub`**: Mixed Boolean-Arithmetic substitution of integer `add`/`sub`/`xor` instructions using proven algebraic identities (parameterized by seed, application probability, and depth).
  2. **`const_enc`**: Constant obfuscation splitting integer immediates into opaque runtime arithmetic expressions that survive machine lowering.
  3. **`bcf`**: Bogus Control Flow inserting mathematically invariant opaque predicates (e.g., `((x * (x + 1)) & 1) == 0` / quadratic residues) paired with dead bogus blocks.
  4. **`cff`**: Control-Flow Flattening transforming multi-block CFGs into a state-variable `switch` dispatcher loop.
- **Backward Compatibility & Hybrid Progression**: Blue can submit either Level-1 hand-written C (`c_code`, `toolchain="x86_64_clang"`) or Level-2 structured JSON (`pass_pipeline: PassPipelineSpec`, `toolchain="x86_64_clang18_obfpass"`), both verified through the identical differential `.so` harness, ASan/UBSan check, `.text`/runtime budget caps, and collapse checks. Optional third-party plugins (e.g., `und3ath/xollvm` Apache-2.0 or held-out research-only `Tigress`) snap cleanly into `TOOLCHAIN_REGISTRY`.

### 3.2 Offline Red RE Workstation Sandbox (`src/obf_re_rl/verifier/red_tools.py`)

Rather than shipping heavyweight JVM Ghidra Headless (10–30 s cold boot, 1+ GB RAM) or `gdb` (`ptrace` blocked under `cap_drop: [ALL]`), `Dockerfile.verifier` bakes a lean, native, **sub-500 ms** offline RE workstation running cleanly under `--network none --read-only --cap-drop ALL --security-opt no-new-privileges:true` as non-root `uid 10001`:

- **Pre-Baked Native/Python RE Stack**: `binutils` (`objdump`, `readelf`, `nm`, `strip`), `radare2` + `r2pipe` (strictly launched with `-e cfg.sandbox=true` to disable shell escapes, plus native C++ `r2ghidra` decompiler when present with graceful `pdc`/`pdf` + `objdump` fallback reported in `/health`), `capstone` (x86-64 decoding), `unicorn` (userspace QEMU-TCG emulation with hard instruction `count` caps — zero `ptrace` required), and `z3-solver` (bitvector SMT equivalence and MBA simplification).
- **Persistent Session Workspace (`libobf.so`, `abi.h`, `notes.md`, `draft.c`)**:
  - `libobf.so` and `abi.h` are mounted strictly read-only.
  - `notes.md` and `draft.c` act as bounded (`<= 256 KiB` each) persistent session scratch files that survive across turns inside the session's ephemeral `/tmp/red_sess_*` directory: `run_python_analysis` can read/write `notes.md` and `draft.c` without weakening kernel `seccomp-bpf` (flushed back to the trusted parent over a dedicated pipe fd on clean exit, while all other path writes are still blocked with `PermissionError`), `compile_and_check_c` persists every tested draft to `draft.c`, and `inspect_binary` supports `mode="notes"|"draft"`. All session files are destroyed atomically on submit or TTL expiry.
- **Wall-Clock Deadline Governance (No Toy 4-Step / 8-Probe Handcuffs)**:
  - Sessions are governed primarily by their difficulty-scaled wall-clock `time_budget_sec` (`240s` / `420s` / `600s` / `900s`), with generous safety limits (`max_steps=32`, `probe_budget=64`) and per-command CPU/RAM timeouts.
  - Once `remaining_sec <= 0`, new analysis tool calls are rejected with `time_expired=True` and `in_grace_window=True`, while `/v1/session/red/submit` and `submit_final_c` remain open throughout the `+30s` grace window so the agent (or the harness's grace-period auto-submit) can always ship its best verified `draft.c`.
- **5 Verifier Sandbox Tools (`RED_TOOL_REGISTRY`) + 6th Agent Meta-Tool (`compact_context`)**:
  1. **`inspect_binary`**: Read-only static inspection (`disasm`, `cfg`, `sections`, `rodata`, `symbols`, `decompile`, `summary`, `notes`, `draft`) strictly on the session workspace.
  2. **`run_python_analysis`**: Executes Red-synthesized Python 3.12 scripts (`capstone`, `unicorn`, `z3` pre-imported; `LIBOBF_BYTES`, `ABI_H`, `NOTES_MD`, `DRAFT_C` exposed) inside a kernel `seccomp-bpf` + `rlimit` + wall-clock-timeout child process (stdout truncated to `<= 16 KiB`).
  3. **`probe_emulate`**: Executes/emulates `target_fn` inside `libobf.so` on concrete hex-encoded inputs (or Unicorn register args) with hard instruction & timeout bounds.
  4. **`compile_and_check_c`**: Persists `draft.c`, compiles with `clang -O2` (with full static + artifact anti-cheat), returns real compiler diagnostics/warnings + `.text` compression ratio + concrete human-readable input/output mismatch counterexamples strictly against `libobf.so` (never leaking `liborig.so` or hidden fuzz), and tracks the session's `best_draft_status`.
  5. **`submit_final_c`**: Terminates the session, cleans up the ephemeral `/tmp` workspace, and grades clean C authoritatively against hidden perturbed `liborig.so`.
  6. **`compact_context`** *(agent-side meta-tool in `orchestrator/prompts.py` + `orchestrator/agent_harness.py`, zero sandbox cost)*: Folds older verbose turns into a canonical `<compacted_working_memory>` checkpoint preserving pinned `abi.h`, binary digest, persistent `notes.md`, latest verified `draft.c`, confirmed invariants, and live remaining clock.

### 3.3 Three Portable Docker Runtime Modes

1. **Localhost HTTP Service Mode** (`docker compose up verifier`): FastAPI/Uvicorn bound strictly to `127.0.0.1:8787` (optional `OBF_RE_RL_TOKEN` / `X-Verifier-Token`).
2. **Air-Gapped Unix Socket Mode** (`docker compose --profile airgap up verifier-airgap`): `network_mode: none` serving HTTP over a bind-mounted Unix Domain Socket (`--uds /run/verifier/verifier.sock`).
3. **Air-Gapped One-Shot Job / Selftest Mode** (`--profile job` / `--profile test`, `network_mode: none`): Processes JSONL batches or runs the full offline selftest (including LLVM-18 passes, Red workstation sandbox, and adversarial escape tests) with zero sockets.

---

## 4. Real Open-Source C Corpus & Anti-Memorization Design

Synthetic toy functions fail to teach realistic reverse engineering, whereas unmodified GitHub functions suffer from pre-training memorization:

1. **Curated Real C Corpus (`src/obf_re_rl/corpus/manifest.yaml`)**: 7 self-contained tasks across 5 permissive-licensed, zero-dependency C libraries pinned by exact commit and SHA-256 checksum: `miniz` (MIT), `SipHash` (CC0-1.0), `cJSON` (MIT), `picohttpparser` (MIT), and `tiny-AES-c` (Unlicense).
2. **Self-Contained Function Slicing (`slicer.py`)**: Extracts 20–120 line self-contained functions with clean C ABI headers (`target_fn`) and structured unit/edge/fuzz harnesses.
3. **Seeded Semantic Perturbation (`perturb.py`)**: Before each episode, the verifier applies deterministic, seeded AST/token perturbations (`PerturbationSpec`) to magic constants, prime multipliers, bit-shift widths, loop thresholds, or operator/struct parameters, validating the perturbed build with ASan/UBSan and compiling `liborig.so` from `perturbed_c_code`.
4. **Anti-Memorization Guarantee**: Unmodified upstream source fails differential verification against `liborig.so`, forcing both Blue and Red to operate on the exact episode-specific semantics.

---

## 5. Anti-Cheating, Time-Budgeted Workstation Loop & Context Compaction

### 5.1 Layered Anti-Cheat Gates (`ANTICHEAT_REGISTRY` in `scoring.py`)

Before and after compilation, candidate C code and artifacts are screened (`failure_category="anti_cheat"`, reward `-2.0`) against both v1 and tool-era exploits:
- **Static C Source Bans (v1)**: Inline assembly (`asm`, `__asm`, `__asm__`), `#pragma` and attribute smuggling (`constructor`, `destructor`, `alias`, `section`, `optnone`), `#include` path traversal or non-allowlisted headers, forbidden process/IO/dynamic symbols (`dlopen`, `dlsym`, `system`, `popen`, `exec*`, `fork`, `socket`, `open`, `mmap`, `syscall`), and non-allowlisted compiler flags.
- **Tool-Era Anti-Cheat Guards (Phase 2)**:
  - **`rodata_bloat_guard`**: Rejects candidates with oversized `.rodata` or `.data` sections (`StaticMetrics.rodata_bytes`) designed to smuggle black-box lookup tables harvested via `probe_emulate`.
  - **`bytecode_smuggling_guard`**: Rejects raw machine-code byte arrays, embedded `.so` dumps, or lifted bytecode blobs smuggled from `libobf.so` into Red's final C source.
  - **Session Sandbox Containment**: Ephemeral Red workspaces mount read-only `libobf.so` + `abi.h` and whitelisted bounded scratchpad files `notes.md` + `draft.c` only; `run_python_analysis` enforces kernel `seccomp-bpf` (blocking network/exec/open/escape), `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, and parent process-group `SIGKILL` watchdogs; `radare2` runs strictly with `-e cfg.sandbox=true`; `probe_emulate` enforces per-call vector caps (`<= 8`) and instruction `count` caps.

### 5.2 Async Multi-Instance Time-Budgeted Agentic Flow (`agent_harness.py`)

Instead of blocking batch-lockstep across tasks (where fast instances idle waiting for slow ones) or artificially capping turns at 4 steps / 4K tokens, `AsyncREAgentRunner` runs **all tasks × `n` parallel instances concurrently via `asyncio`** (`14–28+` independent live RE workstations in flight simultaneously!) driving high-spec GPU continuous batching while local Docker executes sub-500 ms tools asynchronously:

```mermaid
sequenceDiagram
    participant Runner as AsyncREAgentRunner (14-28+ Concurrent Instances)
    participant Ctx as AgentContextManager (64K-128K + Dual-Stage Compaction)
    participant Ver as Local Docker Verifier (Workstation Sandbox)
    participant GPU as High-Spec GPU vLLM (G4 96GB / A100-80GB, 1-3 Engines/GPU)

    Runner->>Ver: POST /v1/session/red/start (auto difficulty_tier + wall-clock time_budget_sec)
    Ver-->>Runner: StartRedSessionResponse (libobf.so, abi.h, deadline_at, workspace_files)
    loop While remaining_sec > 0 (safety max_steps=32) until submit_final_c
        Ctx->>Ctx: Prepend [WORKSTATION CLOCK: rem/budget (% left) | Context tok | Workspace | Best draft]
        opt Context >= compact_trigger_ratio * max_context_tokens
            Ctx->>Ctx: Stage A: Prune bulky old tool outputs (keep last 2 turns verbatim)
            Ctx->>GPU: Stage B (if still high): LLM fold -> <compacted_working_memory> (pin abi.h, notes.md, draft.c)
        end
        Runner->>GPU: Async chat request (timeout <= remaining_sec, full open max_tokens)
        GPU-->>Runner: Reasoning + tool_call (or compact_context)
        alt tool_call == compact_context
            Ctx->>Ctx: Fold older turns -> <compacted_working_memory> (0 sandbox cost)
        else Verifier RE tool (inspect_binary / run_python_analysis / probe_emulate / compile_and_check_c)
            Runner->>Ver: POST /v1/session/red/tool (persists notes.md / draft.c, real clang + diff feedback)
            Ver-->>Runner: RedToolCallResponse (output, elapsed_sec, remaining_sec, workspace_files, best_draft_status)
        end
    end
    Note over Runner,Ver: If clock expires mid-loop, grace-period auto-submit (+30s) ships best verified draft.c
    Runner->>Ver: POST /v1/session/red/submit (destroys session, grades vs hidden liborig.so)
    Ver-->>Runner: VerifyDeobfuscationResponse (SLA pass + wall-clock time-efficiency reward)
```

- **Per-Turn Live Workstation Clock & Adaptive Urgency (`prompts.py`)**: Every turn injects `[WORKSTATION CLOCK: remaining Xs / Ys (P% left) | Difficulty: TIER | Context: U / M tok (C%) | Turn T | Probes left: R/B]` plus `[WORKSPACE: Workspace files: ... | Best draft: ...]`. When `<25%` or `<60s` remains, an explicit `URGENT` directive instructs the model to stop exploratory analysis, verify once if time permits, and call `submit_final_c`.
- **Two Complementary Context Compaction Paths**:
  1. **Agent-Invoked `compact_context`**: Agent explicitly calls `compact_context({"working_memory_summary", "confirmed_facts", "next_hypothesis"})` to fold old raw disassembly/stdout dumps into `<compacted_working_memory>` while keeping pinned `abi.h`, binary digest, `notes.md`, latest verified `draft.c`, and live remaining clock.
  2. **Automatic Dual-Stage Compaction**: When estimated prompt tokens cross `compact_trigger_ratio * max_context_tokens` (e.g. `0.75`), Stage A losslessly prunes bulky raw tool outputs older than the last 2 turns, and Stage B invokes the live LLM (`build_compaction_summarizer_messages`) to synthesize a compact `<compacted_working_memory>` checkpoint before resetting history cleanly and recording the compaction event on `EpisodeRecord`.

### 5.3 Time-Budgeted Cognitive-Economy Reward Shaping (`RewardBreakdown`)

To reward fast, accurate, cleanly deobfuscated C **without penalizing helpful `z3`/`unicorn`/`compile_and_check_c` tool calls**:

- **Hard SLA Gate ($S \in \{0, 1\}$)**: Anti-cheat violation (`-2.0`), compile/crash/sanitizer failure (`-1.0`), differential mismatch (`-1.0 + 0.5 * pass_frac`), `.text`/CFG compression failure (`-0.25`), or Blue collapse/budget failure (`-0.3` / `-0.5`) sets `sla_passed=False`. Efficiency terms are **never** stacked onto SLA failures.
- **Red Passing Reward ($S = 1$)**: Correctness and structural compression strictly dominate, while `efficiency_bonus` uses **`time_efficiency_shaper`** ($E_{\text{time}} = \exp(-0.8 \cdot t_{\text{elapsed}} / T_{\text{budget}})$, falling back to legacy `tool_efficiency_shaper` when `time_budget_sec` is unset):
  $$R_{\text{Red}} = 0.60 + 0.25 \cdot Q_{\text{comp}} + 0.15 \cdot \exp\!\left(-0.8 \cdot \frac{t_{\text{elapsed}}}{T_{\text{budget}}}\right)$$
  Using 6–10 helpful `inspect_binary`/`z3`/`compile_and_check_c` calls inside 20% of the wall-clock deadline incurs **zero tool-count penalty**, while finishing quickly and cleanly wins higher relative advantage inside GRPO/GSPO groups.
- **Coupled Blue Reward**: Rewards SLA-compliant obfuscation that both reduces Red's recovery quality and forces Red to expend wall-clock analysis time and tooling effort ($A_{\text{effort}} = 0.65 (1 - e^{-0.8\,t/T}) + 0.35 (1 - e^{-0.35 C_{\text{tool}}})$) within `.text` (`<= 8x`) and runtime (`<= 10x`) budgets:
  $$R_{\text{Blue}} = 0.25 \cdot R_{\text{solo}} + 0.55 \cdot \bigl(1 - S_{\text{Red}}(0.5 + 0.5 Q_{\text{comp}})\bigr) + 0.20 \cdot A_{\text{effort}}$$

---

## 6. Cloud Compute: High-Spec Max-Context Serving (`G4` 96 GB / `A100-80GB`), Single-GPU Multi-Instance & MoE GSPO

See [`docs/research/large_models_2026.md`](research/large_models_2026.md), [`docs/research/re_and_agentic_models.md`](research/re_and_agentic_models.md), [`docs/research/large_scale_rl_economics.md`](research/large_scale_rl_economics.md), and [`docs/model_survey.md`](model_survey.md) for the complete live-verified Hugging Face audits, VRAM math, and 2,500 CU portfolio economics.

### 6.1 High-Spec Colab Pro+ GPU Tiering, Max Context (64K–128K) & Single-GPU Multi-Instance

| Hardware Profile | Config File | GPU & Usable VRAM | Precision / Max Context | Single-GPU Multi-Instance & Role |
| :--- | :--- | :--- | :--- | :--- |
| `colab_t4_16gb` | `configs/default_t4.yaml` | Tesla T4 (16 GB, Turing `sm_75`) | **FP16 / NF4 / MXFP4 only** (NO native BF16 or FP8 — enforced by `HardwareProfile`); 16K–32K ctx | Low-cost `<=4.5B` dense smoke probing + `openai/gpt-oss-20b` native **MXFP4** (`12.82 GiB`); **no GRPO** |
| `colab_l4_24gb` | `configs/default_l4.yaml` | NVIDIA L4 (24 GB, Ada `sm_89`) | **Native BF16 + FP8 + FA2** / 4-bit QLoRA; **32K–64K ctx** | Compact **4B–14B Dense** probing & QLoRA GRPO (`DeepSeek-R1-0528-Qwen3-8B`, `Qwen3.5-9B`, `Seed-Coder-8B-Reasoning`, `gemma-4-12B-it`, `Qwen3-14B-FP8`) |
| `colab_a100_40gb` / `80gb` | `configs/default_a100.yaml` | NVIDIA A100 (40 / 80 GB, Ampere `sm_80`) | **Native BF16** (no native FP8 Tensor Cores); **64K–128K ctx** on 80 GB | Fallback tier (`fallback_gpu_tier: A100`), 64K–128K continuous batching, and 14B–30B BF16 LoRA |
| **`colab_g4_96gb`** ★ | **`configs/default_g4.yaml`** | **NVIDIA RTX PRO 6000 Blackwell (96 GB ECC GDDR7, `sm_120`, 176 GB DDR5, 1,597 GB/s)** | **Native BF16 + FP8 + FP4** *(keep vLLM KV cache in BF16 on `sm_120`!)*; **64K–131K (128K) max context** | **Flagship Single-GPU Multi-Instance Engine**: (1) **Shared Continuous Batching** (`max_num_seqs=64..128`, `--enable-prefix-caching`): e.g. `Qwen3-Coder-30B-A3B` (`0.094 MiB/tok` KV → 128K ctx takes only ~12 GiB KV, running **32–64 concurrent agent instances** on one card!), `Qwen3.6-35B-A3B` DeltaNet (64K–128K ctx), `Qwen3.8-27B` (64K ctx); (2) **Multi-Engine Packing (`instances_per_gpu: 2..3`)**: launches multiple isolated `vllm serve` processes on disjoint loopback ports (`8001`, `8002`, ...) with split `gpu_memory_utilization` (~`0.44` each for 2× 8B–14B or Red+Blue simultaneously on ONE 96 GB card!) |

### 6.2 Safe Concurrent Multi-Worker & Multiplexed Colab Execution (`colab_backend.py`)

To run high-concurrency async agent sweeps and multi-instance single-GPU serving safely without corrupting local CLI state or leaking CU:
- **Isolated State Configs**: Every concurrent Colab worker passes a dedicated `--config /tmp/colab_worker_<id>.json` so parallel `colab new`/`exec`/`stop` calls never race on `~/.config/colab-cli/sessions.json`.
- **Loopback Multiplexed Serving (Zero Public Ports)**: Persistent background `vllm serve` engine(s) bind strictly to `127.0.0.1:<port>` (disjoint ports `8000+i` when `instances_per_gpu > 1`) and are queried via fast multiplexed async RPC/batch dispatch over `colab exec` — zero public tunnels and zero Colab ToS exposure.
- **Automatic Fallback & Hard CU Guardrails**: Supports `HardwareProfile.fallback_gpu_tier` (e.g., `G4 -> A100`), pre-flight `colab usage` global `max_total_cu` enforcement, and `try...finally: colab stop` teardown.

### 6.3 MoE Split-LoRA GSPO & Multi-Turn Token Masking (`remote_worker/grpo_step.py`)

Scaling from single-turn 4B–8B dense GRPO to **long-context (64K–128K) multi-turn context-compacting agentic trajectories and 30B–35B-A3B Sparse MoEs** relies on five core trainer upgrades:

1. **GSPO Replaces Token-Level GRPO on MoE**: Because ~10% of routed MoE experts flip after a single gradient step, token-level GRPO importance ratios explode. `grpo_step.py` supports **GSPO** (`algorithm="gspo"`, `importance_sampling_level="sequence"`) computing the sequence-level geometric-mean importance ratio over unmasked assistant tokens $M_i$:
   $$s_i(\theta) = \exp\!\left(\frac{1}{|M_i|}\sum_{t \in M_i} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)$$
   with mandatory tight GSPO clip bounds (**`eps_low = 3e-4`, `eps_high = 4e-4`** — auto-enforced by `RolloutBatch`), **frozen MoE routers (`freeze_routers=True`)**, **`aux_loss_coef=0.0`**, **DAPO zero-variance group filtering**, **Dr.GRPO length-bias normalization**, and `adamw_8bit`.
2. **Unsloth Split-LoRA (BF16) for MoE**: Standard PEFT materializes `B @ A.T` across all $E$ experts (+56–66 GiB instant OOM), and BnB 4-bit QLoRA does not cleanly support `transformers v5` 3D packed expert tensors (`gate_up_proj`). On `G4` (96 GB), **BF16 Unsloth Split-LoRA** fits `Qwen3-Coder-30B-A3B` (~63–72 GiB) and `Qwen3.6-35B-A3B` (~76–84 GiB) comfortably while matching rollout and learner precision in BF16 (eliminating FP8↔BF16 routing drift).
3. **512-Token Chunked Masked `lm_head` Projection (Fixes the 32 GiB Logit OOM Bomb)**: Materializing full-sequence `shift_logits.float()` + `log_softmax` at long contexts on 248K–262K vocabularies (`Qwen3.5/3.6`, `Gemma 4`) spikes **30–32 GiB** for a single trajectory. Computing `lm_head` log-probs in **`chunk_size_tokens=512`** chunks strictly over `assistant_token_mask == 1` indices keeps peak logit memory **< 1.2 GiB** while matching dense `log_softmax` to `< 1e-5`.
4. **Strict `<tool_response>` & Compaction-Checkpoint Masking in BOTH Policy Gradient & KL Loss**: Prompt tokens, live `[WORKSTATION CLOCK: ...]` headers, `<compacted_working_memory>` checkpoints, and all local Docker tool outputs (`<tool_response>...</tool_response>`) receive `assistant_token_mask = 0` and contribute **zero policy gradient and zero KL penalty**, preventing the policy from wasting capacity predicting hex dumps or suffering KL explosions on variable tool outputs.
5. **Fully Asynchronous Multi-Instance Continuous Batching**: Persistent high-spec `vLLM` serving (`--enable-prefix-caching`, `max_num_seqs=64..128`, BF16 KV cache on `G4`) stays saturated across `14–64` concurrent async RE agent instances while the local Docker pool executes `< 500 ms` tool calls without ever stalling fast tasks behind slow ones.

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
  max_model_len: 131072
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

| Registry (`obf_re_rl.registry`) | Subsystem Owner | Built-In Plugins | Future Drop-In Extensions |
| :--- | :--- | :--- | :--- |
| `PERTURBER_REGISTRY` | `corpus/perturb.py` | Constant, multiplier, bitshift & threshold mutators | Tree-sitter AST rewriters, struct-layout randomizers |
| `TOOLCHAIN_REGISTRY` | `verifier/compiler.py`, `verifier/llvm_passes/` | `x86_64_clang`, **`x86_64_clang18_obfpass`** | `x86_64_xollvm`, `x86_64_tigress`, `aarch64_clang`, `riscv64_clang` |
| `OBF_PASS_REGISTRY` | `verifier/llvm_passes/` | **`mba_sub`**, **`const_enc`**, **`bcf`**, **`cff`** | `split_bb`, `vm_virtualize`, `adec`, `shield`, custom Level-3 synthesized passes |
| `SANDBOX_REGISTRY` | `verifier/sandbox.py`, `verifier/red_tools.py` | `seccomp_rlimit`, **`red_re_tool_sandbox`** (wall-clock deadline + `+30s` grace + persistent `notes.md`/`draft.c`) | `qemu_user`, `unicorn_arm64`, warm `angr` SAILR daemon |
| `RED_TOOL_REGISTRY` | `verifier/red_tools.py` | **`inspect_binary`**, **`run_python_analysis`**, **`probe_emulate`**, **`compile_and_check_c`**, **`submit_final_c`** *(+ client meta-tool `compact_context`)* | `cobra_mba_simplify`, `angr_slice`, `binary_diff` |
| `ANTICHEAT_REGISTRY` | `verifier/scoring.py` | Inline `asm`, `#include`, forbidden symbol, attr bans + **`rodata_bloat_guard`**, **`bytecode_smuggling_guard`** | AST VM-transliteration detector, entropy fingerprint checks |
| `REWARD_METRIC_REGISTRY` | `verifier/scoring.py` | SLA gate, `-O2` collapse, `.text`/runtime budget, Red compression + **`time_efficiency_shaper`** (`elapsed_sec/time_budget_sec`), `tool_efficiency_shaper`, `blue_anti_tool_strength` | Coverage-guided `Decompile-Diverge` fuzz score |
| `INFERENCE_BACKEND_REGISTRY` | `cloud/` | `colab` (w/ `G4` 64K–128K + `instances_per_gpu` multi-engine packing + isolated `--config`), `openai_compat`, `mock` (w/ async agentic & `compact_context`) | `modal`, `runpod`, `sglang_native`, `litellm` |
| `TRAINER_BACKEND_REGISTRY` | `cloud/` | `colab_grpo` (w/ **MoE GSPO**, chunked masked `lm_head`, tool/compaction masking, `arch_mods`), `noop`, `mock` | `ray_verl`, `modal_gspo`, `dpo`, `opd` |
| `ARCH_MOD_REGISTRY` | `cloud/arch_mods/` | **`special_tokens_resize`**, **`identity_block_expansion`**, **`moe_shared_expert_adapter`**, **`rope_yarn_scale`** | Custom attention sinks, auxiliary value/verifier heads, dual-stream ASM encoders |
| `PROMPT_STRATEGY_REGISTRY` | `orchestrator/prompts.py` | `default`, `spark`, `qwen3`, `deepseek_r1`, `gemma`, `phi4`, `llm4decompile`, `gemma4`, `qwen3_coder`, `gpt_oss` (all w/ live `[WORKSTATION CLOCK]` & `compact_context`) | Any new model chat template, XML/JSON tool parser, or reasoning-effort wrapper |
| `WORKFLOW_REGISTRY` | `orchestrator/loop.py`, `orchestrator/agent_harness.py` | `probe`, `self_play`, **`agentic_re_probe`**, **`agentic_self_play`** (backed by `AsyncREAgentRunner` + `AgentContextManager`) | `hall_of_fame_league`, `teacher_rft_distill`, `curriculum_pass_league` |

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
