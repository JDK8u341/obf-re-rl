# `obf-re-rl` Architecture

> **Portable, model-agnostic Reinforcement Learning self-play framework and 3-Mode Heuristic Adversarial Binary Obfuscation & Reverse-Engineering Toolchain (`OBF-BLUE-MONSTER` ↔ `OBF-RED-MONSTER`) on real open-source C projects.**
> **Repository**: <https://github.com/JDK8u341/obf-re-rl> · **License**: Apache-2.0 · **Roadmap**: [`docs/roadmap.md`](roadmap.md) · **Evidence**: [`docs/evidence/README.md`](evidence/README.md)

---

## 1. Design Principles & Strict Separation of Concerns

`obf-re-rl` enforces a hard architectural boundary between **local deterministic verification / offline RE tool execution** and **cloud GPU model compute**:

1. **Cloud = Model Compute & Customizable Post-Training Only**: Only LLM inference (single-turn or batched multi-turn rollouts, concurrent multi-tier probing, turnkey frontier API evaluation via `eval-frontier-api`) and GPU RL/post-training updates (**MoE Split-LoRA GSPO / SAPO / Seq-CISPO**, segmented compaction loss, Train-only HDPO/DualOPSD, Off-Policy TIS, + **deep architecture customization via `ARCH_MOD_REGISTRY` & fail-closed `state.py`**) run in the cloud — via Google Colab Pro+ (`T4` / `L4` / **`G4` 96 GB Blackwell** / `A100`, with persistent single-`G4` in-place `Rollout -> Stop vLLM -> Train -> Reload`), any OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama), or external frontier APIs.
2. **Local Docker = Complete Verification, 9-Pass LLVM-18 v0.4 Plugin, 0-CU CFG Profiler, TSan & Offline RE Tool Sandbox**: Triple-disjoint open-source C corpus caching + physical `final_held_out` lockout, function slicing, AST/token semantic perturbation, `clang -O2` compilation + **out-of-tree LLVM-18 v0.4 New-Pass-Manager 9-pass obfuscation plugin (`libObfPass.so`)** + **0-CU LLVM-18 IR/CFG profiler (`cfg_profiler.py`)**, symbol stripping, `objdump` disassembly, the **ephemeral offline Red RE tool sandbox** (`radare2`, optional `r2ghidra`, `capstone`, `unicorn`, `z3-solver`), offline `seccomp-bpf`/`rlimit` differential `.so` testing (ASan/UBSan + multi-threaded **TSan `runner-v4`**), anti-cheat & scaled `.rodata`/bytecode-smuggling screening, and cognitive-economy reward scoring live strictly inside a portable, air-gapped Docker container (`docker/Dockerfile.verifier`).
3. **Model, GPU & Architecture Agnosticism + 3-Mode Production Toolchain**: Any 1.5B–36B+ dense, hybrid (Gated DeltaNet / SWA), or sparse MoE open-weight model can be swapped via YAML config, deeply customized via **9** `ARCH_MOD_REGISTRY` plugins (including zero-plugin native `vllm v0.34.0` `ARCH-1+`..`ARCH-5`), and deployed through the **3-Mode Heuristic Adversarial Toolchain** (`re`/`deobfuscate`, `obfuscate --mode standard`, `obfuscate --mode boost|adversarial|hybrid`).
4. **Zero Information Leakage**: Cloud workers and the ephemeral Red tool sandbox **never** receive `liborig.so`, unperturbed or perturbed ground-truth C source, corpus manifests, or verifier hidden fuzz vectors — Red's sandbox contains **only** stripped `libobf.so` and `abi.h`, `final_held_out` is physically locked behind `OBF_RE_RL_ALLOW_HELD_OUT=1` + SHA-256 lockfile, and final grading always evaluates clean recovered C from scratch against the unseen perturbed `liborig.so`.

### System Topology

```mermaid
flowchart LR
    subgraph LocalHost["Local Host / Portable Docker Environment (0 CU, Air-Gap Capable)"]
        direction TB
        Orch["Orchestrator & 3-Mode Toolchain<br/>(obf_re_rl.orchestrator + toolchain.py:<br/>re / obfuscate standard & boost / eval-frontier-api /<br/>S0->S2 curriculum / PSRO-PAIRED)"]
        subgraph DockerVerifier["Docker Verifier Container (network_mode: none, read_only, cap_drop: ALL, uid 10001)"]
            Corpus["Triple-Disjoint Real C Corpus<br/>(train/val + locked final_held_out)<br/>+ Seeded AST Perturber + 0-CU cfg_profiler.py"]
            BluePipe["Blue Compiler & LLVM-18 v0.4 9-Pass NPM Plugin<br/>(mba_sub, const_enc v2, bcf alloca, cff mba_state,<br/>ind_br, bb_split, inst_sub poly_mba, opaque_loop, stack_alias)"]
            RedTools["Ephemeral Offline Red RE Tool Sandbox<br/>(read-only libobf.so + abi.h; notes.md/draft.c;<br/>r2 / capstone / unicorn / z3; 10 vis vecs; <=16 probes)"]
            Sandbox["Authoritative Verifier Zone<br/>(seccomp-bpf + rlimit runner-v4 vs unseen liborig.so<br/>+ ASan/UBSan + Multi-Threaded TSan + 48/100 Fuzz)"]
            Score["Anti-Cheat Gate + Scaled Bytecode Guard +<br/>Verbatim Cognitive-Economy Scorer (scoring.py)"]
            API["Verifier HTTP API<br/>(/health, /v1/corpus/* [split/403 lock], /v1/verify/*,<br/>/v1/score/episode, /v1/session/red/*)"]
            Corpus --> BluePipe --> Sandbox --> Score --> API
            BluePipe -. "stripped libobf.so + abi.h only" .-> RedTools
            RedTools -->|"final clean C"| Sandbox
            RedTools <--> API
        end
        Orch <-->|"Strict Pydantic v2 JSON<br/>(protocol.py, extra=forbid)"| API
    end

    subgraph CloudGPU["Cloud GPU & Frontier API Layer (Persistent Single-G4 + 2xL4 Harvesters / OpenAI-Compat / Frontier API)"]
        direction TB
        Infer["Persistent vLLM v0.34.0 / Frontier API Worker<br/>(serve_vllm.py --stop <500 MiB, qwen3_5_mtp, XGrammar)"]
        ArchMod["ARCH_MOD v2 Engine (9 Plugins + state.py)<br/>(ARCH-1+..5, disable_arch_mods KL, Fair Cast BF16)"]
        RL["Frontier Multi-Turn RL Trainer (grpo_step.py)<br/>(SAPO/GSPO/Seq-CISPO, trajectory_segments, DualOPSD, TIS)"]
        ArchMod --> RL
    end

    Orch -->|"Prompts / Multi-Turn Tool Trajectories"| Infer
    Infer -->|"Completions / Tool Calls + Telemetry"| Orch
    Orch -->|"Locally-Scored RolloutBatch<br/>(trajectory_segments + masks)"| RL
    RL -->|"LoRA + arch_mods_weights.pt + SHA-256 manifest"| Orch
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
- **Corpus, Triple-Disjoint Splits & Perturbation**: `CorpusSplit = Literal["train", "val", "final_held_out"]`, `TaskSummary` & `TargetFunctionSpec` (with `ground_truth_c_code`, `split`, `repo_group`, `author_group`, `algorithm_family`, `base_function`, `tags`, and 33-key `cfg_profile`), `SampleTaskRequest` (`split`, `exclude_splits`, `tag`), `PerturbationSpec`, `PerturbationEdit`, `TestVector`, `StaticMetrics` (including `rodata_bytes`), `AntiCheatReport`, plus `SelfPlayConfig`'s hard `_forbid_final_held_out_splits` validator refusing `final_held_out` during any training run.
- **Difficulty-Aware Wall-Clock Time Budgets (`TimeBudgetPolicy`, `DifficultyTier`)**:
  - `DifficultyTier = Literal["easy", "medium", "hard", "extreme"]` and `TimeBudgetPolicy` ([`protocol.py:121–152`](../src/obf_re_rl/protocol.py#L121-L152)) replace artificial tiny step/4K token caps with real-world, complexity-scaled wall-clock deadlines (`estimate_task_time_budget` over `text_bytes`, `disasm_lines`, `cfg_blocks`, `size_ratio`):
    - **`easy`** (`<150` asm lines, `<=768 B`, `<=24` blocks): `240s` (4 min)
    - **`medium`** (`150–650` asm lines, `<=3072 B`, `<=80` blocks): `420s` (7 min)
    - **`hard`** (`650–1800` asm lines / full 4-pass to 9-pass CFF+MBA+IndBr, `<=10240 B`, `<=220` blocks, or `size_ratio >= 3.5`): `600s` (10 min)
    - **`extreme`** (`>1800` asm lines / `>10240 B` / `>220` blocks / `size_ratio >= 6.0`): `900s` (15 min)
  - Explicit `time_budget_sec` / `difficulty_tier` overrides are always honored; `max_steps` defaults to `DEFAULT_RED_MAX_STEPS = 32` (up to `256`), `probe_budget` defaults to `64` (up to `256`), and every session receives a `+30s` (`DEFAULT_RED_SUBMIT_GRACE_SEC`) grace submission window after wall-clock expiry so verified C drafts are never lost.
- **Blue Level-1 & Level-2 Submissions (9 Passes, `MAX_PIPELINE_STEPS = 12`)**:
  - `ObfPassStep(name, enabled=True, params={}, region="all", stage=None)` (`ObfPassRegion = Literal["all", "non_loop", "loops_only", "entry_only"]`, `ObfPassStage = Literal["pre_o2", "optimizer_last"]`) and `PassPipelineSpec(passes, seed=0, max_text_ratio=8.0, pipeline_stage="optimizer_last", toolchain=None)` (`PipelineStage = Literal["pre_o2", "post_o2", "optimizer_last", "dual_stage"]`; up to `12` enabled passes from the 9-tuple `SUPPORTED_OBF_PASSES`).
  - `ObfuscationSubmission` preserves `c_code` (Level-1 hand-written C) while adding optional `pass_pipeline: PassPipelineSpec | None = None` (Level-2 pass composition; `c_code` defaults to `""` when submitting a pure pipeline).
- **Red Submissions, Verification & Time-Budgeted Workstation Telemetry**:
  - `StartRedSessionRequest` / `StartRedSessionResponse`, `RedToolCallResponse`, `SubmitRedSessionRequest`, `DeobfuscationSubmission`, `VerificationResult`, `RolloutSample`, and `EpisodeRecord` carry `difficulty_tier`, `time_budget_sec`, `elapsed_sec`, `remaining_sec`, `submit_grace_sec`, `in_grace_window`, `time_expired`, `workspace_files`, `best_draft_status`, `compaction_count`, `compaction_events`, and `auto_submitted` alongside `tool_steps`, `tool_cost`, and `tool_trace`.
  - `RewardBreakdown` carries `efficiency_bonus` driven by wall-clock time efficiency (`time_efficiency_shaper`) alongside `functional_score`, `adversarial_score`, `complexity_score`, `budget_penalty`, `anti_cheat_penalty`, and `format_penalty`.
- **Hardware, Colab `G4`, Single-Session Reuse & Curriculum Config**:
  - `GPUTier` includes **`"G4"`** (Colab Pro+ 96 GB Blackwell); `QuantizationMode` includes **`"fp8"`**, **`"mxfp4"`**, and **`"awq"`**; `ModelSpec` adds `served_model_name` and `lora_module_name`; `ColabBackendConfig` adds `reuse_session_for_training`, `vram_release_threshold_mib`, `use_vllm_sleep_mode`, and `max_503_retries`; `CurriculumConfig` / `CurriculumStageConfig` govern `S0 -> S1 -> S2` promotion.
- **Deep Post-Training Architecture Customization**:
  - `ArchModSpec(name, enabled=True, params={})` on `ModelSpec.arch_mods`.
  - `ArchModReport(name, applied, added_params=0, trainable_params=0, identity_verified=False, details={})` populates canonical `ARCH_MOD_REPORT_DETAIL_KEYS = ("logits_identity_verified", "prob_distribution_identity_verified", "max_logit_diff", "max_prob_diff", "new_token_prob_mass", "weights_sha256")`.
- **Multi-Turn Segmented RL (`SUPPORTED_RL_ALGORITHMS` — 8 Algorithms)**:
  - `RolloutSample` includes `split`, `privileged_reference_c` (strictly forbidden unless `split == "train"`!), `suffice_windows`, `segment_weighting` (`"token_proportional"` | `"uniform"`), `turns`, `assistant_token_mask`, `action_token_spans`, `tool_steps`, `tool_cost`, `difficulty_tier`, `time_budget_sec`, `elapsed_sec`, `compaction_count`, and `metadata["trajectory_segments"]`.
  - `RolloutBatch` and `TrainStepResult` enforce validated `algorithm` across all **8** `SUPPORTED_RL_ALGORITHMS` (`grpo`, `gspo`, `dapo`, `dr_grpo`, `sapo`, `seq_cispo`, `sft`, `dpo`), refuse `final_held_out` or non-train `privileged_reference_c`, auto-resolve `gspo`/`seq_cispo` to `importance_sampling_level="sequence"` (`eps_low=3e-4`, `eps_high=4e-4`), and carry `freeze_routers`, `aux_loss_coef`, `filter_zero_variance_groups`, `length_norm_mode`, `chunk_size_tokens=512`, `mask_tool_tokens=True`, and `peak_vram_gb`.

### Local Docker Verifier HTTP API (`VERIFIER_ENDPOINTS`)

| Method | Endpoint Key | Path | Request Model | Response Model | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `health` | `/health` | — | `HealthResponse` | Liveness, offline status, `clang`/`objdump` versions, `registered_plugins` (all 12 registries), and `available_tools` (`r2`/`r2ghidra`/`capstone`/`unicorn`/`z3`/LLVM plugin) |
| `GET` | `list_tasks` | `/v1/corpus/tasks` | — | `ListTasksResponse` | Enumerate sliced open-source C targets (`TaskSummary`) with `split`, `exclude_splits`, and `tag` query filtering (`final_held_out` raises `HTTP 403` unless `OBF_RE_RL_ALLOW_HELD_OUT=1`) |
| `POST` | `sample_task` | `/v1/corpus/sample` | `SampleTaskRequest` | `SampleTaskResponse` | Sample a target function (`split`/`exclude_splits`/`tag`, `HTTP 403` held-out lockout) and optionally apply seeded semantic perturbation |
| `POST` | `verify_obfuscation` | `/v1/verify/obfuscation` | `VerifyObfuscationRequest` | `VerifyObfuscationResponse` | Verify Blue Level-1 C **or** Level-2 `PassPipelineSpec`, compile/strip/disassemble, return `VerificationResult` + solo `RewardBreakdown` |
| `POST` | `verify_deobfuscation` | `/v1/verify/deobfuscation` | `VerifyDeobfuscationRequest` | `VerifyDeobfuscationResponse` | Verify Red candidate C against perturbed `liborig.so`, score compression & time-budgeted reward + coupled Blue reward |
| `POST` | `score_episode` | `/v1/score/episode` | `ScoreEpisodeRequest` | `ScoreEpisodeResponse` | Compute coupled adversarial `(blue_reward, red_reward)` |
| `POST` | `red_session_start` | `/v1/session/red/start` | `StartRedSessionRequest` | `StartRedSessionResponse` | Provision an ephemeral offline RE workstation containing read-only `libobf.so` + `abi.h` (and writable scratch `notes.md`/`draft.c`); auto-compute `difficulty_tier` & wall-clock `time_budget_sec` (+30s submit grace) |
| `POST` | `red_session_tool` | `/v1/session/red/tool` | `RedToolCallRequest` | `RedToolCallResponse` | Execute one bounded RE tool call (`inspect_binary`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c`) while enforcing the session's wall-clock deadline; return truncated output, `elapsed_sec`, `remaining_sec`, `time_expired`, `in_grace_window`, `workspace_files`, and `best_draft_status` |
| `POST` | `red_session_submit` | `/v1/session/red/submit` | `SubmitRedSessionRequest` | `VerifyDeobfuscationResponse` | Accepted up through `deadline + submit_grace_sec`; destroys the ephemeral session directory and runs authoritative grading of `recovered_c_code` against hidden perturbed `liborig.so` with time-efficiency reward breakdown |

---

## 3. Portable Docker Verifier: Level-2 LLVM-18 Blue ↔ Real RE Workstation Red

Research across 2024–2026 RE benchmarks (`Decompile-Diverge`, `AutoDecompiler`, `SRE-Bench`, `CyberBinGym`, `NDSS BAR 2026`; detailed in [`docs/research/re_agent_and_toolchains.md`](research/re_agent_and_toolchains.md)) establishes that pure single-shot static decompilation hits an irreducible ceiling under real binary protections (algebraic MBA, CFG flattening, opaque predicates, custom VMs), whereas **tool-augmented multi-turn RE** (System-1 visual intuition + System-2 `r2`/`capstone`/`unicorn`/`z3` script synthesis + real compiler/diff iteration) paired with **real compiler pass pipelines** unlocks transferable reverse-engineering skill.

### 3.1 Blue Level-2 LLVM-18 v0.4.0 9-Pass NPM Plugin & 0-CU CFG Profiler (`src/obf_re_rl/verifier/`)

Hand-written C obfuscations (Level 1) suffer high syntax/UB failure rates and frequently collapse under `clang -O2` canonicalization. `obf-re-rl` ships a clean, fork-free, Apache-2.0 **LLVM-18 v0.4.0 New-Pass-Manager (NPM) C++ plugin** ([`ObfPassPlugin.cpp`](../src/obf_re_rl/verifier/llvm_passes/ObfPassPlugin.cpp)) built out-of-tree against Ubuntu 24.04 `llvm-18-dev` and loaded via `clang -O2 -fpass-plugin=/opt/obf/libObfPass.so`, paired with a **0-CU pure-Python LLVM-18 IR/CFG profiler** ([`cfg_profiler.py`](../src/obf_re_rl/verifier/cfg_profiler.py)):

- **Thread-Safety (TSan-Clean), Determinism & `-O2` Survival**:
  - Eliminated the legacy module-global `.obf.sink` data race by replacing it with a lazy Entry-block static `AllocaInst(i64)` (`obf.sink`, `0` mutable globals; `nm -a` confirms `0` `.obf.sink` symbols).
  - `isEligibleFunction` skips sanitizer/runtime helpers (`tsan.`, `__tsan`, `msan.`, `lsan.`, `hwasan.`, `__llvm_`, `.text.startup`), `.obf.keys` normalizes module IDs via `llvm::sys::path::filename` for bit-identical cross-directory builds, and `CreateFreeze` protects poison/undef PHI paths.
  - Supports `pipeline_stage` in `optimizer_last` (surviving `-O2`), `pre_o2`, or **`dual_stage`**, per-step **`region`** targeting (`all`, `non_loop`, `loops_only`, `entry_only`), up to **`MAX_PIPELINE_STEPS = 12`** ordered steps, and **strictly ZERO SRE-Bench §B.8 anti-agent text notices**.
- **All 9 Registered Thread-Safe IR Passes (`OBF_PASS_REGISTRY` / `PASS_SCHEMAS` in [`llvm_passes/__init__.py`](../src/obf_re_rl/verifier/llvm_passes/__init__.py))**:
  1. **`mba_sub`**: Mixed Boolean-Arithmetic substitution of integer `add`/`sub`/`xor`/`and`/`or` (`prob`, `depth=1..3`, `opaque_zero=0|1`).
  2. **`const_enc`** *(v2)*: Constant obfuscation (`mode=classic|affine`, `arg_mix=0|1`, `steps=1..6`, `min_abs`) splitting immediates into runtime arithmetic expressions.
  3. **`bcf`**: Thread-safe Bogus Control Flow using Entry-block stack `alloca` opaque predicates (`prob`, `junk=1..24`, `loop=0|1`).
  4. **`cff`**: Control-Flow Flattening with optional MBA-coupled state transitions (`min_blocks`, `max_blocks`, `split_straight=0|1`, **`mba_state=0|1`**).
  5. **`ind_br`**: Key-encrypted PC-relative `i32` jump tables (`targets=all|cond|switch`, **`key_per_edge=0|1`**, `max_sites=1..512`) emitting `0` added `RELA`/`TEXTREL`/`INIT*` relocations on GNU `ld` and `ld.lld` while blinding `radare2` CFG recovery (`19..37 -> 1..2` basic blocks).
  6. **`bb_split`**: Basic-block splitting, shuffling, and opaque guards (`max_splits=1..6`, `min_insts=2..32`, `shuffle=0|1`, `opaque_guard=0|1`, `max_blocks`).
  7. **`inst_sub`** *(v2)*: Instruction substitution (`mode=affine|mba3|poly_mba|cmp|all`, `ops`), including bijective Hensel-lifted permutation polynomials (**`poly_mba`**: $P(x) = (a_2 x^2 + a_1 x + a_0) \bmod 2^w$) defeating linear `MBA-Blast`/Z3 simplification with `0` `nsw`/`nuw` UB.
  8. **`opaque_loop`**: Semantics-preserving opaque loop wrappers (`rounds=1..4`, `max_loops=1..12`, `allow_nested=0|1`, typically targeted to `region="non_loop"`).
  9. **`stack_alias`**: Apache-2.0 `Polaris-Obfuscator`-inspired Entry-block `alloca [slots x i64]` (`slots ∈ {4,8,16}`, `decoy_reads=0..4`, `max_sites=1..256`, `0` globals -> TSan-clean & CFF-composable) inflating dynamic backward slices past `BinMirror`'s 300–500 instruction cliff.
- **5 Built-In Reference Pipelines (`BUILTIN_PIPELINES`)**: `s1_light_2pass`, `s2_4pass_combo`, `s3_8pass_canonical`, `s3_dual_stage`, and **`s4_9pass_anti_frontier`** (all 9 passes firing within `.text <= 8.0×` and `rt <= 10.0×` SLA).
- **0-CU LLVM-18 IR/CFG Profiler (`cfg_profiler.py`)**: Parses textual `.ll` emitted by `clang -O2 -S -emit-llvm` plus ELF `StaticMetrics` with zero `opt-18`/`llvmlite` dependencies (Docker Stage-2 compatible), emitting **33 canonical keys** (`10` mandatory + `23` extended) and sanitized `<cfg_profile>...</cfg_profile>` XML to condition `OBF-BLUE-MONSTER`.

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
  4. **`compile_and_check_c`**: Persists `draft.c`, compiles with `clang -O2` (with full static + artifact anti-cheat), evaluates **`DEFAULT_CHECK_VISIBLE_VECTORS = 10` stratified visible vectors** strictly disjoint from the `48`/`100` salted hidden fuzz suite (with optional multi-threaded TSan passthrough), returns real compiler diagnostics/warnings + `.text` compression ratio + concrete human-readable input/output mismatch counterexamples strictly against `libobf.so`, and tracks the session's `best_draft_status`.
  5. **`submit_final_c`**: Terminates the session, cleans up the ephemeral `/tmp` workspace, and grades clean C authoritatively against hidden perturbed `liborig.so`.
  6. **`compact_context`** *(agent-side meta-tool in `orchestrator/prompts.py` + `orchestrator/agent_harness.py`, zero sandbox cost)*: Folds older verbose turns into a canonical `<compacted_working_memory>` checkpoint preserving pinned `abi.h`, binary digest, persistent `notes.md`, latest verified `draft.c`, confirmed invariants, and live remaining clock.

### 3.3 Three Portable Docker Runtime Modes

1. **Localhost HTTP Service Mode** (`docker compose up verifier`): FastAPI/Uvicorn bound strictly to `127.0.0.1:8787` (optional `OBF_RE_RL_TOKEN` / `X-Verifier-Token`).
2. **Air-Gapped Unix Socket Mode** (`docker compose --profile airgap up verifier-airgap`): `network_mode: none` serving HTTP over a bind-mounted Unix Domain Socket (`--uds /run/verifier/verifier.sock`).
3. **Air-Gapped One-Shot Job / Selftest Mode** (`--profile job` / `--profile test`, `network_mode: none`): Processes JSONL batches or runs the full offline selftest (including LLVM-18 passes, Red workstation sandbox, and adversarial escape tests) with zero sockets.

---

## 4. Triple-Disjoint Real Open-Source C Corpus & Anti-Memorization Design

Synthetic toy functions alone fail to teach realistic reverse engineering, whereas unmodified GitHub functions suffer from pre-training memorization and train/test leakage:

1. **Triple-Disjoint Real C Corpus (`src/obf_re_rl/corpus/`)**: Preserves the locked 7-task / 5-repo Wave 1+2 **`probe_pack_v2`** suite (`miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c`) under `val` tag `legacy_probe_pack_v2`, while expanding (M2) to **92 real permissive-licensed C functions across 31 SHA-256-pinned GitHub repos** with strict repository and base-function group-disjoint splits:
   - `manifest.yaml`: **`58 train`** (19 repos) + **`14 val`** (6 repos, incl. 7 `legacy_probe_pack_v2`).
   - Physical Held-Out Lockout (`held_out_manifest.yaml` + `held_out_lock.json` SHA-256): **`20 final_held_out`** (6 completely unseen repos). Accessing `final_held_out` raises `PermissionError` (`HTTP 403` in `server.py`) unless `OBF_RE_RL_ALLOW_HELD_OUT=1` AND the SHA-256 lockfile matches; `SelfPlayConfig` and `RolloutBatch` hard-forbid `final_held_out` from ever entering training.
   - Supplemented by `200–250` AST/n-gram decontaminated Train-only synthetic algorithmic C functions (`0 CU`) and a zero-leakage **`CC0-1.0` `LLM4Binary/decompile-eval`** public benchmark bridge.
2. **Self-Contained Function Slicing (`slicer.py`)**: Extracts self-contained C functions with clean ABI headers (`target_fn`), `48` default / `100` held-out salted hidden fuzz vectors, and a multi-threaded **TSan corpus gate**.
3. **Seeded Semantic Perturbation (`perturb.py`)**: Before each episode, the verifier applies deterministic, seeded AST/token perturbations (`PerturbationSpec`) to magic constants, prime multipliers, bit-shift widths, loop thresholds, or operator/struct parameters, validating the perturbed build with ASan/UBSan and compiling `liborig.so` from `perturbed_c_code`.
4. **Anti-Memorization Guarantee**: Unmodified upstream source fails differential verification against `liborig.so`, forcing both Blue and Red to operate on exact episode-specific binary semantics.

---

## 5. Anti-Cheating, Time-Budgeted Workstation Loop, Verbatim Rewards & 3-Mode Toolchain

### 5.1 Layered Anti-Cheat Gates & Multi-Threaded TSan Sandbox (`scoring.py`, `sandbox.py`)

Before and after compilation, candidate C code and artifacts are screened (`failure_category="anti_cheat"`, reward `-2.0`, never shaped upward) against both v1 and tool-era exploits across **7 registered `ANTICHEAT_REGISTRY` rules** (enforcing 9 defense layers):
- **Static C Source Bans (v1)**: Inline assembly (`asm`, `__asm`, `__asm__`), `#pragma` and attribute smuggling (`constructor`, `destructor`, `alias`, `section`, `optnone`), `#line` / C23 attributes / digraphs / `__SANITIZE_*__` build-mode probes, `#include` path traversal or non-allowlisted headers, forbidden process/IO/dynamic symbols (`dlopen`, `dlsym`, `system`, `popen`, `exec*`, `fork`, `socket`, `open`, `mmap`, `syscall`), and non-allowlisted compiler flags.
- **Tool-Era Anti-Cheat Guards & TSan `runner-v4`**:
  - **`rodata_bloat_guard`**: Rejects candidates with oversized `.rodata` or `.data` sections (`StaticMetrics.rodata_bytes`) designed to smuggle black-box lookup tables harvested via `probe_emulate`.
  - **`bytecode_smuggling_guard`** ([`scoring.py:403–457`](../src/obf_re_rl/verifier/scoring.py#L403-L457)): Uses scaled ceiling **`max(512, orig_rodata_bytes + 128)`** to reject raw machine-code byte arrays, embedded `.so` dumps, or tail-hidden bytecode blobs while allowing legitimate crypto lookup tables.
  - **Multi-Threaded TSan Differential Runner (`runner-v4` in [`sandbox.py`](../src/obf_re_rl/verifier/sandbox.py))**: Compiles with `-ldl -lpthread` + `-fsanitize=thread` when enabled (`enable_tsan=True`), runs `mt_worker` + `pthread_barrier_t` concurrent calls under `TSAN_OPTIONS` (`exitcode=88`, nondeterminism `rc=89`), and hardens stage-1 `seccomp-bpf` (`SYS_clone3 -> ENOSYS`, `SYS_clone` restricted strictly to `CLONE_THREAD`, killing `fork()`/`vfork()`/`clone(SIGCHLD)` with `SIGSYS`).
  - **Session Sandbox Containment**: Ephemeral Red workspaces mount read-only `libobf.so` + `abi.h` and whitelisted bounded scratchpad files `notes.md` + `draft.c` only; `run_python_analysis` enforces kernel `seccomp-bpf`, `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, and parent process-group `SIGKILL` watchdogs; `radare2` runs strictly with `-e cfg.sandbox=true`; `probe_emulate` enforces per-call vector caps **`<= 16` (`MAX_VECTORS_PER_PROBE = 16`, [`red_tools.py:47`](../src/obf_re_rl/verifier/red_tools.py#L47))** and instruction `count` caps.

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

### 5.3 Verbatim Time-Budgeted Cognitive-Economy Reward Shaping ([`src/obf_re_rl/verifier/scoring.py`](../src/obf_re_rl/verifier/scoring.py))

All default rewards below match live [`scoring.py`](../src/obf_re_rl/verifier/scoring.py) (`red_solo_reward` L653–772, `couple_episode` L775–831) **verbatim**:

- **Hard SLA Gate & Default Failure Ladder (`FAIL_REWARD`, `scoring.py:616–620, 658–669`)**:
  - `anti_cheat`: **`-2.0`** (never shaped upward).
  - `compile_error`, `link_error`, `symbol_missing`, `sandbox_timeout`, `sandbox_crash`, `sanitizer_error`: **`-1.0`**.
  - `functional_mismatch`: **`-1.0 + 0.5 * frac`** (partial test pass fraction `frac ∈ [0, 1)`).
  - `budget_exceeded` (Red equivalent but `compression_ratio < 1.10`): **`-0.25`** (Blue budget failure: `-0.5`); `collapse_detected`: **`-0.3`**; `internal_error`: **`0.0`**.
  - **Strictly Opt-In Failed-Episode Process Shaping (`plugin_params["process_shaping_ablation"] = True`, `scoring.py:671–712`)**: 100% disabled by default (zero effect on default rewards). When opted in, failed attempts remain strictly negative in **`[-0.85, -0.10]`** (`not compiled: -0.85`; `functional_mismatch: min(-0.10, -0.65 + 0.55 * frac_c)`; other compiled failure: `min(-0.45, -0.75 + 0.30 * frac_c)`), while `anti_cheat == -2.0`, `budget_exceeded == -0.25`, `collapse_detected == -0.3`, and `internal_error == 0.0` remain unchanged.
- **Agentic Red Passing Reward (`S = 1`, `red_solo_reward` [`scoring.py:726–768`](../src/obf_re_rl/verifier/scoring.py#L726-L768), total at `L738`)**:
  $$Q_{\text{comp}} = 0.65 \cdot \text{rec} + 0.35 \cdot \text{cfg\_rec}, \qquad \text{rec} = 0.45 \cdot \text{text\_recovery} + 0.35 \cdot \text{insn\_recovery} + 0.20 \cdot \text{complexity\_match}$$
  $$E_{\text{time}} = \exp\!\left(-0.8 \cdot \operatorname{clip}\!\left(\frac{\max(0,\, t_{\text{elapsed}})}{T_{\text{budget}}},\; 0,\; 2\right)\right) \quad\text{(fallback if } T_{\text{budget}} \text{ unset: } \exp(-0.35 \cdot C_{\text{tool}})\text{)}$$
  $$R_{\text{Red}} = 0.60 + 0.25 \cdot Q_{\text{comp}} + 0.15 \cdot E_{\text{time}}$$
  *(Static non-agentic Red pass at `L770`: `0.2 + 0.8 * rec`.)*
- **Agentic Coupled Blue Reward (`couple_episode` [`scoring.py:785–821`](../src/obf_re_rl/verifier/scoring.py#L785-L821), total at `L800`)**:
  $$R_{\text{adv}} = \begin{cases} 1.0 - (0.5 + 0.5 \cdot Q_{\text{comp}}) & \text{if Red passes SLA} \\ 1.0 & \text{otherwise} \end{cases}$$
  $$\text{anti\_tool} = 0.65 \cdot \Bigl(1 - \exp\!\bigl(-0.8 \cdot \operatorname{clip}(t_{\text{elapsed}} / T_{\text{budget}}, 0, 2)\bigr)\Bigr) + 0.35 \cdot \Bigl(1 - \exp(-0.35 \cdot C_{\text{tool}})\Bigr)$$
  $$R_{\text{Blue}} = 0.25 \cdot R_{\text{solo}} + 0.55 \cdot R_{\text{adv}} + 0.20 \cdot \text{anti\_tool}$$
  *(With `R_solo = 0.2 + 0.8 * strength - min(0.3, 0.03 * max(0, runtime_ratio - 2.0))` at `L646–647`; fallback `anti_tool = 1 - exp(-0.35 * C_tool)` when `time_budget_sec` is unset; static coupled Blue at `L823–824`: `0.4 * R_solo + 0.6 * (1 - rec)`.)*

### 5.4 Production 3-Mode Heuristic Adversarial Toolchain & Frontier API Evaluation (Contract C8)

Powered by `OBF-RED-MONSTER` + `OBF-BLUE-MONSTER` (`obf_re_rl.toolchain.ToolchainEngine` + `obf-re-rl` CLI subcommands `re`/`deobfuscate`, `obfuscate`, and `eval-frontier-api`):

1. **Standard Reverse Engineering (`obf-re-rl re` / `deobfuscate`)**: Runs `OBF-RED-MONSTER` over `libobf.so` + `abi.h` (or `task_id`) inside the air-gapped RE workstation (`AsyncREAgentRunner`), emitting recovered C11 + `REResult` JSON (`full_pass`, `compile_ok`, `tests_passed/total`, `partial_vector_pass`, `compression_ratio`, `wall_sec`, `turns`, `compactions`).
2. **Standard Obfuscation (`obf-re-rl obfuscate --mode standard`)**: Runs 0-CU `cfg_profiler.py` (`<cfg_profile>`), queries `OBF-BLUE-MONSTER` directly (`red_attack_rounds == 0`), verifies functional equivalence + ASan/UBSan + multi-threaded TSan + SLA, and emits the hardened `.so` + `PassPipelineSpec`.
3. **Boost / Hybrid Adversarial Obfuscation (`obf-re-rl obfuscate --mode boost|adversarial|hybrid --rounds R`)**:
   - Closed-loop test-time heuristic hardening: Blue generates/mutates candidate 9-pass IR schedules (+ optional TSan/UBSan-clean L2.5 Hybrid C-AST involutive preludes & live-slice inflators, zero §B.8 notices) -> verifier filters strictly for 100% SLA + TSan compliance (never attacking SLA-failing candidates!) -> `OBF-RED-MONSTER` actively attacks each passing candidate -> deterministic 0-CU **`AttackDiagnosticReport`** extracts exact weakness tags (`R2_CFG_UNBLINDED`, `CFF_STATIC_SWITCH_RECOVERED`, `Z3_LINEAR_MBA_SOLVED`, `RODATA_CONST_LEAKED`, `UNICORN_SHORT_SLICE`, `FAST_RED_CRACK`, `HIGH_PARTIAL_LEAK`, `SLA_NEAR_CAP`) -> `<boost_critique>` feeds back into Round $r+1$ alongside a lexicographic Pareto archive, hard wall-clock budget cap, SLA-fail rollback, and optional Cross-Arch Secondary Red Critic -> emits the maximally Red-resistant SLA/TSan-passing binary + `boost_trace.json`.
4. **Turnkey Blind Frontier API Evaluation (`obf-re-rl eval-frontier-api` / `FrontierAPIBackend`)**: Supports OpenAI `/v1/responses` (`gpt-6-cyber`, `gpt-6.2-astra`), Anthropic `/v1/messages` (with server-side silent-fallback detection), and Gemini, emitting strict dual-tier provenance reports separating `direct_local_open_weight`, `direct_proprietary_api`, and `published_literature_anchor` with **zero fabricated scores**.

---

## 6. Cloud Compute: Persistent Single-`G4` Reuse, `2×L4` TIS Harvesters & Frontier Multi-Turn RL

> **Non-SLA Observation Disclaimer (Dec 8, 2026)**: Observed Colab Pro+ CU/hr rates (`G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr`), `3`-GPU concurrency limits, and the `2,500.00 CU` initial balance (`2,446.03 CU` remaining post-Wave 2) are **account- and date-specific point-in-time observations** via `colab usage`, **NOT Google Colab SLA guarantees**.

See [`docs/roadmap.md`](roadmap.md), [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json), [`docs/research/large_models_2026.md`](research/large_models_2026.md), [`docs/research/re_and_agentic_models.md`](research/re_and_agentic_models.md), [`docs/research/large_scale_rl_economics.md`](research/large_scale_rl_economics.md), and [`docs/model_survey.md`](model_survey.md).

### 6.1 High-Spec Colab Pro+ GPU Tiering, Max Context (64K–128K) & Single-GPU Multi-Instance

| Hardware Profile | Config File | GPU & Usable VRAM | Observed Dec-8 Rate | Precision / Max Context | Single-GPU Multi-Instance & Campaign Role |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `colab_t4_16gb` | `configs/default_t4.yaml` | Tesla T4 (16 GB, Turing `sm_75`) | `1.32 CU/hr` | **FP16 / NF4 / MXFP4 only** (NO native BF16/FP8) | Deprecated for RL/probing — economically dominated by L4 vLLM |
| `colab_l4_24gb` | `configs/default_l4.yaml`, `configs/phase3b_l4_harvester.yaml` | NVIDIA L4 (24 GB, Ada `sm_89`) | `2.73 CU/hr` | **Native BF16 + FP8 + Marlin W4A16**; **24K–32K ctx** | **`2×L4` Off-Policy Trajectory Harvesters** (`nm-testing/Qwen3-Coder-30B-A3B-Instruct-W4A16-awq`, 28 concurrent agents @ `5.46 CU/hr`) for RFT & TIS replay + compact 14B FP8 eval |
| `colab_a100_80gb` | `configs/default_a100.yaml` | NVIDIA A100-SXM4-80GB (Ampere `sm_80`) | `13.10 CU/hr` | **Native BF16** (no native FP8); **64K ctx** | Automatic fallback (`fallback_gpu_tier: A100_80GB`) & dual-instance 8B–14B packing (`instances_per_gpu: 2`) |
| **`colab_g4_96gb`** ★ | `configs/default_g4.yaml`, `configs/phase3{a..d}_*.yaml` | **NVIDIA RTX PRO 6000 Blackwell (96 GB ECC GDDR7, `sm_120`, 176 GB DDR5, 1,597 GB/s)** | **`12.35 CU/hr`** | **Native BF16 + FP8 + FP4** *(keep KV cache BF16 `kv_cache_dtype: auto` on `sm_120`!)*; **64K–131K ctx** | **Flagship Dual-Monster Engine**: persistent single-`G4` in-place `Rollout -> Stop vLLM (< 500 MiB) -> Train -> Reload`, `OBF-RED-MONSTER` (`qwen3_5_mtp` speculative decoding), `OBF-BLUE-MONSTER` (XGrammar), plus verified 1-card 2-engine packing (`0.42 + 0.49` util = `88.78%` VRAM, `557.86 tok/s`, 28 agents) |

### 6.2 Persistent Single-`G4` In-Place Session Reuse & Safe Concurrency (`colab_backend.py`, `serve_vllm.py`)

- **Single-`G4` Persistent In-Place Handoff (Contract C5)**: Rather than spawning a second flagship VM per RL step (which collides with Colab's 1-flagship-GPU cap and redownloads 60+ GB of weights), `ColabBackendConfig.reuse_session_for_training: true` reuses one persistent `G4` session across `Rollout (vllm serve) -> serve_vllm.py --stop (VRAM < 500 MiB, preserving /root/.cache/huggingface) -> Train (grpo_step.py) -> Merge/Fair-Cast Export -> Reload`, with `max_503_retries` fail-fast on Colab capacity errors.
- **Isolated State Configs & Zero Public Ports**: Every concurrent worker passes a dedicated `--config /tmp/colab_worker_<id>.json` so parallel sessions never corrupt `~/.config/colab-cli/sessions.json`; `vllm serve` binds strictly to loopback `127.0.0.1:<port>` via `colab ssh --proxy-mode` / `colab exec`, with `try...finally: colab stop` teardown guaranteeing `Active assignments: 0`.

### 6.3 Frontier Multi-Turn MoE RL Engine (`remote_worker/grpo_step.py`)

Scaling to **64K–128K multi-turn context-compacting trajectories and 30B–35B-A3B Sparse MoEs** relies on:
1. **SAPO / GSPO / Seq-CISPO + Frozen Routers**: Sequence-level importance ratios with tight GSPO bounds (`eps_low=3e-4, eps_high=4e-4`), smooth asymmetric SAPO gating ($\tau_{\text{pos}}=1.0, \tau_{\text{neg}}=1.05$), optional Seq-CISPO, `freeze_routers=True` (strictly respecting configured `rl_cfg["freeze_routers"]`), `aux_loss_coef=0.0`, DAPO zero-variance filtering, and Dr.GRPO length-bias normalization.
2. **Segmented `trajectory_segments` Compaction Loss (Contract C6)**: Every prefix-altering compaction event (`Stage-A`, `Stage-B`, `compact_context`, `prune_prior_thoughts`) seals the active segment and opens a fresh segment where all carried-over prefix messages have `is_assistant=False`. `grpo_step.py` expands `trajectory_segments`, applies exact `tokenizer.apply_chat_template` (`role="tool" -> "user"`), masks `<tool_response>` and `<compacted_working_memory>` strictly to `0`, weights segments token-proportionally ($w_k = N_k / N_{\text{ep}}, \sum w_k = 1.0$), and steps the optimizer strictly at episode boundaries.
3. **Train-Only HDPO / DualOPSD + Off-Policy TIS + SuffiCE + TriGRPO**: Dual-LoRA privileged teacher distillation strictly guarded by `split == "train"` (chunked top-$k$ non-negative Bregman forward KL $\tau=10^{-7}$), Truncated Importance Sampling (`C=2.0`) for `2×L4` W4A16 off-policy replay, SuffiCE compaction quality reward, TriGRPO 3-level credit with progress-aware regression penalty, **512-token chunked masked `lm_head`** (< 1.2 GiB logit memory on 248K vocab), **Fair Cast BF16** served-copy alignment, and `AuxVerifierValueHead` supervision.
4. **Apply Order & Cloud-Safe Tarball Upload**: `ColabGRPOTrainer` uploads `cloud/arch_mods/` + `protocol.py` + `registry.py` onto remote `PYTHONPATH` (standalone fallback fails closed if missing); `grpo_step.py` executes strictly `load base -> apply_arch_mods -> attach/resume PEFT -> ensure_arch_mod_params_trainable -> load_arch_mod_state` and computes `ref_lp` under `with model.disable_adapter(), disable_arch_mods(model):` for zero KL drift.

---

## 7. Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY` — 9 Live Plugins & `state.py`)

`obf-re-rl` makes **deep architectural customization during post-training a first-class, fail-closed, vLLM-native capability** via [`ARCH_MOD_REGISTRY`](../src/obf_re_rl/registry.py) and [`src/obf_re_rl/cloud/arch_mods/`](../src/obf_re_rl/cloud/arch_mods/) (`__init__.py`, `base.py`, `plugins.py`, `state.py`):

### Design & Persistence Invariants (`src/obf_re_rl/cloud/arch_mods/state.py`)
1. **Fail-Closed Atomic Persistence (`save_arch_mod_state` / `load_arch_mod_state`)**: Persists ALL modified/added parameters (expanded shared experts, injected shared experts, expanded dense layers, auxiliary heads, resized `embed_tokens`/`lm_head`, and rooted-forest `tied_pairs`) into **`arch_mods_weights.pt`** + **`arch_mods_manifest.json`** (exact tensor names, shapes, dtypes, and per-tensor + aggregate SHA-256 hashes). Any missing file, shape/dtype mismatch, overlap, or hash corruption raises `RuntimeError` before mutating model state (zero silent `except Exception: pass`).
2. **Split Step-0 Identity Verification (`ARCH_MOD_REPORT_DETAIL_KEYS`)**: Explicitly separates `logits_identity_verified` from `prob_distribution_identity_verified` alongside `max_logit_diff`, `max_prob_diff`, `new_token_prob_mass`, and `weights_sha256`.
3. **Zero-Drift Reference KL (`disable_arch_mods(model)`)**: Context manager cleanly bypassing all added `ARCH_MOD` delta paths so `with model.disable_adapter(), disable_arch_mods(model):` yields exact Step-0 base-policy `ref_lp`.
4. **Unbiased Export (`fair_cast_export_bf16`, `emit_qwen3_moe_shared_auto_map`, `export_vllm_merged_checkpoint`)**: Pure-PyTorch IEEE-754 unbiased stochastic rounding / error-feedback FP32→BF16 export, standalone Ruff-clean HF `auto_map` for `ARCH-2`, and automatic stripping of training-only `aux_verifier_head.*` before vLLM serving.

### All 9 Built-In `ARCH_MOD_REGISTRY` Plugins (Verbatim Live Names & Params from [`plugins.py`](../src/obf_re_rl/cloud/arch_mods/plugins.py))

| # | Registered Name | Role | Exact Live Param Keys (`plugins.py`) | Target Use Case & vLLM Compatibility |
|---:|---|---|---|---|
| 1 | **`native_shared_expert_width_expansion`** | **ARCH-1+** | `target_intermediate_size` (`1536`\|`2048`), `intermediate_size`, `add_intermediate_size`, `expand_mtp` (`True`), `train_new_slice_only` (`True`), `train_shared_expert`, `train_shared_expert_gate`, `freeze_routers`, `freeze_ple`, `init_std`, `layer_indices` | **`OBF-RED-MONSTER` (`Qwen3.6-35B-A3B`)**: zero-padded widening of all 40 layers + `mtp.layers.0.mlp.shared_expert.*`, unlocking 100% native `vllm v0.34.0` + lossless `qwen3_5_mtp` speculative decoding |
| 2 | **`native_qwen3_moe_shared_expert_injection`** | **ARCH-2** | `shared_expert_intermediate_size` (`1024`), `intermediate_size`, `freeze_base_mlp`, `freeze_routers`, `freeze_ple`, `layer_indices` | **`OBF-BLUE-MONSTER` (`Qwen3-Coder-30B-A3B`)**: injects always-on SwiGLU `shared_expert` + `shared_expert_gate` (`down_proj=0, gate=0 -> σ(0)=0.5`), 100% native `vllm v0.34.0` `FusedMoEFactory` + standalone HF `auto_map` |
| 3 | **`semantic_domain_vocab_extension`** | **ARCH-3** | Inherits `special_tokens_resize` with defaults `tokens=DEFAULT_DOMAIN_SPECIAL_TOKENS` (`32`), `init_strategy="subword_mean"`, `mask_new_tokens_step0=True`, `train_embeddings=True`, `train_new_tokens_only` | Adds 32 RE/LLVM/toolchain special tokens with Step-0 logit & probability distribution identity |
| 4 | **`dense_top_block_expansion`** | **ARCH-4** | Inherits `identity_block_expansion` with `strategy="top"`, `dense_mlp_only=True`, `num_new_layers=2`, `intermediate_size`, `freeze_base_layers`, `train_new_layers=True` | Ablation-gated top dense planning blocks (`mlp_only_layers`) for Blue-Monster, 100% native `vllm v0.34.0` |
| 5 | **`aux_verifier_value_head`** | **ARCH-5** | `hidden_dim` (`512`), `num_outputs` (`3`), `zero_init` (`True`), `train_head` (`True`), `attr_name` (`"aux_verifier_head"`) | Training-only 2-layer SwiGLU auxiliary verifier head (`compile_ok`, `pass_frac`, `compression`); stripped automatically on vLLM export (`0` serving cost) |
| 6 | **`special_tokens_resize`** | Legacy (+ ARCH-3 base) | `tokens` (8), `init_strategy`, `lm_head_init`, **`train_embeddings`**, `train_new_tokens_only`, `pad_to_multiple_of`, `mask_new_tokens_step0`, `new_token_logit_bias`, `require_prob_identity` | Backward-compatible special-token resize with split logit/prob identity checks |
| 7 | **`identity_block_expansion`** | Legacy (+ ARCH-4 alias) | `strategy`, `dense_mlp_only`, `num_new_layers`, **`insert_after_indices`**, `intermediate_size`, `freeze_base_layers`, `train_new_layers`, `expanded_block_dtype`, `zero_init_patterns` | LLaMA-Pro zero-init residual block cloning (handles 3D packed MoE `down_proj` & transactional 4-bit validation) |
| 8 | **`moe_shared_expert_adapter`** | Legacy (+ aliases `mode="native_widen"` / `"native_inject"`) | `mode`, `intermediate_size`, `gate_init`, `freeze_base_mlp`, `freeze_routers`, `freeze_ple`, **`layer_indices`** | Backward-compatible gated residual domain expert + IC-1 dispatch aliases to ARCH-1+/ARCH-2 |
| 9 | **`rope_yarn_scale`** | Legacy (transactional) | `scaling_type`, `factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`, `update_max_position_embeddings` | YaRN / dynamic / linear RoPE context scaling with Phase-1/Phase-2 transactional validation |

### Declarative YAML & Custom Plugin Example (100% Live Param Names)

```yaml
# configs/phase3b_rft_dualopsd_g4.yaml (excerpt)
red_model:
  model_id: Qwen/Qwen3.6-35B-A3B
  architecture: moe
  params_b: 35.95
  active_params_b: 3.0
  dtype: bfloat16
  max_model_len: 65536
  arch_mods:
    - name: native_shared_expert_width_expansion
      enabled: true
      params:
        target_intermediate_size: 1536
        expand_mtp: true
        train_new_slice_only: true
        freeze_routers: true
        freeze_ple: true
    - name: semantic_domain_vocab_extension
      enabled: true
      params:
        init_strategy: subword_mean
        mask_new_tokens_step0: true
        train_embeddings: true
        train_new_tokens_only: true
    - name: aux_verifier_value_head
      enabled: true
      params:
        hidden_dim: 512
        num_outputs: 3
        zero_init: true
```

Registering a brand-new architectural customization requires only a decorator on `ARCH_MOD_REGISTRY`:

```python
from obf_re_rl.cloud.arch_mods.base import ArchModPlugin
from obf_re_rl.protocol import ArchModReport
from obf_re_rl.registry import ARCH_MOD_REGISTRY

@ARCH_MOD_REGISTRY.register("cfg_cross_attn_bridge")
class CFGCrossAttentionBridge(ArchModPlugin):
    """Custom zero-initialized cross-layer residual bridge injected before GSPO/SAPO."""
    def apply(self, model, tokenizer, params) -> ArchModReport:
        ...
```

---

## 8. Plugin & Registry Extensibility Architecture (`src/obf_re_rl/registry.py`)

`obf-re-rl` decouples every subsystem behind typed [`PluginRegistry[T]`](../src/obf_re_rl/registry.py) namespaces (`ALL_REGISTRIES`, **12 canonical registries** exposed live via `GET /health` → `HealthResponse.registered_plugins`):

| Registry (`obf_re_rl.registry`) | Subsystem Owner | Live Built-In Plugins | Future Drop-In Extensions |
| :--- | :--- | :--- | :--- |
| `PERTURBER_REGISTRY` | `corpus/perturb.py` | Constant, multiplier, bitshift & threshold mutators (fast-plain-first + `protect_constants`) | Tree-sitter AST rewriters, struct-layout randomizers |
| `TOOLCHAIN_REGISTRY` | `verifier/compiler.py`, `verifier/llvm_passes/` | `x86_64_clang`, **`x86_64_clang18_obfpass`** (v0.4.0 w/ `dual_stage` & TSan) | `x86_64_xollvm`, `x86_64_tigress`, `aarch64_clang`, `riscv64_clang` |
| `OBF_PASS_REGISTRY` | `verifier/llvm_passes/` | All **9** TSan-clean passes: **`mba_sub`**, **`const_enc`**, **`bcf`**, **`cff`**, **`ind_br`**, **`bb_split`**, **`inst_sub`** (incl. `poly_mba`), **`opaque_loop`**, **`stack_alias`** | `vm_virtualize`, `adec`, custom Level-3 synthesized passes |
| `SANDBOX_REGISTRY` | `verifier/sandbox.py`, `verifier/red_tools.py` | `seccomp_rlimit` (`runner-v4` ASan/UBSan + multi-threaded **TSan** `CLONE_THREAD`-only seccomp), **`red_re_tool_sandbox`** (`+30s` grace, `notes.md`/`draft.c`) | `qemu_user`, `unicorn_arm64`, warm `angr` SAILR daemon |
| `RED_TOOL_REGISTRY` | `verifier/red_tools.py` | **`inspect_binary`**, **`run_python_analysis`**, **`probe_emulate`** (`<=16` vecs), **`compile_and_check_c`** (`10` vis vecs), **`submit_final_c`** *(+ client meta-tool `compact_context`)* | `cobra_mba_simplify`, `angr_slice`, `binary_diff` |
| `ANTICHEAT_REGISTRY` | `verifier/scoring.py` | 7 rules (9 defense layers): `include_allowlist`, `resolved_include_paths`, `banned_tokens`, `banned_constructs`, `artifact_imports`, `rodata_bloat_guard`, scaled **`bytecode_smuggling_guard`** | AST VM-transliteration detector, entropy fingerprint checks |
| `REWARD_METRIC_REGISTRY` | `verifier/scoring.py` | SLA gate, `-O2` collapse, `.text`/runtime budget, Red compression (`0.65*rec + 0.35*cfg_rec`), **`time_efficiency_shaper`**, `tool_efficiency_shaper`, `blue_anti_tool_strength` (+ opt-in `process_shaping_ablation`) | Coverage-guided `Decompile-Diverge` fuzz score |
| `INFERENCE_BACKEND_REGISTRY` | `cloud/` | `colab` (`G4` 64K–128K, persistent session reuse, `instances_per_gpu`, isolated `--config`), `openai_compat`, `mock` *(+ M3b `frontier_api` multi-provider OpenAI/Anthropic/Gemini)* | `modal`, `runpod`, `sglang_native` |
| `TRAINER_BACKEND_REGISTRY` | `cloud/` | `colab_grpo` (**SAPO/GSPO/Seq-CISPO**, segmented `trajectory_segments`, DualOPSD, TIS, chunked `lm_head`, fail-closed `state.py`), `noop`, `mock` | `ray_verl`, `modal_gspo` |
| `ARCH_MOD_REGISTRY` | `cloud/arch_mods/` | All **9** plugins: **`native_shared_expert_width_expansion`**, **`native_qwen3_moe_shared_expert_injection`**, **`semantic_domain_vocab_extension`**, **`dense_top_block_expansion`**, **`aux_verifier_value_head`**, **`special_tokens_resize`**, **`identity_block_expansion`**, **`moe_shared_expert_adapter`**, **`rope_yarn_scale`** | `DeltaBlockAttnRes` (`ARCH-7`), dual-stream ASM encoders |
| `PROMPT_STRATEGY_REGISTRY` | `orchestrator/prompts.py` | `default`, `spark`, `qwen3`, `deepseek_r1`, `gemma`, `phi4`, `llm4decompile`, `gemma4`, `qwen3_coder`, `gpt_oss` (w/ `[WORKSTATION CLOCK]`, `compact_context`, `<cfg_profile>`, `<boost_critique>`) | Any new model chat template or reasoning-effort wrapper |
| `WORKFLOW_REGISTRY` | `orchestrator/loop.py`, `orchestrator/agent_harness.py` | `probe`, `self_play`, **`agentic_re_probe`**, **`agentic_self_play`** *(+ CLI 3-mode toolchain `re`/`obfuscate`/`eval-frontier-api`)* | `teacher_rft_distill`, `curriculum_pass_league` |

---

## 9. Reconciled Dual-Monster Stage-Gated Roadmap (`2,446.03 CU` Remaining)

Complete milestone breakdown, Gate 3A 10-point checklist, and dual-tier evaluation protocol: **[`docs/roadmap.md`](roadmap.md)** · **[`docs/evidence/README.md`](evidence/README.md)** ([`cu_ledger.json`](evidence/cu_ledger.json)).

| Phase / Milestone | Budget Cap | Summary Objective & Exit Gate |
| :--- | ---: | :--- |
| **Wave 1 + Wave 2 *(Completed)*** | *(53.97 CU spent)* | 14-model screening (`33.61 CU`) + `32K–128K` workstation & 2-engine packing rematch (`20.36 CU`); settled **`2,446.03 CU`** remaining, `0` active sessions. |
| **M1–M3 & E2E *(Local Pre-GPU Hardening)*** | **`0.00 CU`** | 9-pass TSan LLVM-18 v0.4 (`DONE`), `ARCH_MOD` v2 fail-closed `state.py` (`DONE`), `240` opaque-box E2E tests (`DONE`), 92-fn triple-disjoint corpus + Docker rebuild, segmented RL engine + CPU oracle, single-`G4` handoff, 3-mode toolchain, CI & redacted evidence. |
| **M4 — Gate 3A *(10-Point Live `G4` Gate)*** | **`<= 40.00 CU`** | Micro-screen, Vanilla LoRA 2-step smoke FIRST, then `ARCH-1+`/`ARCH-2` 2-step smoke + `save->reload->forward` + native `vllm v0.34.0` parity (`>= 350 tok/s`) + S0/S1 Val `full pass@1 >= 20%`. |
| **M5 — Phase 3B *(RFT, DualOPSD & Arch Ablation)*** | **`<= 240.00 CU`** | `1×G4 + 2×L4` `S0->S1->S2` mining, Red RFT + Train-only HDPO/DualOPSD (`Val S2 pass@1 >= 30%`), Blue 9-pass + `<cfg_profile>` + XGrammar (`Val SLA >= 96%`), matched-budget `ARCH_MOD` ablation. |
| **M6 — Phase 3C *(Dual-Monster RL & PSRO)*** | **`<= 1,320.00 CU`** | `OBF-RED-MONSTER` mastery (MTP-3 TriGRPO/SAPO/SuffiCE/`2×L4` TIS) + 12–15 Gen coupled Blue↔Red PSRO/PFSP/Nash-Elo + Frozen Anchors + PAIRED Purple + Blue L2.5 Hybrid C+IR. |
| **M7 — Phase 3D *(E2E, 3-Mode Toolchain & Blind Gauntlet)*** | **`<= 400.00 CU`** | `240/240` E2E + Tier 5 hardening, live 3-mode toolchain validation, one-time blind 20-fn `final_held_out` + `CC0-1.0` `decompile-eval` bridge vs open-weight & published frontier cyber baselines (incl. `GPT-6 Cyber`) + turnkey `eval-frontier-api` CLI. |
| **Contingency Reserve (18.2%)** | **`446.03 CU`** | Unallocated buffer (`0.00 + 40.00 + 240.00 + 1,320.00 + 400.00 + 446.03 = 2,446.03 CU`). |

### Supporting Research & Evidence Reports
- [`docs/roadmap.md`](roadmap.md) — Authoritative Dual-Monster architecture, 3-Mode Toolchain acceptance spec, 10-point Gate 3A criteria & `2,446.03 CU` plan.
- [`docs/evidence/README.md`](evidence/README.md) & [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json) — Redacted Wave 1+2 benchmark JSONs (`6,908/6,908` non-string leaves preserved verbatim) & reconciled CU ledger.
- [`docs/probe_results.md`](probe_results.md) — Live Wave 1 + Wave 2 empirical model selection & full-context workstation rematch.
- [`docs/research/re_agent_and_toolchains.md`](research/re_agent_and_toolchains.md) — Static vs. agentic RE evidence, LLVM-18/`xollvm` Blue toolchains, offline Red sandbox & verbatim cognitive-economy reward math.
- [`docs/research/large_scale_rl_economics.md`](research/large_scale_rl_economics.md) — Colab Pro+ `G4` 96 GB economics, MoE Split-LoRA + GSPO stability stack, and 32 GiB logit OOM root-cause & chunked fix.
- [`docs/research/large_models_2026.md`](research/large_models_2026.md) — Live-verified Dec 2026 12B–36B dense & 16B–57B MoE model audit.
- [`docs/research/re_and_agentic_models.md`](research/re_and_agentic_models.md) — Domain decompiler (`LLM4Binary`, `AutoDecompiler-30B-e2e`) vs. general agentic coder head-to-head audit.
- [`docs/model_survey.md`](model_survey.md) — Compact 2B–9B baseline survey for T4/L4 tiers.
