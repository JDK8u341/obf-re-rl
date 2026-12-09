# `obf-re-rl`

**Production 3-Mode Heuristic Adversarial Binary Obfuscation & Reverse-Engineering Toolchain + Portable RL Self-Play (`OBF-BLUE-MONSTER` ↔ `OBF-RED-MONSTER`) on Real Open-Source C Projects.**

[![CI](https://github.com/JDK8u341/obf-re-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/JDK8u341/obf-re-rl/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
**Repository**: <https://github.com/JDK8u341/obf-re-rl> · **Roadmap**: [`docs/roadmap.md`](docs/roadmap.md) · **Evidence & CU Ledger**: [`docs/evidence/README.md`](docs/evidence/README.md)

`obf-re-rl` delivers a **3-Mode Heuristic Adversarial Binary Obfuscation & Reverse-Engineering Toolchain** (`obf-re-rl re`/`deobfuscate`, `obf-re-rl obfuscate --mode standard`, and `obf-re-rl obfuscate --mode boost|adversarial|hybrid`) powered by two co-evolving, architecturally heterogeneous flagship models (`OBF-RED-MONSTER` + `OBF-BLUE-MONSTER`) targeting frontier performance — including against `GPT-6 Cyber` and peer late-2026 frontier models — **strictly within the x86-64 binary obfuscation & reverse-engineering vertical**, with ironclad dual-tier provenance separation (`direct_local_open_weight`, `direct_proprietary_api`, `published_literature_anchor`).

The framework strictly separates **local deterministic binary verification & offline RE workstation execution** from **cloud GPU inference and customizable RL post-training**:
- **Local Air-Gapped Docker (`docker/Dockerfile.verifier`)** owns the triple-disjoint real open-source C corpus (`probe_pack_v2` 7-task legacy benchmark preserved as `val` tag `legacy_probe_pack_v2`, expanding in M2 to **92 real C functions across 31 pinned repos**: `58 train` / `14 val` / `20 final_held_out` physically locked behind `OBF_RE_RL_ALLOW_HELD_OUT=1`, plus Train-only synthetic C & `CC0-1.0` `LLM4Binary/decompile-eval` bridge), anti-memorization AST/token perturbation, **Blue Level-2 LLVM-18 v0.4 New-Pass-Manager obfuscation plugin** (**9 thread-safe, ASan/UBSan/TSan-clean passes**: `mba_sub`, `const_enc` v2, `bcf` w/ entry-block `alloca i64`, `cff` w/ `mba_state=1`, `ind_br` zero-RELA jump tables blinding `radare2`, `bb_split`, `inst_sub` v2 incl. bijective `poly_mba`, `opaque_loop`, `stack_alias`; `MAX_PIPELINE_STEPS=12`, `region` targeting, `dual_stage`, 5 `BUILTIN_PIPELINES`, 0-CU LLVM-18 IR/CFG profiler `cfg_profiler.py` emitting `<cfg_profile>`, and **zero SRE-Bench §B.8 anti-agent text notices**), **Red's real-world offline RE workstation** (`radare2`, optional `r2ghidra`, `capstone`, `unicorn`, `z3-solver` over read-only stripped `libobf.so` + `abi.h`, persistent `notes.md` & `draft.c`, `MAX_VECTORS_PER_PROBE=16`, `DEFAULT_CHECK_VISIBLE_VECTORS=10` stratified visible vectors disjoint from `48`/`100` salted hidden fuzz), `seccomp-bpf`/`rlimit` differential `.so` verification (ASan/UBSan + multi-threaded **TSan** `runner-v4`), anti-cheat & scaled `.rodata`/bytecode-smuggling guards, and wall-clock **time-efficiency** reward scoring (`scoring.py`).
- **Async Multi-Instance, Time-Budgeted, Context-Compacting Agent Runtime (`src/obf_re_rl/orchestrator/agent_harness.py`)** drives **16–32 concurrent live RE episodes** (`AsyncREAgentRunner` + `AgentContextManager`) with difficulty-aware wall-clock deadlines (`240s` easy / `420s` medium / `600s` hard / `900s` extreme + `+30s` submit grace & automatic grace-period finalization of the best verified `draft.c`), live per-turn `[WORKSTATION CLOCK: ...]` + `[WORKSPACE: ...]` telemetry headers with `<60s` / `<25%` urgency warnings, **64K–128K open max contexts** (no artificial 4K token / 4-step / 8-probe caps), and **dual-mode context compaction** (agent-invoked `compact_context` meta-tool + automatic Stage-A observation pruning & Stage-B LLM summary fold into `<compacted_working_memory>`).
- **Cloud GPU (`src/obf_re_rl/cloud/`)** runs **only** model inference and RL post-training via Google Colab Pro+ CLI (`T4`, `L4`, **`G4` 96 GB Blackwell**, `A100-80GB`, with isolated per-worker `--config` concurrency and persistent single-`G4` in-place `Rollout -> Stop vLLM (< 500 MiB) -> Train -> Reload` via `reuse_session_for_training: true`), OpenAI-compatible HTTP endpoints (vLLM, SGLang, Ollama), or turnkey multi-provider frontier API evaluation (`obf-re-rl eval-frontier-api`) — supporting **Single-GPU Multi-Instance execution** (`instances_per_gpu: 1..3`), **8 RL algorithms** (`grpo`, `gspo`, `dapo`, `dr_grpo`, `sapo`, `seq_cispo`, `sft`, `dpo`), **MoE Split-LoRA GSPO/SAPO** (`eps_low=3e-4`/`eps_high=4e-4`, frozen routers), **512-token chunked `lm_head` log-probs**, and **segmented `trajectory_segments` compaction loss** with strict `<tool_response>` & `<compacted_working_memory>` token masking.
- **Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY` — 9 Registered Plugins)** lets you declaratively modify model architecture before RL/SFT via `ModelSpec.arch_mods` — including zero-plugin native `vllm v0.34.0` **`native_shared_expert_width_expansion`** (`ARCH-1+` w/ MTP co-expansion for lossless `qwen3_5_mtp`), **`native_qwen3_moe_shared_expert_injection`** (`ARCH-2` + standalone HF `auto_map`), **`semantic_domain_vocab_extension`** (`ARCH-3` w/ split Step-0 logit & prob identity), **`dense_top_block_expansion`** (`ARCH-4`), and training-only **`aux_verifier_value_head`** (`ARCH-5`), alongside all 4 upgraded legacy plugins — backed by fail-closed atomic **`arch_mods_weights.pt`** + SHA-256 **`arch_mods_manifest.json`** (`src/obf_re_rl/cloud/arch_mods/state.py`), **`disable_arch_mods(model)`** zero-drift KL isolation, and IEEE-754 unbiased **`fair_cast_export_bf16`**.
- **12 Typed Plugin Registries (`src/obf_re_rl/registry.py`)** let you plug in new compiler toolchains, LLVM passes, RE tools, sandboxes, anti-cheat rules, reward metrics, architecture mods, prompt strategies, and cloud/RL backends via YAML without modifying core loops.

---

## Repository Layout

```text
obf-re-rl/
├── .github/workflows/ci.yml        # Automated 0-CU CPU CI: ruff, YAML/registry validation, CPU pytest & Linux verifier tests
├── LICENSE                         # Apache License 2.0 (Copyright 2026 JDK8u341)
├── pyproject.toml                  # Python >=3.12 package & [dev,verifier,cloud] extras (bundles corpus *.yaml/*.json)
├── configs/                        # Right-sized GPU profiles & Phase 3A-3D campaign YAMLs (Dec 8 non-SLA CU observations)
│   ├── default_t4.yaml             # Tesla T4 16GB (FP16/NF4/MXFP4, 1.32 CU/hr observed Dec 8; deprecated for RL)
│   ├── default_l4.yaml             # NVIDIA L4 24GB (24K-32K open ctx, 2.73 CU/hr observed Dec 8)
│   ├── default_a100.yaml           # NVIDIA A100-80GB (64K open ctx, instances_per_gpu=2 packing, 13.10 CU/hr observed Dec 8)
│   ├── default_g4.yaml             # Colab Pro+ G4 96GB Blackwell (64K-128K open ctx, reuse_session_for_training, 12.35 CU/hr)
│   ├── probe_sweep_2026.yaml       # <15 CU 4-way concurrent Static + Agentic RE probe matrix
│   ├── phase3a_gate_g4.yaml        # <=40 CU Hardened 10-Point Gate 3A G4 profile
│   ├── phase3b_rft_dualopsd_g4.yaml# <=240 CU RFT + Train-Only HDPO/DualOPSD + Blue Foundation + Arch Ablation
│   ├── phase3b_l4_harvester.yaml   # <=45 CU L4 24GB Marlin W4A16 off-policy trajectory harvester
│   ├── phase3c_psro_dual_monster_g4.yaml # <=1,320 CU Dual-Monster Frontier RL & PSRO co-evolution (s4_9pass_anti_frontier)
│   └── phase3d_eval_toolchain.yaml # <=400 CU Production 3-Mode Toolchain & blind evaluation profile
├── docker/
│   ├── Dockerfile.verifier         # Portable Ubuntu 24.04 offline verifier + LLVM-18 v0.4 9-pass plugin + TSan + RE tools
│   ├── docker-compose.yml          # Local HTTP verifier & air-gapped runner configs
│   └── entrypoint.sh
├── docs/
│   ├── roadmap.md                  # Authoritative Dual-Monster Phase 3A-3D roadmap & 2,446.03 CU budget
│   ├── probe_results.md            # Live Colab Pro+ empirical model selection report & full-context rematch
│   ├── architecture.md             # Full architecture: 9-pass LLVM-18, TSan, 3-mode toolchain, GSPO/SAPO & ARCH_MOD v2
│   ├── model_survey.md             # Compact 2B–9B baseline survey (T4/L4)
│   ├── evidence/                   # Redacted Wave 1+2 benchmark JSONs (9 files), cu_ledger.json & README.md
│   └── research/                   # Dec 2026 deep research reports
│       ├── re_agent_and_toolchains.md    # Static vs Agentic RE, LLVM-18/xollvm, offline tool sandbox & verbatim scoring
│       ├── large_scale_rl_economics.md   # Colab G4 96GB, MoE Split-LoRA GSPO & compute economics
│       ├── large_models_2026.md          # Live-verified 12B–36B Dense & 16B–57B MoE audit
│       └── re_and_agentic_models.md      # Decompiler specialists vs agentic coders
├── src/obf_re_rl/
│   ├── protocol.py                 # Strict Pydantic v2 schemas (extra="forbid"), CorpusSplit, 9 passes & TimeBudgetPolicy
│   ├── registry.py                 # 12 typed PluginRegistry[T] extension points
│   ├── corpus/                     # Real C manifest, triple-disjoint split lock, fetcher, slicer & AST perturber
│   ├── verifier/                   # Compiler, cfg_profiler.py, llvm_passes/ (v0.4 9-pass), red_tools.py, TSan sandbox, scorer, FastAPI
│   ├── cloud/                      # Colab G4/session-reuse CLI, OpenAI-compat/Frontier API, mock, arch_mods/ (incl. state.py), remote workers
│   └── orchestrator/               # AsyncREAgentRunner, AgentContextManager, config loader, prompts, curriculum/PSRO & CLI
└── tests/                          # Protocol, LLVM/TSan (29), ARCH_MOD v2 (71), verifier E2E, harness, cloud & opaque-box tests/e2e/ (240)
```
*(In-progress M2/M3b/M3c modules — `src/obf_re_rl/toolchain.py`, `src/obf_re_rl/corpus/held_out_manifest.yaml`, `src/obf_re_rl/corpus/held_out_lock.json`, `tests/test_gspo_segmented_oracle.py`, `tests/test_toolchain_modes.py`, and `tests/test_corpus_splits_and_bridge.py` — complete the 0-CU pre-Gate-3A stack per [`docs/roadmap.md`](docs/roadmap.md).)*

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

The verifier image bakes the Wave 1+2 locked **`probe_pack_v2`** legacy benchmark (7 tasks / 5 pinned repos: `miniz`, `SipHash`, `cJSON`, `picohttpparser`, `tiny-AES-c` — preserved as `val` tag `legacy_probe_pack_v2`) alongside the M2 triple-disjoint real C corpus (**92 real C functions across 31 pinned permissive repos**: `58 train` / `14 val` / `20 final_held_out` physically locked behind `OBF_RE_RL_ALLOW_HELD_OUT=1` + SHA-256 lockfile, plus Train-only synthetic C & `CC0-1.0` `LLM4Binary/decompile-eval` bridge), compiles the Apache-2.0 **LLVM-18 v0.4 NPM obfuscation plugin** (`libObfPass.so`: **9 thread-safe, TSan/ASan/UBSan-clean passes** — `mba_sub`, `const_enc` v2, `bcf` w/ entry-block `alloca`, `cff` w/ `mba_state=1`, `ind_br`, `bb_split`, `inst_sub` w/ `poly_mba`, `opaque_loop`, `stack_alias`; zero SRE-Bench §B.8 notices), ships the 0-CU LLVM-18 IR/CFG static profiler (`cfg_profiler.py`) and multi-threaded **TSan `runner-v4`**, and bundles the native/Python **offline Red RE workstation stack** (`radare2`, `r2pipe`, `capstone`, `unicorn`, `z3-solver`, plus optional `r2ghidra` — zero JVM, zero `ptrace`) so everything runs **100% offline** as non-root `uid 10001` with read-only rootfs, `cap_drop: [ALL]`, and `no-new-privileges`.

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
- `GET /v1/corpus/tasks` — list sliced real C targets with optional `split`, `exclude_splits`, and `tag` query filters (`final_held_out` locked behind `OBF_RE_RL_ALLOW_HELD_OUT=1` returning `HTTP 403` when locked)
- `POST /v1/corpus/sample` — sample a target (honoring `split`/`exclude_splits`/`tag` and `HTTP 403` held-out lockout) and apply validated anti-memorization perturbation (cached server-side; set HTTP timeout >= 120s for cold first-call ASan validation)
- `POST /v1/verify/obfuscation` — compile/strip/disassemble/sandbox-test Blue Level-1 C **or** Level-2 9-pass `PassPipelineSpec` (`clang -O2 -fpass-plugin=...`, supporting `region`, `dual_stage`, and opt-in multi-threaded TSan)
- `POST /v1/verify/deobfuscation` — verify Red recovered C against hidden perturbed `liborig.so`, score compression & time-efficiency reward, and compute coupled Blue reward
- `POST /v1/score/episode` — compute coupled Blue↔Red adversarial rewards
- `POST /v1/session/red/start` — provision an isolated offline RE workstation exposing read-only stripped `libobf.so` + `abi.h` and writable persistent `notes.md` / `draft.c`, auto-classifying `difficulty_tier` & wall-clock `time_budget_sec` from binary complexity
- `POST /v1/session/red/tool` — execute one bounded RE tool call (`inspect_binary` including `mode="notes"|"draft"`, `run_python_analysis`, `probe_emulate` [`<= 16` vectors/call], `compile_and_check_c` [`10` stratified visible vectors, real `clang -O2` diagnostics & concrete counterexample diffs]) with live wall-clock enforcement & `+30s` submit grace
- `POST /v1/session/red/submit` — tear down the ephemeral session and grade `recovered_c_code` authoritatively against hidden perturbed `liborig.so`

---

## 3. Real-World RE Workstation, Time Governance & Context Compaction

Rather than throttling agents with toy 4-step / 8-probe / 4K-token caps, `obf-re-rl` simulates a realistic air-gapped Linux reverse-engineering workstation governed by wall-clock time:

- **Real Workstation State & Iterative Compiler/Diff Feedback**: Every Red session opens with stripped `libobf.so`, target `abi.h`, ELF/binary triage metadata, and writable scratchpad files (`notes.md`, `draft.c`) persisted across `run_python_analysis` (`z3`/`capstone`/`unicorn`) and `compile_and_check_c` (which returns real `clang -O2` warnings/errors, `.text` compression ratio, and exact concrete input/output mismatch counterexamples vs `libobf.so`, while keeping the hidden perturbed `liborig.so` & fuzz suite unseen until final grading). Default safety nets are generous (`max_steps: 32`, `probe_budget: 64`, `session_ttl_sec: 1800.0`).
- **Difficulty-Aware Wall-Clock Time Budgets (`TimeBudgetPolicy`)**: `estimate_task_time_budget()` auto-assigns per-task deadlines from obfuscated binary complexity (`text_bytes`, `disasm_lines`, `cfg_blocks`, `size_ratio`) unless explicitly overridden:
  - `easy` (`<150` asm lines, e.g. `pico_*`, `tinyaes_mixcolumns`, `cjson_parse_hex4`): **`240s` (4 min)**
  - `medium` (`150–650` asm lines, e.g. `miniz_adler32`, `cjson_utf16_literal_to_utf8`): **`420s` (7 min)**
  - `hard` (`>650` asm lines / full 4-pass to 9-pass CFF+MBA+IndBr, e.g. `siphash_2_4`): **`600s` (10 min)**
  - `extreme`: **`900s` (15 min)**, all with a **`+30s` submit grace window** and **automatic grace-period finalization** of the best verified `compile_and_check_c` draft (`BestDraftTracker`) so verified work is never lost to a last-second clock tick.
  - **Verbatim Agentic Reward Formulas ([`src/obf_re_rl/verifier/scoring.py`](src/obf_re_rl/verifier/scoring.py))**:
    - Passing Red (`red_solo_reward`, L738): `R_Red = 0.60 + 0.25 * Q_comp + 0.15 * E_time`, where `Q_comp = 0.65 * rec + 0.35 * cfg_rec` and `E_time = exp(-0.8 * clip(elapsed_sec / time_budget_sec, 0, 2))` (fallback `exp(-0.35 * tool_cost)`), rewarding fast wall-clock completion without penalizing helpful exploratory tool calls inside budget.
    - Coupled Blue (`couple_episode`, L800): `R_Blue = 0.25 * R_solo + 0.55 * R_adv + 0.20 * anti_tool`, where `R_adv = 1.0 - (0.5 + 0.5 * Q_comp)` if Red passes SLA else `1.0`, and `anti_tool = 0.65 * (1 - exp(-0.8 * time_frac)) + 0.35 * (1 - exp(-0.35 * eff_cost))`. Anti-cheat violations always score `-2.0`; optional smoother failed-episode shaping (`plugin_params["process_shaping_ablation"] = True`) remains strictly negative in `[-0.85, -0.10]`.
- **Live Per-Turn Clock & Context Headers**: Every turn begins with exact workstation telemetry:
  `[WORKSTATION CLOCK: remaining 312s / 420s (74% left) | Difficulty: MEDIUM | Context: 18,420 / 131,072 tok (14%) | Turn 4 | Probes left: 62/64]`
  `[WORKSPACE: Workspace files: abi.h, libobf.so, notes.md, draft.c | Best draft: compiles=yes, local_diff=10/10 match, comp=2.45x]`
  When `<60s` or `<25%` remains, an explicit `URGENT:` warning prompts immediate finalization (`compile_and_check_c` -> `submit_final_c`).
- **Dual-Mode Context Compaction (`AgentContextManager`)**:
  1. **Agent-Invoked `compact_context` Meta-Tool** (zero sandbox cost): The model explicitly folds bulky older disassembly/stdout dumps into a `<compacted_working_memory>` checkpoint while preserving pinned `abi.h`, binary triage digest, `notes.md`, latest verified `draft.c`, confirmed invariants, and live clock.
  2. **Automatic Dual-Stage Compaction** at `compact_trigger_ratio * max_context_tokens` (default `0.75`): *Stage A* losslessly prunes bulky older tool observations to digests + SHA-256/line counts while keeping recent turns verbatim; if context stays above `compact_stage_b_ratio` (`0.65`), *Stage B* invokes the live LLM (`build_compaction_summarizer_messages`) to synthesize a fresh `<compacted_working_memory>` checkpoint and opens a new RL trajectory segment.
- **Full Open Contexts & Async Multi-Instance Concurrency (`AsyncREAgentRunner`)**: Opens **64K–128K** context on `G4`/`A100-80GB` (`Qwen3-Coder-30B-A3B` 128K takes only ~12 GiB KV cache!) and **24K–32K** on `L4`, dynamically sizing per-turn `max_tokens` to fill available context (no 4K cap) and executing **16–32 concurrent async RE episodes** (`7 tasks × n` parallel instances) via `asyncio` + `httpx.AsyncClient` without batch-lockstep stalls.

### 3B. Production 3-Mode Heuristic Adversarial Toolchain & Frontier Evaluation CLI

Powered by co-evolving **`OBF-RED-MONSTER`** and **`OBF-BLUE-MONSTER`** (`obf_re_rl.toolchain.ToolchainEngine`, wired into `obf-re-rl` CLI; see [`docs/roadmap.md`](docs/roadmap.md) & [`docs/architecture.md`](docs/architecture.md)):

1. **Mode 1 — Standard Reverse Engineering (`obf-re-rl re` / `obf-re-rl deobfuscate`)**: Runs `OBF-RED-MONSTER` inside the air-gapped RE workstation (`radare2`/`capstone`/`unicorn`/`z3`/`notes.md`/`draft.c`/`compile_and_check_c`) to recover clean, verified, compressed C11.
2. **Mode 2 — Standard Obfuscation (`obf-re-rl obfuscate --mode standard`)**: Computes 0-CU LLVM-18 IR/CFG `<cfg_profile>` telemetry (`cfg_profiler.py`) and queries `OBF-BLUE-MONSTER` directly (`red_attack_rounds == 0`) to emit a 9-pass LLVM-18 v0.4 obfuscated `.so` verified for 100% functional equivalence + ASan/UBSan + multi-threaded TSan + SLA.
3. **Mode 3 — Boost / Hybrid Adversarial Obfuscation (`obf-re-rl obfuscate --mode boost|adversarial|hybrid --rounds 3`)**: Closed-loop test-time **heuristic adversarial hardening** where `OBF-BLUE-MONSTER` iteratively mutates candidate 9-pass IR / L2.5 Hybrid C+IR transforms conditioned on deterministic 8-tag `AttackDiagnosticReport` + `<boost_critique>` from live `OBF-RED-MONSTER` attacks (plus optional Cross-Arch Secondary Red Critic), emitting the strictly SLA/TSan-passing binary maximally resisting our strongest Red Monster alongside `boost_trace.json`.
4. **Turnkey Blind Frontier Evaluation (`obf-re-rl eval-frontier-api`)**: Evaluates proprietary frontier APIs (OpenAI `/v1/responses` e.g. `gpt-6-cyber`, Anthropic `/v1/messages` with silent-fallback detection, Gemini) under identical blind harnesses when the user provides API keys, strictly tagging every report with `direct_local_open_weight`, `direct_proprietary_api`, or `published_literature_anchor` with **zero fabricated scores**.

```bash
# 1. Standard Reverse Engineering (Mode 1)
obf-re-rl re --config configs/phase3d_eval_toolchain.yaml --task-id siphash_2_4 --output-c recovered.c

# 2. Standard Obfuscation — fast, SLA + TSan verified, 0 Red attack rounds (Mode 2)
obf-re-rl obfuscate --config configs/phase3d_eval_toolchain.yaml --mode standard --task-id siphash_2_4 --output-so obf_std.so

# 3. Boost / Hybrid Adversarial Obfuscation — closed-loop Red-hardened (Mode 3)
obf-re-rl obfuscate --config configs/phase3d_eval_toolchain.yaml --mode hybrid --rounds 3 --candidates-per-round 2 \
  --task-id siphash_2_4 --output-so obf_boost.so --output-trace boost_trace.json

# 4. Turnkey Frontier API dry-run / blind evaluation (requires user API key for live calls)
obf-re-rl eval-frontier-api --config configs/phase3d_eval_toolchain.yaml --provider openai --model gpt-6-cyber --dry-run
```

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

## 4. Deep Architecture Customization in Post-Training (`ARCH_MOD_REGISTRY` — 9 Live Plugins)

Post-training in `obf-re-rl` is not restricted to fixed-graph LoRA. Declare composable architecture mutations directly on `ModelSpec.arch_mods` in any YAML profile; `grpo_step.py` applies them prior to PEFT/optimizer initialization, verifies Step-0 numerical & probability identity (`logits_identity_verified`, `prob_distribution_identity_verified`), persists ALL modified/added tensors fail-closed via [`src/obf_re_rl/cloud/arch_mods/state.py`](src/obf_re_rl/cloud/arch_mods/state.py) (`arch_mods_weights.pt` + SHA-256 `arch_mods_manifest.json`), isolates Step-0 base reference logprobs via `disable_arch_mods(model)` for zero-drift KL, and exports vLLM-ready merged weights with unbiased IEEE-754 `fair_cast_export_bf16`:

```yaml
# Dual-Monster zero-plugin native vllm v0.34.0 architecture specs (live param names from plugins.py)
red_model:
  model_id: Qwen/Qwen3.6-35B-A3B
  architecture: moe
  params_b: 35.95
  active_params_b: 3.0
  dtype: bfloat16
  max_model_len: 65536
  arch_mods:
    - name: native_shared_expert_width_expansion  # ARCH-1+: widens 40L + mtp.layers.0 shared_expert (lossless qwen3_5_mtp)
      params: { target_intermediate_size: 1536, expand_mtp: true, train_new_slice_only: true, freeze_routers: true }
    - name: semantic_domain_vocab_extension       # ARCH-3: 32 RE/LLVM tokens, subword_mean init, Step-0 logit & prob identity
      params: { init_strategy: subword_mean, mask_new_tokens_step0: true, train_embeddings: true, train_new_tokens_only: true }
    - name: aux_verifier_value_head               # ARCH-5: training-only SwiGLU value head (stripped on vLLM export)
      params: { hidden_dim: 512, num_outputs: 3, zero_init: true }

blue_model:
  model_id: Qwen/Qwen3-Coder-30B-A3B-Instruct
  architecture: moe
  params_b: 30.53
  active_params_b: 3.3
  dtype: bfloat16
  max_model_len: 131072
  arch_mods:
    - name: native_qwen3_moe_shared_expert_injection  # ARCH-2: native vllm v0.34.0 shared_expert + standalone HF auto_map
      params: { shared_expert_intermediate_size: 1024, freeze_routers: true, freeze_ple: true }
    - name: dense_top_block_expansion                 # ARCH-4 (ablation-gated): top dense planning blocks in mlp_only_layers
      enabled: false
      params: { num_new_layers: 2, train_new_layers: true }
    # Legacy plugins also registered & preserved: special_tokens_resize (train_embeddings),
    # moe_shared_expert_adapter (layer_indices), identity_block_expansion (insert_after_indices), rope_yarn_scale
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

### GPU Right-Sizing Guide (Observed Dec 8, 2026 Colab Pro+ Rates)

> **Non-SLA Observation Disclaimer (Dec 8, 2026)**: Observed Colab Pro+ burn rates (`G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr`), `3`-GPU concurrency caps, and the `2,500.00 CU` initial balance (`2,446.03 CU` remaining after Wave 1+2) are **account- and date-specific point-in-time observations** via `colab usage`, **NOT Google Colab SLA guarantees**.

| Tier | Config | Observed Dec-8 Rate | Open Context & Concurrency | Precision / Training Stack | Best For |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **T4 (16 GB)** | `configs/default_t4.yaml` | **`1.32 CU/hr`** | `4K–8K` ctx | FP16 / NF4 / MXFP4 (**no BF16/FP8**) | Deprecated for RL/probing — use L4 vLLM instead |
| **L4 (24 GB)** ★ | `configs/default_l4.yaml`, `configs/phase3b_l4_harvester.yaml` | **`2.73 CU/hr`** | **`24K–32K` ctx**, `14–16`-way async | **Native BF16 + FP8 + Marlin W4A16** / 4-bit QLoRA | **Off-Policy Trajectory Harvester (`2×L4` Marlin W4A16, 28 agents @ `5.46 CU/hr`) & Compact Eval Tier** (`~896 h` per `2,446.03 CU`): `Qwen3-Coder-30B-A3B` W4A16 (`32K` ctx), `Qwen3-14B` FP8 (`24K` ctx) |
| **A100-80GB** | `configs/default_a100.yaml` | **`13.10 CU/hr`** | **`64K` ctx**, `instances_per_gpu: 2`, `24`-way async | **Native BF16** (no native FP8) | Automatic fallback (`fallback_gpu_tier: A100_80GB`) & dual-model 8B–14B single-card packing |
| **G4 (96 GB Blackwell)** ★★ | `configs/default_g4.yaml`, `configs/phase3{a..d}_*.yaml` | **`12.35 CU/hr`** | **`64K–128K` ctx**, `instances_per_gpu: 1..3`, `28`-way async | **Native BF16 + FP8**, persistent single-`G4` in-place `Rollout -> Stop -> Train -> Reload`, **Split-LoRA GSPO/SAPO** (`eps_low=3e-4, eps_high=4e-4`, frozen routers, `kv_cache_dtype=auto`, `max_num_seqs=64` std / `32` hybrid) | **Primary Dual-Monster Flagship Tier (`~198 h` per `2,446.03 CU`, +16 GB & cheaper than A100-80GB)**: **`OBF-RED-MONSTER`** (`Qwen3.6-35B-A3B` + `ARCH-1+` MTP) & **`OBF-BLUE-MONSTER`** (`Qwen3-Coder-30B-A3B-Instruct` + `ARCH-2`) |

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

Two live Colab Pro+ GPU waves (**Wave 1**: 14-model 4-tier screening, `33.61 CU`; **Wave 2**: Full-Context `32K–128K`, wall-clock time-budgeted, real-workstation & 1-card 2-engine 28-agent rematch, `20.36 CU`; **`53.97 CU` cumulative**, **`2,446.03 CU` remaining**, **`0` active sessions**) evaluated candidate models on the locked **`probe_pack_v2`** suite (7 real C tasks with anti-memorization AST perturbations + LLVM-18 4-pass obfuscation verified under our air-gapped Docker verifier). Full benchmark tables, redacted JSONs, the reconciled CU ledger, and the `2,446.03 CU` Dual-Monster campaign plan are published in **[`docs/probe_results.md`](docs/probe_results.md)**, **[`docs/evidence/README.md`](docs/evidence/README.md)** ([`cu_ledger.json`](docs/evidence/cu_ledger.json)), and **[`docs/roadmap.md`](docs/roadmap.md)**.

> **Metric Honesty Note**: On max-difficulty Wave-2 `probe_pack_v2`, **strict `full pass@1` (100% hidden fuzz + SLA pass) was `0/14 (0.00%)`** across all evaluated base models — never conflate `compile_rate` (`42.86%` on `Qwen3.6-35B-A3B`) or compiling-only `.text` compression (`6.29×` / `14.74×`) with verified solves. Breaking this 0% cliff via `S0 -> S1 -> S2` curriculum, `DEFAULT_CHECK_VISIBLE_VECTORS=10`, RFT, and Train-only HDPO/DualOPSD is the core Phase 3A–3B objective in [`docs/roadmap.md`](docs/roadmap.md).

| Role | Live-Verified Winner | Tier & Dec-8 Rate | Headline Empirical Metrics (Wave 1 + Wave 2 Full-Context Rematch) |
| :--- | :--- | :---: | :--- |
| **`OBF-BLUE-MONSTER` Backbone & L4 Harvester** | **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** | `G4 96 GB` (`12.35/hr`) & `L4 24 GB` W4A16 (`2.73/hr`) | **`128K` BF16**: `57.14%` static compile (`0%` trunc), `18`-turn counterexample loop (`4/4` local diff, **`14.74×` compiling `.text` compression**, `34/44` hidden vecs; `0/14` full pass@1), **75%** Blue L2 pass (`+0.483`), `377.5 tok/s`; **`32K` L4 W4A16**: **245 turns / 14 concurrent agents (`0` crashes)**, **130 tool calls**, **5 autonomous `compact_context` saves (`-41,056` tok / `-82.5%`)** in **`0.94 CU`**! |
| **`OBF-RED-MONSTER` Backbone & Blue Co-Flagship** | **`Qwen/Qwen3.6-35B-A3B`** | `G4 96 GB` (`12.35 CU/hr`) | **`64K` BF16 Workstation Rematch**: compile jumped **`0.00% -> 42.86% (6/14)`** (`0/14` full pass@1), **`6.29×` compiling `.text` compression** (`10.99×` `miniz_adler32`, `8.64×` `siphash_2_4`), `62` tool calls, `7` grace auto-submits, **`474.7 tok/s` agentic / `688.4 tok/s` static**, **#1 Blue L2 (`75%` pass, `+0.562` rew)** |
| **Compact L4 / Dual-Packing Winner** | **`Qwen/Qwen3-14B`** *(FP8 on L4 / BF16 2-Engine G4)* | `L4 24 GB` (`2.73/hr`) / `G4` Dual | **35.71%** static compile on L4 FP8; **`21.43%` agentic compile (`42` tool calls)** at **`64K` BF16** while co-packed with `R1-8B` (**2 engines, 28 concurrent agents on ONE `G4`**, `88.78%` VRAM, **`557.86 tok/s` combined**) |
| **Wave-1 Fast L4 Compact Baseline** | **`Qwen/Qwen3.5-4B`** *(`enable_thinking=False`)* | `L4 24 GB` (`2.73 CU/hr`) | **`239.0 tok/s`**, **`17.61×` KV concurrency**, direct ablation cut truncation `100% -> 28.57%` & lifted compile `0% -> 14.29%` *(Phase-3 devotes 100% of `2,446.03 CU` to the two flagship Monster Models per [`docs/roadmap.md`](docs/roadmap.md))* |

**Key Empirical Takeaways** (see [`docs/probe_results.md`](docs/probe_results.md) & [`docs/evidence/README.md`](docs/evidence/README.md)):
- **Opening `64K–128K` context + right-sized per-turn `max_tokens` (`10K–16K`) + real workstation tools completely eliminated the 4K `<think>` truncation cliff**: `Qwen3.6-35B-A3B` leaped from `0.00% -> 42.86%` compile (`6.29×` compiling `.text` compression), while unconstrained `max_tokens=28672` on `DeepSeek-R1-0528-Qwen3-8B` proved that uncapped single-turn thinking monologues starve multi-turn tool calls (`244.5K` `<think>` tokens across `0.21` turns/ep).
- **Single-GPU Multi-Instance Packing (`instances_per_gpu: 2`) works cleanly in production**: ONE 96 GB `G4` simultaneously served two isolated 64K BF16 `vllm serve` engines (`R1-8B` + `Qwen3-14B`, `0.42 + 0.49` util = `86,900 / 97,887 MiB` = `88.78%` VRAM) driving **28 concurrent async RE agents** at **`557.86 tok/s`** peak generation throughput.
- **Autonomous `compact_context` + Grace-Period Auto-Submit work autonomously on real models**: `Qwen3-Coder-30B-A3B-Instruct` invoked `compact_context` 6 times across live runs (compressing trajectories by **`82.5%`**, e.g. `11,427 -> 1,665` tokens, saving `54,911` cumulative tokens with `0` context overflows), while `BestDraftTracker` grace finalization preserved verified `draft.c` builds at wall-clock expiry.
- **MoE W4A16 beats Dense 27B Hybrid on 24 GB `L4`**: `Qwen3-Coder-30B-A3B-Instruct` Marlin W4A16 (`15.6 GiB`, 4 KV heads) ran 14 concurrent `32K`-ctx agents (`245` turns) on a single `2.73 CU/hr` `L4`, whereas dense `Qwen3.8-27B-AWQ-INT4` (`18.4 GiB` + 48 Gated DeltaNet layers requiring vLLM `832`-token unified Mamba+KV pages) requires `G4` 96 GB for 14-stream 32K–64K serving.
- **Single-shot decompilers (`AutoDecompiler-*`) collapsed** (`AutoDecompiler-6.7B-e2e`: `7.14%` compile / `SIGSEGV`; `AutoDecompiler-30B-e2e`: 4× vLLM CUDA OOM on G4), and **Blue Level-2 LLVM-18 pass pipelines work on Day 1** (`100%` parse, `75%` SLA pass, `+0.483..+0.562` reward).

---

## Documentation & License

- **[Dual-Monster Project Roadmap & `2,446.03 CU` Stage-Gated Plan](docs/roadmap.md)**
- **[Redacted Empirical Evidence Archive & Reconciled CU Ledger (`cu_ledger.json`)](docs/evidence/README.md)**
- **[Empirical Model Selection Report & Full-Context Workstation Rematch (Live Colab Pro+ Sweep)](docs/probe_results.md)**
- [Architecture: 9-Pass LLVM-18 v0.4, TSan, 3-Mode Toolchain, Verbatim Rewards, GSPO/SAPO & `ARCH_MOD` v2](docs/architecture.md)
- [RE Agents, LLVM-18 Obfuscation Toolchains & Offline Sandbox Research](docs/research/re_agent_and_toolchains.md)
- [Large-Scale RL, Colab Pro+ `G4` & MoE GSPO Economics](docs/research/large_scale_rl_economics.md)
- [Live-Verified 12B–36B Dense & 16B–57B MoE Survey (Dec 2026)](docs/research/large_models_2026.md)
- [RE-Specialized vs. Agentic Coding Models Audit](docs/research/re_and_agentic_models.md)
- [Compact 2B–9B Baseline Survey](docs/model_survey.md)
- Licensed under the [Apache License, Version 2.0](LICENSE) (Copyright 2026 JDK8u341).
