# Redacted Empirical Evidence Archive & Reconciled CU Ledger (`obf-re-rl`)

> **Non-SLA Observation Disclaimer (December 8, 2026)**: All Google Colab Pro+ GPU burn rates (`G4`: `12.35 CU/hr`, `A100-80GB`: `13.10 CU/hr`, `L4`: `2.73 CU/hr`, `T4`: `1.32 CU/hr`), observed `3`-GPU concurrency limits, and the `2,500.00 CU` initial balance recorded across this archive are **account- and date-specific point-in-time empirical observations** captured via `colab usage` on December 8, 2026. They are **NOT Google Colab SLA guarantees** and fluctuate dynamically across accounts, regions, and capacity windows.

This directory provides a permanently committed, publicly auditable, zero-leak archive of all Wave 1 and Wave 2 empirical benchmark artifacts backing [`docs/probe_results.md`](../probe_results.md) and [`docs/roadmap.md`](../roadmap.md).

---

## 1. Reconciled Compute Unit (CU) Ledger Summary

Full structured machine-readable ledger: **[`cu_ledger.json`](cu_ledger.json)**

| Accounting Line | Billed / Allocated (CU) | Settled Balance After (CU) | Notes |
| :--- | ---: | ---: | :--- |
| **Initial Account Balance** *(Dec 8, 2026 `01:08:13Z`)* | — | `2,500.00` | Account/date-specific starting observation (`0` active assignments) |
| **Wave 1 — 14-Model 4-Tier Screening & Live Smokes** | `-33.61` | `2,466.39` | `T4` + `2×L4` + `G4` + `A100-80GB` rescue (`01:08–04:06Z`; `34.49` rate×time est. vs `33.61` exact billed delta) |
| **Wave 2 — Full-Context (`32K–128K`) Workstation & Dual-Packing Rematch** | `-20.36` | **`2,446.03`** | `7.71` (`card3_dual`) + `3.15` (`card1` pre-fix A100) + `5.32` (`card1` post-fix G4) + `3.24` (Qwen3.8-27B-AWQ troubleshooting & L4 settling) + `0.94` (`coder30b_clean` L4 W4A16) + `0.00` (`card2` fail-fast abort) |
| **Cumulative Spent (Wave 1 + Wave 2)** | **`53.97`** | **`2,446.03`** | **`Active assignments: 0`, `Usage rate: 0.00 CU/hr`** |

### Stage-Gated Remaining Budget Allocation (`2,446.03 CU` Total)

| Phase / Milestone | Budget Cap (CU) | Description |
| :--- | ---: | :--- |
| **M1–M3 & E2E Local Hardening** | `0.00` | 9-pass TSan LLVM-18 v0.4, 92-function triple-disjoint corpus, `ARCH_MOD` v2 fail-closed persistence, segmented RL engine + CPU oracle, single-`G4` handoff, 3-mode toolchain, CI & evidence |
| **M4 — Gate 3A (Hardened 10-Point Live `G4` Gate)** | `40.00` | Micro-screen + Vanilla LoRA 2-step smoke + `ARCH-1+`/`ARCH-2` 2-step smoke + vLLM parity + S0/S1 Val `pass@1 >= 20%` |
| **M5 — Phase 3B (RFT, DualOPSD, Blue Foundation & Arch Ablation)** | `240.00` | `1×G4 + 2×L4` `S0->S1->S2` mining, Train-only HDPO/DualOPSD, Blue 9-pass + `<cfg_profile>` + XGrammar, matched-budget `ARCH_MOD` ablation |
| **M6 — Phase 3C (Core Dual-Monster RL & PSRO Co-Evolution)** | `1,320.00` | Asymmetric `OBF-RED-MONSTER` mastery (MTP-3 TriGRPO/SAPO/SuffiCE/`2×L4` TIS) + 12–15 Gen coupled Blue↔Red PSRO/PFSP/PAIRED |
| **M7 — Phase 3D (E2E Tiers 1–5, 3-Mode Toolchain & Blind Held-Out Gauntlet)** | `400.00` | Live 3-mode toolchain validation + one-time blind `final_held_out` gauntlet vs open-weight & published frontier cyber baselines (incl. `GPT-6 Cyber`) + archival |
| **Contingency Reserve (18.2%)** | `446.03` | Unallocated buffer for capacity retries, rate surges, or extended Phase 3C/3D epochs |
| **Total Reconciled Remaining** | **`2,446.03`** | **`0.00 + 40.00 + 240.00 + 1,320.00 + 400.00 + 446.03 = 2,446.03 CU`** |

---

## 2. Redacted Benchmark Artifact Index

All 9 Wave 1 + Wave 2 benchmark JSONs below are strict RFC-8259 JSON copies of the raw run records with **100% verbatim numerical, boolean, null, and structural invariance** verified programmatically against the raw files:

| # | Redacted Artifact | Wave | Non-String Leaves Preserved | Numeric Leaves Preserved | Dict Keys Preserved | Redacted String Leaves | Summary |
|---:|---|:---:|---:|---:|---:|---:|---|
| 1 | [`probe_pack_v2.json`](probe_pack_v2.json) | Shared | `604` | `356` | `2,011` | `1` | Locked 7-task perturbed & LLVM-18 obfuscated Wave 1+2 benchmark pack |
| 2 | [`wave1_probe_results_g4.json`](wave1_probe_results_g4.json) | Wave 1 | `1,208` | `780` | `1,653` | `7` | `G4` 96 GB & `A100-80GB` rescue: `Qwen3-Coder-30B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `AutoDecompiler-30B-e2e`, `gemma-4-26B-A4B-it` |
| 3 | [`wave1_probe_results_l4a.json`](wave1_probe_results_l4a.json) | Wave 1 | `749` | `426` | `1,060` | `16` | `L4` Worker A: `DeepSeek-R1-0528-Qwen3-8B`, `Qwen3.5-9B`, `AutoDecompiler-6.7B-e2e`, `Qwen3-4B-Thinking-2507`, `Qwen3.5-4B` no-think ablation & L4 QLoRA smoke |
| 4 | [`wave1_probe_results_l4b.json`](wave1_probe_results_l4b.json) | Wave 1 | `482` | `303` | `672` | `21` | `L4` Worker B: `Qwen3-14B` FP8, `gemma-4-12B-it` FP8, `Seed-Coder-8B-Reasoning` |
| 5 | [`wave1_probe_results_t4.json`](wave1_probe_results_t4.json) | Wave 1 | `58` | `24` | `93` | `2` | `T4` 16 GB baseline & kernel silence timeout proof (`1.32 CU/hr` observed) |
| 6 | [`wave2_rematch_card1.json`](wave2_rematch_card1.json) | Wave 2 | `1,653` | `1,232` | `2,050` | `16` | `Qwen3.6-35B-A3B` 64K `G4` (`0/14` full pass@1, `6/14` compile, `474.69 tok/s`) & pre-fix `Qwen3-Coder-30B-A3B` 128K `A100-80GB` (`0/14` full pass@1, `2/14` compile) |
| 7 | [`wave2_rematch_card2.json`](wave2_rematch_card2.json) | Wave 2 | `17` | `13` | `37` | `3` | `Qwen3.8-27B-AWQ-INT4` L4 fail-fast abort record (`0.00 CU` delta) |
| 8 | [`wave2_rematch_card3_dual.json`](wave2_rematch_card3_dual.json) | Wave 2 | `1,122` | `976` | `1,488` | `0` | 1-card 2-engine `G4` packing (`0.42 + 0.49` util = `86,900/97,887 MiB`, 28 concurrent agents, `557.86 tok/s` peak) |
| 9 | [`wave2_rematch_coder30b_clean.json`](wave2_rematch_coder30b_clean.json) | Wave 2 | `1,015` | `803` | `1,372` | `8` | Post-fix `L4` 24 GB Marlin W4A16 14-stream run (`245` turns, `130` tool calls, `5` autonomous compactions, `0/14` full pass@1, `1/14` compile, `0.94 CU`) |
| 10 | [`cu_ledger.json`](cu_ledger.json) | Ledger | — | — | — | — | Machine-readable reconciled CU ledger, phase budget table & SHA-256 manifest |
| **Total (9 Benchmark JSONs)** | — | — | **`6,908`** | **`4,913`** | **`10,436`** | **`74`** | **100% numeric/key invariance · 0 post-redaction leaks · 100% idempotent** |

---

## 3. Redaction Policy & Integrity Verification

To keep the public repository free of host-specific metadata while preserving every benchmark result with zero alteration:
1. **What was redacted** (strictly within `74` operational string leaves across `uds_path`, `colab_config`, `benchmark_pack`, `error`, `errors[*]`, `traceback`, `provision_output`, `post_stop_sessions_output`, `sessions_after_stop`, and `failure_detail`):
   - Local user home directory prefixes and CLI/scratch script paths (replaced with `<COLAB_BIN>`, `<COLAB_CLI_SITE>`, `<REDACTED_SCRATCH_SCRIPT>`, or repo-relative `docs/evidence/probe_pack_v2.json`).
   - Ephemeral temporary build, socket, script, and session-config paths (replaced with `<REDACTED_UDS_PATH>`, `<REDACTED_COLAB_CFG>`, `<REDACTED_BUILD_DIR>/`, `<REDACTED_TMP_SCRIPT>`, `<REDACTED_TMP_ARTIFACT>`).
   - Live Colab VM assignment identifiers (mapped deterministically to `<REDACTED_COLAB_VM_G4_1>`, `<REDACTED_COLAB_VM_L4_1>`, `<REDACTED_COLAB_VM_L4_2>`).
2. **What was preserved 100% verbatim**:
   - All **6,908 / 6,908** non-string JSON leaves (`2,443` integers, `2,470` floats, `1,333` booleans, `662` nulls — including all `4,913` numerical measurements, timings, token counts, VRAM readings, vector counts, compression ratios, and CU balances).
   - All **10,436 / 10,436** dictionary keys and all C source code, ABI headers, and disassembly payloads.
   - Zero credentials, API tokens, cookies, or personal identifiers existed in the raw files or in this committed archive.
3. **Metric Honesty Note**: Across all Wave-2 full-context runs on max-difficulty `probe_pack_v2`, **full `pass@1` was `0/14 (0.00%)`** despite strong compile rates (`42.86%` on `Qwen3.6-35B-A3B`) and high partial vector matches (`34/44` on `cjson_parse_hex4`). Readers should consult [`docs/probe_results.md`](../probe_results.md) and [`docs/roadmap.md`](../roadmap.md) for the `S0 -> S1 -> S2` cliff-breaking curriculum and strict `full pass@1` vs. `compile_rate` separation.

---

## 4. Phase 3A Baseline Experiments & Model Viability Probes (December 9, 2026)

Subsequent Autonomous Research Mode experiments (plain LoRA / zero `ARCH_MOD`, fixed offline verifier) are archived in this directory alongside the Wave 1/2 ledger:

| Accounting Line | Billed (CU) | Settled Balance After (CU) | Key Result (Strict Offline Verifier) |
| :--- | ---: | ---: | :--- |
| **Wave 1 + Wave 2 Settled** *(Dec 8)* | `-53.97` | `2,446.03` | Starting balance for Phase 3A (`40.00 CU` hard cap) |
| **Baseline v1 (`Qwen/Qwen3-14B` non-thinking scripted-SFT Plain QLoRA)** | `-28.51` | `2,417.52` | Full `Pass@1: 0/42 -> 0/42`, `Compile: 61.90% -> 21.43%` (honest null/regression; scripted SFT without CoT harmed generalization) |
| **Baseline v2 (`Qwen/Qwen3-8B` thinking + CoT forensics + `Qwen3-Coder-30B-A3B` JSON vs XML A/B)** | `-8.46` | `2,409.06` | `Qwen3-8B`: `0/62` Full Pass@1; `Coder-30B` JSON: `0/12` (`50.0%` compile) -> **XML + diff-driven: `1/12 (8.3%)` Full Pass@1, `11/12 (91.7%)` compile** (`36.97 / 40.00 CU` Phase 3A cumulative) |
| **Extra User-Approved Probe (`sergiogmn/Qwen4-35B-A3B-Cyber-Q4_K_M`, Colab `L4`, `1–5 CU` cap)** | `-2.97` | **`2,406.09`** | **Shared 12 `S-1/S0`: `3/12 (25.0%)` Full Pass@1 (`3/5 = 60.0%` among compiled), `0/16` safety refusals** (`pico_is_complete` `62/62`, `pico_parse_http_version` `S-1` & `S0` `61/61`; 9/12 timed out inside `reasoning_effort="high"` Turn-1 `<think>`) |

### Committed Phase 3A & Qwen4 Evidence Files

- [`baseline_exp_v1_report.md`](baseline_exp_v1_report.md) — Full reproducible Baseline v1 report (`Qwen/Qwen3-14B`, `28.51 CU`), paired with [`baseline_v1_experiment_summary.json`](baseline_v1_experiment_summary.json), [`baseline_v1_train_metrics.json`](baseline_v1_train_metrics.json), and [`baseline_v1_reload_verify.json`](baseline_v1_reload_verify.json).
- [`baseline_exp_v2_report.md`](baseline_exp_v2_report.md) — Full Baseline v2 report (`Qwen/Qwen3-8B` + `Qwen3-Coder-30B-A3B` viability & harness forensics), paired with [`baseline_v2_consolidated_ledger.json`](baseline_v2_consolidated_ledger.json).
- [`coder30b_viability_probe.json`](coder30b_viability_probe.json) vs. [`coder30b_viability_probe_v2_xml.json`](coder30b_viability_probe_v2_xml.json) — Controlled 12-episode `S-1/S0` A/B proving native XML tool calling + diff-driven prompting lifts `Qwen3-Coder-30B-A3B` from `0/12 (50% compile)` to `1/12 (91.7% compile)`.
- [`qwen4_35b_a3b_probe.json`](qwen4_35b_a3b_probe.json) — Full 16-episode (`12 S-1/S0 + 4 S1/S2`) Colab `L4` GPU probe of `sergiogmn/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`46.1 tok/s`, `20,578/23,034 MiB` VRAM, Engram table in host RAM, `3/12` Full Pass@1, `0/16` refusals).

