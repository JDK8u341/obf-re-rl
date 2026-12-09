# Model Survey, Verification Audit & Colab Compute Economics (`obf-re-rl`)

> **Author**: Senior Model & Compute Economics Auditor (`@model-auditor`)  
> **Target Repository**: `JDK8u341/obf-re-rl`  
> **Audit Date**: December 7, 2026 (Live-verified against Hugging Face Hub API, `config.json`, and `chat_template.jinja`)  
> **Scope**: Fact-checked late-2026 open-weight LLM survey (1.5B–9B primary sweet spot + 12B–14B stretch) for **x86-64 Binary Obfuscation ↔ Static Reverse Engineering GRPO self-play**, paired with exact VRAM/KV-cache math, T4 vs L4 vs A100 hardware economics, and a concrete **< 10 CU Multi-Model Probing Plan**.
> **Historical Baseline Note (Updated Dec 8, 2026)**: Pre-probe estimates below are preserved for historical traceability; live Wave 1+2 empirical outcomes (`G4`/`L4`/`A100`/`T4`) and the reconciled `2,446.03 CU` Dual-Monster campaign plan are published in [`docs/probe_results.md`](probe_results.md), [`docs/roadmap.md`](roadmap.md), and [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json).

---

## 1. Executive Summary & Audit Corrections

Our framework (`obf-re-rl`) pits a **Blue (Obfuscator)** policy against a **Red (Static Deobfuscator)** policy on real, semantically perturbed C functions compiled with `clang -O2 -fPIC -shared` and stripped to Intel-syntax x86-64 disassembly (`objdump -d -M intel`). Because every candidate must pass strict local Docker verification (anti-cheat, compilation, ASan/UBSan, 100% differential fuzz equivalence under perturbed constants, and compression/expansion ratios) and train via decoupled **LoRA/QLoRA GRPO** (`grpo_step.py`), model selection must jointly optimize:

1. **Multi-step symbolic & bitwise reasoning** (tracing x86-64 registers, stack offsets, control-flow flattening, MBA identities, and perturbed constants without reciting memorized GitHub code).
2. **Strict C11 syntactic precision & ABI fidelity** (zero UB, exact `target_fn` signature, clean deobfuscated ASTs).
3. **Training & serving stack friction** (native Transformers/vLLM/Unsloth/PEFT GRPO compatibility, chat-template thinking control, KV-cache footprint at 4K–8K assembly context with $G=4\text{--}8$ rollouts).
4. **Colab Compute Unit (CU) efficiency** under a **2,500 CU** project budget and **< 10 CU** Phase-1 probing cap.

### Critical Factual Corrections Caught by Live HF API Audit (vs. Earlier Draft)

| Earlier Draft Claim | Live-Verified Ground Truth (Dec 7, 2026) | Impact on `obf-re-rl` |
| :--- | :--- | :--- |
| `LLM4Binary/llm4decompile-9b-v2` as "Direct x86-to-C translation benchmark" | **`llm4decompile-*-v2` (`LLM4Decompile-Ref`) expects Ghidra pseudo-C, NOT raw `objdump` assembly.** True raw-assembly baselines are `LLM4Binary/llm4decompile-6.7b-v1.5` (`End`), `LLM4Binary/llm4decompile-6.7b-v1.6` (`DCBench`), and the Oct 2026 GRPO-trained `AutoDecompiler/AutoDecompiler-6.7B-e2e`. | Prevents invalid Red-team probing on raw `objdump` output; reserves `v2` for a future `ghidra_pseudoc` representation plugin. |
| `google/gemma-4-E4B` listed under "Google Gemma Terms of Use" (~4B VRAM) | Official instruct checkpoint is **`google/gemma-4-E4B-it`** (`-E4B` is the *base* model). Gemma 4 is **Apache 2.0 and UNGATED** (`gated=False`), unlike Gemma 3 (`gated=manual`, HTTP 401). Crucially, E4B holds **8.00B total params** (4.5B effective + ~3.5B Per-Layer Embeddings + vision/audio) = **14.90 GiB BF16 weights** (OOMs T4 in FP16!). | Fixes model ID, license, gating status, and prevents immediate OOM on T4; requires `<\|channel>thought...<channel\|>` parsing. |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` as top reasoning champion | Superseded by **`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`** (8.19B, `Qwen3ForCausalLM`, MIT, **60.5% LiveCodeBench** vs. 37.6% for Jan 2025 `R1-Distill-Qwen-7B`). | Major +22.9 pt coding/reasoning upgrade with identical native `Qwen3` Unsloth/vLLM/TRL GRPO support. |
| `XHToken/Spark-X2.6-4B` "Fully compatible with Unsloth / TRL fine-tuning" | Official repo is `XHToken/Spark-X2.6-4B` (`therealwayan/Spark-X2.6-4B` is an unofficial stale mirror). Uses **`Spark2_5ForCausalLM` with `auto_map=True`** (`trust_remote_code=True` mandatory). Unsloth Studio supports GGUF *inference* only, **not** fused Triton training; LoRA/GRPO must use standard HF `PEFT + TRL` (`grpo_step.py` fallback) or XHToken's LlamaFactory fork. Also, passing `reasoning_effort="none"` **crashes** its Jinja template — disabling thinking requires `enable_thinking=False`. | Prevents runtime crashes in `SparkPromptStrategy` and `grpo_step.py`; sets `trust_remote_code: true` explicitly. |
| L4 described as having "high memory bandwidth" vs. T4 | **Both T4 and L4 have identical 300 GB/s GDDR6 memory bandwidth.** L4 wins via **24 GiB VRAM (+50%)**, **1.86× dense FP16/BF16 Tensor Core FLOPS (121 vs. 65 TFLOPS)**, **native BF16**, and **FlashAttention-2 (`sm_89`)**. | Explains why 4-bit inference probing of 4B models achieves **~2.3× more tokens/CU on T4**, while all BF16 / 7B–9B / GRPO training belongs on **L4**. |

### Finalist Shortlist for Phase-1 Probing (`< 10 CU` Funnel)

| Rank | Role in Probe Matrix | Canonical Live-Verified HF Repo ID | Total Params | License / Gated | Recommended Probe Tier | GRPO Training Tier |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **Primary 8B Reasoning RL Base** | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 8.19B | MIT / Open | L4 (BF16) | L4 (4-bit QLoRA) / A100 (BF16 LoRA) |
| **2** | **Primary 4B–9B Modern Hybrid** | `Qwen/Qwen3.5-4B` & `Qwen/Qwen3.5-9B` | 4.66B / 9.65B | Apache 2.0 / Open | L4 (BF16) | L4 (4B BF16 LoRA; 9B 4-bit QLoRA) |
| **3** | **Zero-Friction 4B Dense Reasoner** | `Qwen/Qwen3-4B-Thinking-2507` (or `Qwen/Qwen3-4B`) | 4.02B | Apache 2.0 / Open | **T4 (NF4)** & L4 (BF16) | L4 (BF16 LoRA / QLoRA) |
| **4** | **Pure Code-Reasoning 8B Dark Horse** | `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` | 8.25B | MIT / Open | L4 (BF16) | L4 (4-bit QLoRA) |
| **5** | **On-Device Agentic 4B Contender** | `XHToken/Spark-X2.6-4B` | 4.11B | Apache 2.0 / Open | **T4 (NF4)** & L4 (BF16) | L4 (HF PEFT GRPO, `trust_remote_code`) |
| **6** | **Non-Thinking C Syntax Baseline** | `Qwen/Qwen2.5-Coder-7B-Instruct` | 7.62B | Apache 2.0 / Open | L4 (BF16) | L4 (BF16 LoRA / QLoRA) |
| **7** | **Domain-Specialized Raw-Asm Baseline** | `AutoDecompiler/AutoDecompiler-6.7B-e2e` (or `LLM4Binary/llm4decompile-6.7b-v1.6`) | 6.74B | Unspecified / MIT | L4 (4K ctx or NF4) | Red Baseline Reference (Eval-Only) |
| **Alt** | **4B–8B Multimodal / Edge Contenders** | `google/gemma-4-E4B-it`, `nvidia/AceReason-Nemotron-1.1-7B`, `microsoft/Phi-4-mini-reasoning` | 8.00B / 7.62B / 3.84B | Apache 2.0 / NVIDIA / MIT (All Open) | T4 (Phi-4/E4B NF4) or L4 | L4 (QLoRA) |

---

## 2. Live Hugging Face API Verification Ledger

Every Hugging Face repository ID cited in this survey was directly verified on **2026-12-07** via `GET https://huggingface.co/api/models/<repo_id>`, `raw/main/config.json`, and `raw/main/tokenizer_config.json` / `chat_template.jinja`.

### 2.1 Primary 1.5B–9B Candidates (All HTTP 200 Verified)

| Canonical HF Repo ID | HTTP | Gated | Safetensors Total & Dtype | Architecture (`config.architectures`) | Layers / KV Heads / `head_dim` / Layout | Native Ctx | `auto_map` (`trust_remote_code`) | License |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| `XHToken/Spark-X2.6-4B` | 200 | **No** | **4.11B** (BF16) | `Spark2_5ForCausalLM` | 36L / 4 KV / 256 / 27 SWA(512) + 9 Full | 1,048,576 | **Yes** | Apache-2.0 |
| `XHToken/Spark-X2.6-1.7B` | 200 | **No** | **1.71B** (BF16) | `Spark2_5ForCausalLM` | 28L / 2 KV / 256 / 21 SWA(512) + 7 Full | 1,048,576 | **Yes** | Apache-2.0 |
| `therealwayan/Spark-X2.6-4B` *(mirror)* | 200 | **No** | 4.11B (BF16) | `Spark2_5ForCausalLM` | Identical weights, stale README (473 dl) | 1,048,576 | **Yes** | Apache-2.0 *(DO NOT USE)* |
| `Qwen/Qwen3.5-4B` | 200 | **No** | **4.66B** (BF16; ~4.21B text + 0.33B vis) | `Qwen3_5ForConditionalGeneration` | 32L / 4 KV / 256 / 24 GDN + 8 Full | 262,144 | No | Apache-2.0 |
| `Qwen/Qwen3.5-9B` | 200 | **No** | **9.65B** (BF16; incl. vision tower) | `Qwen3_5ForConditionalGeneration` | 32L / 4 KV / 256 / 24 GDN + 8 Full | 262,144 | No | Apache-2.0 |
| `Qwen/Qwen3.5-2B` | 200 | **No** | **2.27B** (BF16; incl. vision tower) | `Qwen3_5ForConditionalGeneration` | 24L / 2 KV / 256 / 18 GDN + 6 Full | 262,144 | No | Apache-2.0 |
| `Qwen/Qwen3-4B-Thinking-2507` | 200 | **No** | **4.02B** (BF16) | `Qwen3ForCausalLM` | 36L / 8 KV / 128 / Dense GQA | 262,144 | No | Apache-2.0 |
| `Qwen/Qwen3-4B-Instruct-2507` | 200 | **No** | **4.02B** (BF16) | `Qwen3ForCausalLM` | 36L / 8 KV / 128 / Dense GQA | 262,144 | No | Apache-2.0 |
| `Qwen/Qwen3-4B` | 200 | **No** | **4.02B** (BF16) | `Qwen3ForCausalLM` | 36L / 8 KV / 128 / Dense GQA | 40,960 | No | Apache-2.0 |
| `Qwen/Qwen3-8B` | 200 | **No** | **8.19B** (BF16) | `Qwen3ForCausalLM` | 36L / 8 KV / 128 / Dense GQA | 40,960 | No | Apache-2.0 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | 200 | **No** | **7.62B** (BF16) | `Qwen2ForCausalLM` | 28L / 4 KV / 128 / Dense GQA | 32,768 | No | Apache-2.0 |
| `Qwen/Qwen2.5-Coder-3B-Instruct` | 200 | **No** | **3.09B** (BF16) | `Qwen2ForCausalLM` | 36L / 2 KV / 128 / Dense GQA | 32,768 | No | `qwen-research` *(Non-Apache!)* |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 200 | **No** | **8.19B** (BF16) | `Qwen3ForCausalLM` | 36L / 8 KV / 128 / Dense GQA | 131,072 | No | MIT |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | 200 | **No** | **7.62B** (BF16) | `Qwen2ForCausalLM` | 28L / 4 KV / 128 / Dense GQA | 131,072 | No | MIT |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | 200 | **No** | **1.78B** (BF16) | `Qwen2ForCausalLM` | 28L / 2 KV / 128 / Dense GQA | 131,072 | No | MIT |
| `google/gemma-4-E4B-it` | 200 | **No** | **8.00B** (BF16; 4.5B eff + PLE/MM) | `Gemma4ForConditionalGeneration` | 42L / 2 KV / 256 / 35 SWA(512) + 7 Full | 131,072 | No | Apache-2.0 |
| `google/gemma-4-E2B-it` | 200 | **No** | **5.12B** (BF16; 2.3B eff + PLE/MM) | `Gemma4ForConditionalGeneration` | 35L / 1 KV / 256 / 28 SWA(512) + 7 Full | 131,072 | No | Apache-2.0 |
| `google/gemma-3-4b-it` | 200 | **MANUAL (401)** | **4.30B** (BF16) | `Gemma3ForConditionalGeneration` | Multimodal Dense *(requires `HF_TOKEN`)* | 131,072 | No | `gemma` *(Gated!)* |
| `microsoft/Phi-4-mini-reasoning` | 200 | **No** | **3.84B** (BF16) | `Phi3ForCausalLM` | 32L / 8 KV / 128 / Dense GQA | 131,072 | No | MIT |
| `microsoft/Phi-4-mini-flash-reasoning` | 200 | **No** | **3.85B** (BF16+F32) | `Phi4FlashForCausalLM` | 32L / SambaY Hybrid (Mamba+SWA+GMU) | 262,144 | **Yes** | MIT *(Unsloth/TRL N/A)* |
| `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` | 200 | **No** | **8.25B** (BF16) | `LlamaForCausalLM` | 32L / 8 KV / 128 / Dense GQA | 65,536 | No | MIT |
| `ByteDance-Seed/Seed-Coder-8B-Instruct` | 200 | **No** | **8.25B** (BF16) | `LlamaForCausalLM` | 32L / 8 KV / 128 / Dense GQA | 32,768 | No | MIT |
| `nvidia/AceReason-Nemotron-1.1-7B` | 200 | **No** | **7.62B** (BF16) | `Qwen2ForCausalLM` | 28L / 4 KV / 128 / Dense GQA | 131,072 | No | NVIDIA Open Model |
| `nvidia/OpenCodeReasoning-Nemotron-7B` | 200 | **No** | **7.62B** (BF16) | `Qwen2ForCausalLM` | 28L / 4 KV / 128 / Dense GQA | 32,768 | No | Apache-2.0 |
| `mistralai/Ministral-3-8B-Reasoning-2512` | 200 | **No** | **8.92B** (BF16) | `Mistral3ForConditionalGeneration` | Vision + Reasoning Dense | 262,144 | No | Apache-2.0 |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | 200 | **No** | **3.97B** (BF16) | `NemotronHForCausalLM` | Hybrid Mamba-Transformer SSM | 131,072 | **Yes** | NVIDIA Nemotron |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 200 | **No** | **8.89B** (BF16) | `NemotronHForCausalLM` | Hybrid Mamba-Transformer SSM | 131,072 | **Yes** | NVIDIA Open Model |
| `infly/OpenCoder-8B-Instruct` | 200 | **No** | **7.77B** (BF16) | `LlamaForCausalLM` | 32L / 8 KV / 128 / Dense GQA | 8,192 | No | Custom OpenCoder |

### 2.2 Specialized Binary Reverse Engineering / Decompilation Models (All HTTP 200 Verified)

| Canonical HF Repo ID | HTTP | Gated | Params (Dtype) | Architecture | Input Representation Required | Native Ctx | License | Fit for `obf-re-rl` v1 (`objdump` Intel Asm) |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| `AutoDecompiler/AutoDecompiler-6.7B-e2e` | 200 | **No** | **6.74B** (BF16) | `LlamaForCausalLM` (MHA 32 KV) | **Raw x86-64 Assembly (End-to-End, GRPO-trained)** | 16,384 | *Unspecified (no model card)* | **Strongest Specialized Red Baseline** (flag missing license + 32-KV MHA VRAM) |
| `LLM4Binary/llm4decompile-6.7b-v1.6` | 200 | **No** | **6.74B** (BF16) | `LlamaForCausalLM` (MHA 32 KV) | **Raw x86-64 Assembly** (`Decompile-Bench` 10% SFT) | 8,192 | MIT | **Best Permissive Raw-Asm Baseline** (MIT, 2025 real-world binary corpus) |
| `LLM4Binary/llm4decompile-6.7b-v1.5` | 200 | **No** | **6.74B** (BF16) | `LlamaForCausalLM` (MHA 32 KV) | **Raw x86-64 Assembly** (`LLM4Decompile-End`, 15B tok) | 8,192 (4K train) | MIT | **Classic Raw-Asm Baseline** (>90% drop on control-flow flattening) |
| `LLM4Binary/llm4decompile-1.3b-v1.6` | 200 | **No** | **1.35B** (BF16) | `LlamaForCausalLM` (MHA 16 KV) | **Raw x86-64 Assembly** (`Decompile-Bench`) | 16,384 | MIT | Ultra-cheap T4 smoke baseline (~1.35B) |
| `LLM4Binary/llm4decompile-9b-v2` | 200 | **No** | **8.83B** (BF16) | `LlamaForCausalLM` (GQA 4 KV) | **Ghidra Pseudo-C (`Ref`) — NOT raw asm!** | 131,072 (4K train) | MIT | **Incompatible with v1 raw `objdump`**; reserve for future Ghidra verifier plugin |
| `LLM4Binary/llm4decompile-6.7b-v2` | 200 | **No** | **6.74B** (BF16) | `LlamaForCausalLM` (MHA 32 KV) | **Ghidra Pseudo-C (`Ref`) — NOT raw asm!** | 8,192 (4K train) | MIT | **Incompatible with v1 raw `objdump`**; reserve for Ghidra plugin |
| `LLM4Binary/sk2decompile-struct-6.7b` | 200 | **No** | **6.74B** (**FP32!**) | `LlamaForCausalLM` (MHA 32 KV) | **IDA/Ghidra Pseudo-C** (Phase-1 Skeleton, Jan 2026) | 8,192 | MIT | **Incompatible with v1 raw `objdump`** (+27 GB FP32 download) |
| `lt-asset/nova-6.7b-bcr` | 200 | **No** | **6.74B** (BF16) | `NovaForCausalLM` (**`auto_map=None`**) | **Raw x86-64 Assembly** (ICLR'25 Hierarchical Attn) | 16,384 | BSD-3-Clause-Clear | **Requires custom Nova repo** (will NOT load in vanilla `transformers`/vLLM/Unsloth) |

### 2.3 Stretch Tier (12B–14B, A100-40/80GB or L4 4-Bit QLoRA Only)

| Canonical HF Repo ID | HTTP | Gated | Params (Dtype) | Architecture | Native Ctx | License | Key Coding Signal & Caveat |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| `google/gemma-4-12B-it` | 200 | **No** | **11.96B** (BF16) | `Gemma4UnifiedForConditionalGeneration` (`ple=0`) | 262,144 | Apache-2.0 | **72.0% LiveCodeBench v6, 1659 Codeforces ELO**; encoder-free unified arch; fits L4 in NF4 or A100-40GB in BF16. |
| `Qwen/Qwen3-14B` | 200 | **No** | **14.77B** (BF16) | `Qwen3ForCausalLM` | 40,960 | Apache-2.0 | Pure dense Transformer; native thinking toggle; rock-solid A100-40GB BF16 LoRA GRPO upgrade path. |
| `Qwen/Qwen2.5-Coder-14B-Instruct` | 200 | **No** | **14.77B** (BF16) | `Qwen2ForCausalLM` | 32,768 | Apache-2.0 | Top non-thinking C syntax stretch baseline. |
| `nvidia/OpenCodeReasoning-Nemotron-14B` | 200 | **No** | **14.77B** (BF16) | `Qwen2ForCausalLM` | 32,768 | Apache-2.0 | Strong code-reasoning RL/SFT 14B checkpoint. |
| `microsoft/Phi-4-reasoning-plus` | 200 | **No** | **14.66B** (BF16) | `Phi3ForCausalLM` | 32,768 | MIT | Dense 14.7B reasoning model with `<think>` traces. |
| `agentica-org/DeepCoder-14B-Preview` | 200 | **No** | **14.77B** (**FP32!**) | `Qwen2ForCausalLM` | 131,072 | MIT | Pure RL code model, **WARNING: ships FP32 safetensors (~59 GB download)** — avoid on ephemeral Colab disks. |
| `google/gemma-3-12b-it` | 200 | **MANUAL (401)** | **12.19B** (BF16) | `Gemma3ForConditionalGeneration` | 131,072 | `gemma` | **Gated (`HF_TOKEN` required)**; strictly dominated by ungated Apache-2.0 `google/gemma-4-12B-it`. |

> **Note on `Qwen3-Coder`, `Qwen3.6`, `Qwen3.8`, and `Qwen4` (as of Dec 7, 2026)**: Live queries against `author=Qwen` confirm there is **no dense 4B–14B `Qwen3-Coder`** model (the smallest is `Qwen/Qwen3-Coder-30B-A3B-Instruct`, 30.53B MoE / `Qwen3MoeForCausalLM`, followed by `Qwen/Qwen3-Coder-Next` 80B-A3B), and the newer `Qwen3.6` (`27B`, `35B-A3B`), `Qwen3.8` (`27B`, `Flash-Next`), and `Qwen4` (`Qwen/Qwen4-35B-A3B`) releases have **no <=14B checkpoints yet**. Thus **`Qwen3.5-4B` / `Qwen3.5-9B`** and **`Qwen3-4B-Thinking-2507` / `Qwen3-8B`** remain the canonical <=9B Qwen frontier.

---

## 3. Deep Technical Evaluation by Model Family

### 3.1 `Spark-X2.6-4B` (`XHToken/Spark-X2.6-4B` vs. Mirrors)
* **Provenance Audit**: **`XHToken/Spark-X2.6-4B`** (launched Oct 21, 2026; 27.2K downloads, 1,003 likes, active Dec 7 commits, linked directly from `github.com/XHToken/Spark-X2.6`, `base_model: XHToken/Spark-X2.6-4B-Base`) is the **only official HF repository**. `therealwayan/Spark-X2.6-4B` (473 downloads, 1 like, Oct 22 snapshot) is an unofficial mirror missing updated docs and safety advisories — **never pin it in configs**.
* **Architecture & Strengths**: 4.11B BF16 parameters, Apache 2.0, ungated. Hybrid attention with 36 layers (`27` sliding-window `W=512` + `9` global attention layers, 16 Q / 4 KV heads, `head_dim=256`, 1M context). Published agent/coding scores punch well above 4B (reported SWE-bench Pro 54.3%, matching/exceeding several 9B models while keeping 8K $G=4$ KV cache to just **1.34 GiB**).
* **Critical Integration Gotchas (Verified from Live Files)**:
  1. **Custom Code Mandatory**: `config.json` specifies `auto_map` (`Spark2_5ForCausalLM` in `modeling_spark.py`). Both `probe_model.py` and `grpo_step.py` **must set `trust_remote_code: true`**.
  2. **Inference & GRPO Stack Reality**: Native support exists in `transformers` (`trust_remote_code=True`), `llama.cpp` (`b11716+`), SGLang, and vLLM (via `--trust-remote-code` / Spark vLLM plugin). However, **Unsloth Studio only supports Spark-X2.6 GGUF inference — NOT fused Triton LoRA/GRPO training**. In `grpo_step.py`, Spark-X2.6 must run on the standard HF `transformers + peft + bitsandbytes` GRPO path (or XHToken's LlamaFactory fork). Also note `head_dim=256` can trigger FlashAttention-2 backward restrictions on some PyTorch/FA2 builds on non-A100 GPUs; allow clean PyTorch SDPA fallback.
  3. **Chat Template Bug Risk (`chat_template.jinja`)**: Its Jinja template checks:
     ```jinja
     {%- set enable_thinking = enable_thinking | default(true) %}
     {%- if enable_thinking is true %}
       {%- set resolved_reasoning_effort = reasoning_effort|default('high') %}
       {%- if resolved_reasoning_effort not in ('high', 'low') %}
         {{- raise_exception('Unexpected reasoning effort ... Supported types are high (default) and low.') }}
     ```
     Passing `reasoning_effort="none"` **raises a runtime Jinja exception!** Correct kwargs are:
     * Thinking Off: `{"chat_template_kwargs": {"enable_thinking": False}}`
     * Thinking Low/High: `{"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low" | "high"}}`
  4. **Token-Budget Truncation Trap**: The official README warns that reasoning (`<think>...</think>`) and final answer share `max_tokens`, and even `low` effort can hit a 2K–4K token cap with **empty final C output**. Always probe Spark-X2.6 with `max_tokens >= 4096` (or `enable_thinking=False` for fast non-thinking sweeps) and track `empty_code_truncation_rate`.

### 3.2 `Qwen3.5` (4B / 9B), `Qwen3` (4B / 8B / 2507), and `Qwen2.5-Coder` (3B / 7B)
* **`Qwen/Qwen3.5-4B` (4.66B) & `Qwen/Qwen3.5-9B` (9.65B)** — *2026 Architectural Frontier*:
  * **Benchmarks (First-Party HF README)**: On **LiveCodeBench v6**, `Qwen3.5-9B` scores **65.6%** (IFEval 91.5%, LongBench v2 55.2%) and `Qwen3.5-4B` scores **55.8%** (IFEval 89.8%, LongBench v2 50.0%) — outperforming older 30B+ models at <=9B scale.
  * **Hybrid Gated DeltaNet (3:1)**: 32 layers = 24 linear-attention **Gated DeltaNet** layers + 8 Full Gated-Attention layers (`4` KV heads, `head_dim=256`). Because 75% of layers store a fixed-size recurrent state (~12.8 MiB/seq) instead of growing KV caches, **8K $G=4$ memory is only 1.05 GiB** (4.3× lower than `Qwen3-8B`!).
  * **Critical Engineering Caveats**:
    1. **Multimodal Loader Class**: Both checkpoints are early-fusion VLMs (`Qwen3_5ForConditionalGeneration`, including a ~334M vision encoder). Official HF loading uses **`AutoModelForImageTextToText`** (not `AutoModelForCausalLM` unless using Unsloth's wrapper or a text-only stripped derivative).
    2. **Kernel Dependency**: Full speed requires `flash-linear-attention` (`fla`) and `causal-conv1d`; without them PyTorch silently falls back to ~2× slower training. On Turing T4 (`sm_75`), avoid Qwen3.5 GRPO — run on **L4 (`sm_89`)** where Unsloth officially ships Qwen3.5 GRPO notebooks (note: Unsloth's Qwen3.5 GRPO recipe recommends `fast_inference=False` when vLLM hybrid rollout coupling is unstable, which our **decoupled** `probe_model.py` + `grpo_step.py` design naturally avoids!).
    3. **9B VRAM Reality**: Because of the vision tower, `Qwen3.5-9B` totals **9.65B params = 17.97 GiB in BF16**, leaving insufficient room for BF16 LoRA activations on L4 24GB. Run **`Qwen3.5-9B` via 4-bit QLoRA on L4** (6.07 GiB weights) or BF16 LoRA on A100-40GB.
* **`Qwen/Qwen3-4B-Thinking-2507` (4.02B) & `Qwen/Qwen3-8B` (8.19B)** — *Zero-Friction Dense Workhorses*:
  * Pure standard `Qwen3ForCausalLM` (`auto_map=False`, `head_dim=128`, 36L, 8 KV heads), Apache 2.0, ungated. **100% Day-0 plug-and-play** in vLLM, Unsloth `FastLanguageModel`, TRL GRPO, and FlashAttention-2 with zero custom kernels or VLM loader edge cases.
  * `Qwen3-4B-Thinking-2507` achieves **55.2% LiveCodeBench v6** and **262K context** at just 4.02B params — nearly tying `Qwen3.5-4B` (55.8%) while running effortlessly on **both T4 (4-bit NF4) and L4 (BF16)**! `Qwen/Qwen3-4B` and `Qwen/Qwen3-8B` additionally offer dual-mode `enable_thinking` + `/no_think` switching in a single checkpoint.
* **`Qwen/Qwen2.5-Coder-7B-Instruct` (7.62B)** — *Clean Non-Thinking C Syntax Control*:
  * Apache 2.0, ungated, `Qwen2ForCausalLM` (28L, 4 KV heads, `head_dim=128`), tiny KV cache (1.75 GiB at 8K $G=4$), blazing fast generation with zero `<think>` token overhead. Essential **non-reasoning baseline** to measure whether chain-of-thought actually improves x86-64 deobfuscation equivalence per CU.
  * *License warning*: `Qwen/Qwen2.5-Coder-3B-Instruct` (3.09B) uses the restrictive **`qwen-research` license** (NOT Apache 2.0) — skip in favor of Apache-2.0 `Qwen3-4B-Instruct-2507` or `Qwen3-4B-Thinking-2507`.

### 3.3 DeepSeek-R1 Small Distills (`R1-0528-Qwen3-8B` vs. `R1-Distill-Qwen-7B`)
* **`deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`** (8.19B, MIT, ungated, `Qwen3ForCausalLM`, 131K ctx):
  * Distilled from `DeepSeek-R1-0528` onto `Qwen3-8B-Base`, using the R1-0528 tokenizer/chat template (`</think>` delimiter).
  * Massive leap over Jan 2025 `DeepSeek-R1-Distill-Qwen-7B` (which started from `Qwen2.5-Math-7B`): **60.5% LiveCodeBench** (vs. **37.6%** for `R1-Distill-Qwen-7B`, a **+22.9 pt** jump!) and **86.0% AIME 2024**.
  * Because its weights are pure `Qwen3ForCausalLM` (`head_dim=128`), it inherits flawless Unsloth/vLLM/TRL GRPO support. **Recommended sampling**: `temperature=0.6`, `top_p=0.95` (greedy `T=0` causes repetition loops in R1 models).
  * **Verdict**: Promotes `DeepSeek-R1-0528-Qwen3-8B` to our **#1 8B dense reasoning RL base**, demoting `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` to historical reference only.

### 3.4 Gemma 4 (`E4B-it` / `12B-it`) vs. Gemma 3
* **`google/gemma-4-E4B-it`** (8.00B total / 4.5B effective, **Apache 2.0, UNGATED**, 128K ctx, `Gemma4ForConditionalGeneration`):
  * First-party benchmarks: **52.0% LiveCodeBench v6**, 42.5% AIME 2026, 69.4% MMLU-Pro, 940 Codeforces ELO. Native `system` role + switchable thinking (`enable_thinking=True/False`, emitting `<|channel>thought\n...<channel|>`).
  * **Per-Layer Embeddings (PLE) Memory Trap**: E4B stores ~3.5B parameters in PLE lookup tables + ~450M vision/audio encoders, so **BF16 weights are 14.90 GiB** (NOT ~8 GiB!). It **cannot fit on a T4 16GB in FP16**. Even worse, full-weight fine-tuning with `adamw_bnb_8bit` keeps `nn.Embedding` / PLE tables in FP32 (+22 GiB optimizer OOM!). In `obf-re-rl`, **freeze all embeddings/PLE tables and apply LoRA strictly to attention/MLP linear projections** (supported cleanly by Unsloth's Gemma 4 GRPO pipeline), or use `adamw_torch_8bit`.
  * **KV-Cache Superpower**: 35 SWA(512) layers + 7 global layers with only **2 KV heads** -> just **0.57 GiB KV cache** at 8K $G=4$ (smallest of any model in this survey!).
* **`google/gemma-4-12B-it`** (11.96B, **Apache 2.0, UNGATED**, `Gemma4UnifiedForConditionalGeneration`, `ple=0`, 256K ctx):
  * Encoder-free unified dense Transformer hitting **72.0% LiveCodeBench v6** and **1659 Codeforces ELO**. Our #1 stretch-tier candidate for L4 QLoRA or A100-40GB BF16 LoRA if Phase-1 4B–8B models plateau on hard obfuscations.
* **`google/gemma-3-4b-it` & `google/gemma-3-12b-it`**: **GATED (`gated=manual`, HTTP 401 without `HF_TOKEN` + license click-through)** under custom `gemma` license, no native thinking, and drastically weaker coding (Gemma 3 27B scored only 29.1% LiveCodeBench v6 vs. Gemma 4 E4B's 52.0%). **Skip Gemma 3 entirely.**

### 3.5 Microsoft `Phi-4-mini-reasoning` vs. `Phi-4-mini-flash-reasoning`
* **`microsoft/Phi-4-mini-reasoning`** (3.84B, MIT, ungated, `Phi3ForCausalLM`, `auto_map=False`, 128K ctx):
  * Confirmed **standard dense Transformer** (32L, 24 Q / 8 KV heads, `head_dim=128`). Compatible with Unsloth, TRL GRPO, and vLLM.
  * **Domain Fit Caveat**: Fine-tuned heavily for *math* reasoning (57.5% AIME 24) and its `tokenizer_config.json` hardcodes `"Your name is Phi, an AI math expert developed by Microsoft."` at the start of every system block. Against 2026 code-strong 4B rivals (`Qwen3-4B-Thinking-2507` at 55.2% LCB v6, `Qwen3.5-4B` at 55.8%, `Spark-X2.6-4B`), Phi-4-mini-reasoning is a **secondary T4 fallback**, not a top-3 primary pick for C/x86-64 tasks.
* **`microsoft/Phi-4-mini-flash-reasoning`** (3.85B, MIT, `Phi4FlashForCausalLM`, `auto_map=True`):
  * Uses the custom **SambaY** hybrid architecture (Mamba SSM + SWA + Gated Memory Units). Lacks mature Unsloth/TRL GRPO training support — **disqualified for v1**.

### 3.6 Domain-Specialized Binary RE / Decompilation Models
* **`AutoDecompiler/AutoDecompiler-6.7B-e2e`** (6.74B BF16, `LlamaForCausalLM`, 16K ctx, arXiv:2606.16162v2 Oct 2026):
  * **Trained via multi-turn GRPO specifically for x86-64 assembly → C decompilation**, beating the strongest prior 6.7B specialized decompilers by **+14.65% behavioral re-executability** on raw assembly input. Pure `LlamaForCausalLM` (DeepSeek-Coder-6.7B backbone, zero `auto_map`).
  * **Two Caveats**: (1) HF repo currently has **no `README.md` / license metadata** (verify upstream license before commercial/redistribution use; safe for local research benchmarking); (2) uses **MHA (`32` KV heads)**, so 8K $G=4$ KV cache balloons to **16.00 GiB** — run at `max_model_len: 4096` with vLLM prefix caching or 4-bit NF4 on L4!
* **`LLM4Binary/llm4decompile-6.7b-v1.6` & `v1.5`** (6.74B BF16, MIT, ungated, `LlamaForCausalLM`, 8K ctx):
  * True **raw x86 assembly → C** baselines (`v1.5` = `LLM4Decompile-End`; `v1.6` = `LLM4Decompile-DCBench` trained on real-world `Decompile-Bench` pairs). Note: they expect raw assembly prompts (not obfuscated C, and `LLM4Decompile` suffers >90% accuracy collapse under control-flow flattening), making them **ideal Red-only reference baselines** to prove our RL-trained generalists surpass SFT-only decompilers under Blue obfuscation.
* **`LLM4Binary/llm4decompile-9b-v2`, `6.7b-v2`, and `sk2decompile-*-6.7b`**:
  * **Excluded from v1 raw-assembly probes**: All `v2` (`Ref`) and `SK²Decompile` models take **Ghidra or IDA pseudo-C**, not raw `objdump` assembly. Revisit only if a future `ghidra_pseudoc` representation plugin is added to `obf-re-rl`.
* **`lt-asset/nova-6.7b-bcr`** (6.74B, BSD-3-Clause-Clear, ICLR'25):
  * Raw-assembly hierarchical-attention decompiler, **excluded from v1** because `config.json` declares `NovaForCausalLM` with `auto_map=None` (cannot load via stock `transformers`/vLLM/Unsloth without vendoring Nova's custom fork).

### 3.7 2025–2026 Coding & Reasoning Dark Horses
* **`ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16`** (8.25B BF16, MIT, ungated, `LlamaForCausalLM`, 64K ctx):
  * **Elite code-focused RL reasoning dark horse**: Pretrained and RL-post-trained purely on code (Codeforces ELO **1,553**, IOI'24 **146.5**, outperforming `QwQ-32B` and full `DeepSeek-R1` on IOI'24!). Because its CoT naturally simulates execution traces in pseudocode, it is uniquely well-suited to symbolic execution of obfuscated x86-64 assembly.
  * **Two Mandatory Guards**: (1) Pin **`-bf16`** (never the un-suffixed `Seed-Coder-8B-Reasoning`, which stores **33 GB of FP32 safetensors**); (2) its `tokenizer_config.json` explicitly executes `raise_exception('System role not supported')` if `messages[0]['role'] == 'system'` — **must use `prompt_strategy: "deepseek_r1"`** (system prompt folded into the first `user` turn)!
* **`nvidia/AceReason-Nemotron-1.1-7B`** (7.62B BF16, `Qwen2ForCausalLM`, 131K ctx, NVIDIA Open Model License, ungated):
  * SFT + staged Math→Code RL on Qwen2.5-7B; top-performing Qwen2.5-7B-class code reasoner on LiveCodeBench v5/v6 (`4` KV heads -> tiny 1.75 GiB KV cache at 8K $G=4$). Strong backup if `DeepSeek-R1-0528-Qwen3-8B` over-thinks token budgets.
* **`mistralai/Ministral-3-8B-Reasoning-2512`** (8.92B BF16, Apache 2.0, ungated, `Mistral3ForConditionalGeneration`):
  * Jan 2026 Apache-2.0 multimodal 8.9B reasoner; viable L4 QLoRA contender, though slightly heavier than pure-text `DeepSeek-R1-0528-Qwen3-8B` and `Seed-Coder-8B-Reasoning-bf16` due to vision weights.
* **`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` & `NVIDIA-Nemotron-Nano-9B-v2`**:
  * Hybrid Mamba-Transformer (`NemotronHForCausalLM`, `auto_map=True`, NVIDIA license). Fast inference, but Mamba-SSM layers add custom kernel risk to GRPO training; deprioritized behind `Qwen3.5` and dense `Qwen3`.

---

## 4. Colab GPU Right-Sizing, Exact VRAM Math & Compute Economics

### 4.1 Hardware Specs & Colab Compute Unit (CU) Rates

| GPU Tier | Arch (`sm_XX`) | Usable VRAM | Mem Bandwidth | Dense FP16/BF16 TFLOPS | Native BF16 | FlashAttn-2 | Approx. Colab Burn Rate* | Effective Cost per 2,500 CU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tesla T4** | Turing (`sm_75`) | **15.0 GiB** (16 GB) | **300 GB/s** (GDDR6) | 65 TFLOPS (FP16 only) | **NO** | **NO** | **~1.9 CU/hr** *(1.1–2.0)* | ~1,315 hrs |
| **NVIDIA L4** | Ada (`sm_89`) | **22.5 GiB** (24 GB) | **300 GB/s** (GDDR6) | **121 TFLOPS** (+242 FP8) | **YES** | **YES** | **~4.5 CU/hr** *(1.5–5.0)* | ~555 hrs |
| **NVIDIA A100-40GB** | Ampere (`sm_80`) | **39.5 GiB** (40 GB) | **1,555 GB/s** (HBM2) | **312 TFLOPS** | **YES** | **YES** | **~12.0 CU/hr** *(5.3–13.0)* | ~208 hrs |
| **NVIDIA A100-80GB** | Ampere (`sm_80`) | **79.2 GiB** (80 GB) | **1,935 GB/s** (HBM2e) | **312 TFLOPS** | **YES** | **YES** | **~15.0 CU/hr** *(7.0–15.0)* | ~166 hrs |

*\*Non-SLA Observation Disclaimer*: Colab burn rates and the `2,500.00 CU` starting balance are **account- and date-specific point-in-time observations**, **NOT Google Colab SLA guarantees**, and fluctuate dynamically with regional demand. Pre-probe conservative estimates (`1.9 / 4.5 / 12.0 / 15.0 CU/hr`) were superseded by Dec 8, 2026 live observed rates (`G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr`) recorded in [`docs/evidence/cu_ledger.json`](evidence/cu_ledger.json) and verified live before every run via `colab usage` (0 CU).

### 4.2 T4 Turing (`sm_75`) Hardware Gotchas vs. L4 Ada (`sm_89`)

1. **No Native BF16 on T4 (`HardwareProfile` Enforced)**:
   - Turing `sm_75` has **zero hardware BF16 Tensor Cores** (`protocol.py` explicitly rejects `bfloat16` on `T4`).
   - FP16's narrow exponent range (`max = 65,504`, `min normal = 6.1e-5`) vs. BF16 (`max = 3.4e38`) is notorious for **gradient/logit overflow in GRPO**: advantage-scaled importance ratios $\exp(\log \pi_\theta - \log \pi_{\text{old}})$ and KL divergence terms frequently spike past `65,504`, triggering `GradScaler` infinite-step skips, NaN adapters, or silent policy collapse.
   - **Rule**: **Never run production GRPO training on T4.** Use T4 *strictly* for 4-bit NF4 inference probing of <=4B dense models (`Qwen3-4B-Thinking-2507`, `Spark-X2.6-4B`, `Phi-4-mini-reasoning`), and run **all GRPO LoRA/QLoRA updates on L4 (or A100) in native BF16**.
2. **No FlashAttention-2 on T4 (`sm_75`)**:
   - Upstream FlashAttention-2 requires `sm_80+` (Ampere/Ada/Hopper). On T4, `transformers`/vLLM fall back to PyTorch SDPA (`mem_efficient` / xFormers) or FA-1 / eager attention, making 4K–8K assembly prefill **2–3× slower** and higher-VRAM than L4's native FA-2 (`sm_89`).
   - Hybrid/linear-attention kernels (`flash-linear-attention`, `causal-conv1d` for `Qwen3.5`) also target `sm_80+`, so `Qwen3.5-4B/9B` should always run on **L4+**.
3. **The Bandwidth Paradox — Why T4 Beats L4 on 4B NF4 Decode, While L4/A100 Win Everywhere Else**:
   - Autoregressive LLM decoding at low batch sizes ($G=1\text{--}4$) is **memory-bandwidth bound**. Because T4 and L4 share **300 GB/s** GDDR6 bandwidth, a 4B 4-bit NF4 model (~2.5 GiB weights) decodes at nearly the same ~40–65 tok/s (single stream) on T4 and L4!
   - At ~1.9 CU/hr vs. ~4.5 CU/hr, **T4 delivers ~2.2–2.4× more decode tokens per CU** for 4B NF4 inference probing.
   - However, once prompt prefill dominates (4K–8K disassembly), or models require BF16 / 7B–9B weights (14–18 GiB), or we run GRPO backward passes, **L4's 1.86× compute FLOPS + FA-2 + 24 GiB VRAM + native BF16** completely dominates T4.
   - At high concurrency ($G \ge 8$, batched across $\ge 8$ tasks) or 12B–14B models, **A100's 5.2× higher HBM2 bandwidth (1,555 GB/s)** and **2.6× BF16 FLOPS** more than offset its 2.7× hourly CU premium over L4.

### 4.3 Exact VRAM & KV-Cache Math (4K–8K Assembly Context, $G=4\text{--}8$ Rollouts)

KV-cache formula for BF16/FP16 cache (`2` bytes/elem):
$$\text{KV}_{\text{bytes}} = B \cdot 2 \cdot \bigl(L_{\text{full}} \cdot S + L_{\text{swa}} \cdot \min(S, W)\bigr) \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot 2 + B \cdot L_{\text{gdn}} \cdot M_{\text{state}}$$

where $B = G$ concurrent rollouts, $S \in \{4096, 8192\}$ total sequence length (prompt + reasoning + C code), $W$ is sliding-window size, and $M_{\text{state}}$ is fixed recurrent Gated DeltaNet state (~0.53 MiB/layer/seq). Weights include `1e9 / 2^30` GiB conversion; inference totals add `1.4 GiB` CUDA/PyTorch workspace.

| Verified Model | Weights BF16 | Weights NF4 (4-bit) | KV Cache 4K ($G=4$) | KV Cache 8K ($G=4$) | KV Cache 8K ($G=8$) | Peak Inf BF16 (8K, $G=4$) | Peak Inf NF4 (8K, $G=4$) | **Prefix-Cached** Inf BF16 (4K prompt + 2K gen, $G=4$)* | Decoupled `grpo_step.py` L4 (22.5 GiB Usable) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `XHToken/Spark-X2.6-4B` | 7.66 GiB | 2.54 GiB | 0.77 GiB | 1.34 GiB | 2.67 GiB | **10.39 GiB** (L4) | **5.28 GiB** (T4) | **9.66 GiB** | **BF16 LoRA** (HF PEFT) |
| `Qwen/Qwen3-4B-Thinking-2507` | 7.49 GiB | 2.50 GiB | 2.25 GiB | 4.50 GiB | 9.00 GiB | **13.39 GiB** (L4) | **8.40 GiB** (T4) | **10.58 GiB** | **BF16 LoRA** (Unsloth/TRL) |
| `Qwen/Qwen3.5-4B` | 8.68 GiB | 3.19 GiB | 0.55 GiB | 1.05 GiB | 2.10 GiB | **11.13 GiB** (L4) | **5.64 GiB** (L4) | **10.51 GiB** | **BF16 LoRA / QLoRA** (L4) |
| `microsoft/Phi-4-mini-reasoning` | 7.15 GiB | 2.40 GiB | 2.00 GiB | 4.00 GiB | 8.00 GiB | **12.55 GiB** (L4) | **7.80 GiB** (T4) | **10.05 GiB** | **BF16 LoRA** (Unsloth/TRL) |
| `google/gemma-4-E4B-it` *(8B tot)* | **14.90 GiB** | ~6.00 GiB | **0.36 GiB** | **0.57 GiB** | **1.15 GiB** | **16.88 GiB** (L4) | **7.97 GiB** (T4) | **16.57 GiB** | **QLoRA** (freeze PLE!) |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | 14.19 GiB | 4.37 GiB | 0.88 GiB | 1.75 GiB | 3.50 GiB | **17.34 GiB** (L4) | **7.52 GiB** (T4) | **16.25 GiB** | **BF16 LoRA / QLoRA** (L4) |
| `nvidia/AceReason-Nemotron-1.1-7B` | 14.19 GiB | 4.37 GiB | 0.88 GiB | 1.75 GiB | 3.50 GiB | **17.34 GiB** (L4) | **7.52 GiB** (T4) | **16.25 GiB** | **BF16 LoRA / QLoRA** (L4) |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 15.26 GiB | 4.67 GiB | 2.25 GiB | 4.50 GiB | 9.00 GiB | **21.16 GiB** (L4 tight) | **10.57 GiB** (T4) | **18.35 GiB** (L4 safe) | **4-bit QLoRA** (~11 GiB peak) |
| `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` | 15.37 GiB | 4.70 GiB | 2.00 GiB | 4.00 GiB | 8.00 GiB | **20.77 GiB** (L4 tight) | **10.10 GiB** (T4) | **18.27 GiB** (L4 safe) | **4-bit QLoRA** (~11 GiB peak) |
| `Qwen/Qwen3.5-9B` | **17.97 GiB** | 6.07 GiB | **0.55 GiB** | **1.05 GiB** | **2.10 GiB** | **20.42 GiB** (L4 tight) | **8.52 GiB** (L4) | **19.80 GiB** (L4 safe) | **4-bit QLoRA ONLY** (~12 GiB) |
| `AutoDecompiler-6.7B-e2e` / `llm4decompile-6.7b-v1.6` | 12.55 GiB | 3.92 GiB | **8.00 GiB** | **16.00 GiB** | **32.00 GiB** | **29.95 GiB (L4 OOM!)** | **21.32 GiB** (L4) | **19.95 GiB** (L4 w/ prefix) | Eval-only (MHA 32-KV!) |
| `google/gemma-4-12B-it` *(stretch)* | 22.28 GiB | 6.64 GiB | 2.25 GiB | 3.25 GiB | 6.50 GiB | **26.93 GiB** (A100) | **11.29 GiB** (L4) | **25.00 GiB** (A100) | L4 QLoRA / A100 BF16 |
| `Qwen/Qwen3-14B` *(stretch)* | 27.51 GiB | 8.10 GiB | 2.50 GiB | 5.00 GiB | 10.00 GiB | **33.91 GiB** (A100) | **14.50 GiB** (L4) | **30.78 GiB** (A100) | L4 QLoRA / A100 BF16 |

*\*In `obf-re-rl`, all $G$ GRPO rollouts for a task share the exact same 2K–4K assembly prompt. Enabling vLLM automatic prefix caching (`--enable-prefix-caching`) stores the prompt KV block **once** instead of $G$ times, slashing 8K $G=4$ KV VRAM by ~62% for `DeepSeek-R1-0528-Qwen3-8B` and making even MHA `AutoDecompiler-6.7B-e2e` fit inside L4 24GB! Likewise, because `grpo_step.py` is decoupled from rollout generation and uses `model.disable_adapter()` for KL reference logprobs (zero duplicate base model copy in VRAM) with gradient checkpointing + microbatch=1–2, 7B–9B 4-bit QLoRA GRPO peaks at just **10–13 GiB** on L4.*

---

## 5. Concrete `< 10 CU` Multi-Model Probing Plan (Phase 1)

**Goal**: Identify the single winning RL base model (plus Red/Blue pair if asymmetric) using **< 10 CU total** (planned budget: **~6.4 CU nominal**, hard safety ceiling **9.5 CU**). All verification, compilation (`clang -O2`), sandboxing, and scoring run **locally in Docker at 0 CU**.

### 5.1 Standardized Probe Benchmark Suite (0 CU Local Setup)
* **Corpus Slice**: 16 diverse, semantically perturbed functions drawn deterministically (`seed=2026`, `profile="medium"`) from the baked open-source C corpus (`xxHash`, `lz4`, `cJSON`, `picohttpparser`, `tinyexpr`, `miniz`).
* **Wave A (Fast Screen, 6 finalists, 0.8–1.0 CU/model)**:
  - **8 tasks × $n=2$ samples** for **Red (`probe_red`)** against deterministic pre-obfuscated baseline binaries (control-flow flattening + MBA + perturbed constants) + **4 tasks × $n=2$** for **Blue (`probe_blue`)** = **24 completions per model**.
  - `max_model_len: 8192` (`4096` for MHA `AutoDecompiler`), `max_tokens: 3072` (`4096` for reasoning models to prevent thinking truncation).
* **Wave B (Head-to-Head + 1-Step GRPO Smoke Check, Top 2 finalists)**:
  - Expand Top-2 to all **16 tasks × $n=4$ ($G=4$) = 64 completions** + run **1 real `grpo_step.py` LoRA/QLoRA update** on L4 to measure actual peak VRAM, wall-clock sec/step, KL stability, and absence of NaN/OOM before committing Phase-2 CU.

### 5.2 GPU Allocation & Budget Schedule (`6.45 CU` Nominal / `< 9.5 CU` Hard Cap)

| Wave | Model Candidate (`model_id`) | Prompt Strategy | GPU Tier & Precision | Est. Wall Time (incl. HF download) | Est. CU Cost | Purpose in Funnel |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **Pre** | `colab usage` + local Docker `--backend mock` E2E | `default` | Local CPU | 2 min | **0.00 CU** | Verify 100% green local verifier & CU balance |
| **A1** | `Qwen/Qwen3-4B-Thinking-2507` | `qwen3` | **T4** (FP16 + **NF4**) | ~12 min | **0.38 CU** | Cheapest 4B dense reasoning benchmark (T4 tokens/CU baseline) |
| **A2** | `XHToken/Spark-X2.6-4B` (`trust_remote_code: true`) | `spark` (`low`) | **T4** (FP16 + **NF4**) | ~14 min | **0.44 CU** | Validate 4B hybrid SWA agentic model on T4 |
| **A3** | `Qwen/Qwen3.5-4B` | `qwen3` | **L4** (**BF16**) | ~10 min | **0.75 CU** | Evaluate 2026 Gated DeltaNet 4B hybrid on native Ada `sm_89` |
| **A4** | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | `deepseek_r1` | **L4** (**BF16** + prefix cache) | ~14 min | **1.05 CU** | Primary 8B reasoning powerhouse |
| **A5** | `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` | `deepseek_r1`* | **L4** (**BF16** + prefix cache) | ~13 min | **0.98 CU** | Code-specialized RL reasoning dark horse |
| **A6** | `Qwen/Qwen2.5-Coder-7B-Instruct` | `default` | **L4** (**BF16**) | ~7 min | **0.53 CU** | Non-thinking C syntax control (tests whether CoT pays off per CU) |
| **A7** | `AutoDecompiler/AutoDecompiler-6.7B-e2e` *(or `LLM4Binary/llm4decompile-6.7b-v1.6`)* | `llm4decompile` | **L4** (BF16, `4K` ctx, Red-only) | ~6 min | **0.45 CU** | Specialized raw-asm decompiler baseline to beat |
| **B1** | **Top-2 Finalists** (16 tasks × $G=4$ + 1× `grpo_step.py` QLoRA smoke) | Winner strategy | **L4** (BF16 inf / QLoRA GRPO) | ~25 min | **1.87 CU** | Final tie-break + verify GRPO gradient/VRAM stability |
| **Total** | **7-Model Audited Screen + Top-2 GRPO Validation** | — | T4 (0.82 CU) + L4 (5.63 CU) | ~101 min GPU | **6.45 CU** | **3.55 CU buffer** under 10 CU cap (allows optional `Qwen3.5-9B` or `gemma-4-E4B-it` bonus slot!) |

*\*`Seed-Coder-8B-Reasoning-bf16` uses `deepseek_r1` strategy because its Jinja template raises on `role == "system"`.*

> **Optional Bonus Probes (Using the 3.55 CU Buffer)**: If `Qwen/Qwen3.5-4B` leads Wave A, spend ~1.1 CU on L4 (4-bit NF4 / BF16 prefix-cached) to probe **`Qwen/Qwen3.5-9B`** (65.6% LCB v6) and/or **`google/gemma-4-E4B-it`** (~0.9 CU on L4 BF16) while staying strictly under 9.5 CU total.

### 5.3 Verified YAML Model Matrix (`ModelSpec` + `HardwareProfile` Schema-Compliant)

Drop-in entries matching [`src/obf_re_rl/protocol.py`](../src/obf_re_rl/protocol.py) (`extra="forbid"`):

```yaml
# Example probe matrix aligned with HardwareProfile & ModelSpec in protocol.py
hardware_profiles:
  colab_t4_probe:
    name: colab_t4_16gb
    gpu_tier: T4
    backend_kind: colab
    vram_gb: 16.0
    supports_bf16: false            # Enforced by HardwareProfile._validate_t4_bf16
    preferred_dtype: float16
    default_quantization: nf4
    estimated_cu_per_hour: 1.9
    max_cu_budget: 2.0
    max_context_tokens: 8192
    recommended_param_range_b: [1.5, 4.5]

  colab_l4_sweetspot:
    name: colab_l4_24gb
    gpu_tier: L4
    backend_kind: colab
    vram_gb: 24.0
    supports_bf16: true
    preferred_dtype: bfloat16
    default_quantization: none      # Switch to nf4 for 8B-9B GRPO training
    estimated_cu_per_hour: 4.5
    max_cu_budget: 7.5
    max_context_tokens: 8192
    recommended_param_range_b: [3.5, 9.65]

probe_candidates:
  - model_id: Qwen/Qwen3-4B-Thinking-2507
    family: qwen3
    params_b: 4.02
    architecture: dense
    dtype: float16
    quantization: nf4
    max_model_len: 8192
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 2048
    prompt_strategy: qwen3
    trust_remote_code: false

  - model_id: XHToken/Spark-X2.6-4B
    family: spark
    params_b: 4.11
    architecture: hybrid
    dtype: float16
    quantization: nf4
    max_model_len: 8192
    supports_thinking: true
    thinking_mode: low              # Maps to enable_thinking=True, reasoning_effort="low"
    thinking_budget_tokens: 2048
    prompt_strategy: spark
    trust_remote_code: true         # Mandatory for Spark2_5ForCausalLM auto_map

  - model_id: Qwen/Qwen3.5-4B
    family: qwen3_5
    params_b: 4.66
    architecture: hybrid
    dtype: bfloat16
    quantization: none
    max_model_len: 8192
    supports_thinking: true
    thinking_mode: auto
    thinking_budget_tokens: 2048
    prompt_strategy: qwen3
    trust_remote_code: false

  - model_id: deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
    family: deepseek_r1
    params_b: 8.19
    architecture: dense
    dtype: bfloat16
    quantization: none
    max_model_len: 8192
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 2560
    prompt_strategy: deepseek_r1
    trust_remote_code: false
    extra_engine_args: {enable_prefix_caching: true, gpu_memory_utilization: 0.90}

  - model_id: ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16
    family: seed_coder
    params_b: 8.25
    architecture: dense
    dtype: bfloat16
    quantization: none
    max_model_len: 8192
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 2560
    prompt_strategy: deepseek_r1    # Mandatory: Jinja template rejects role="system"
    trust_remote_code: false
    extra_engine_args: {enable_prefix_caching: true, gpu_memory_utilization: 0.90}

  - model_id: Qwen/Qwen2.5-Coder-7B-Instruct
    family: qwen2_5_coder
    params_b: 7.62
    architecture: dense
    dtype: bfloat16
    quantization: none
    max_model_len: 8192
    supports_thinking: false
    prompt_strategy: default
    trust_remote_code: false

  - model_id: AutoDecompiler/AutoDecompiler-6.7B-e2e
    family: autodecompiler
    params_b: 6.74
    architecture: dense
    dtype: bfloat16
    quantization: none
    max_model_len: 4096             # Cap at 4K on L4 due to 32-KV MHA!
    supports_thinking: false
    prompt_strategy: llm4decompile
    trust_remote_code: false
    extra_engine_args: {enable_prefix_caching: true}
```

### 5.4 Step-by-Step Probing Commands (Updated for Default Port `8787` & Live `probe` Subcommand)

*(Note: Updated from early draft port `8080` / `--mode probe_red` to match the live verifier default `127.0.0.1:8787` and `obf-re-rl probe` / `agentic-probe` CLI documented in [`README.md`](../README.md).)*

```bash
# Step 0 (0 CU): Start local Docker verifier & verify CU balance + mock dry run
docker compose -f docker/docker-compose.yml up --build -d verifier
curl -s http://127.0.0.1:8787/health | jq .
colab usage   # Read-only balance check (0 CU)

# Step 1 (Wave A - T4 cheap 4B probes)
python3 -m obf_re_rl.orchestrator.loop probe \
  --config configs/default_t4.yaml --backend colab \
  --red-model Qwen/Qwen3-4B-Thinking-2507 --verifier-url http://127.0.0.1:8787 --num-tasks 7

python3 -m obf_re_rl.orchestrator.loop probe \
  --config configs/default_t4.yaml --backend colab \
  --red-model XHToken/Spark-X2.6-4B --verifier-url http://127.0.0.1:8787 --num-tasks 7

# Step 2 (Wave A - L4 BF16 4B-8B probes)
for MODEL in \
  "Qwen/Qwen3.5-4B" \
  "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B" \
  "ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16" \
  "Qwen/Qwen2.5-Coder-7B-Instruct" \
  "AutoDecompiler/AutoDecompiler-6.7B-e2e"; do
  python3 -m obf_re_rl.orchestrator.loop probe \
    --config configs/default_l4.yaml --backend colab \
    --red-model "$MODEL" --verifier-url http://127.0.0.1:8787 --num-tasks 7
done
```

### 5.5 Quantitative Pass/Fail Gating Metrics (Wave A → Wave B → Phase 2)

A model advances from Wave A to Wave B / Phase-2 GRPO **only** if it clears the hard floor criteria below (computed directly from `VerificationResult` + `InferenceResponse` telemetry):

| Metric | Definition | Hard Fail (Eliminate) | Wave-A Pass Threshold | Target Winner Profile |
| :--- | :--- | :---: | :---: | :---: |
| **1. Compile + Sanitizer Rate** | % of submissions passing anti-cheat + `clang -O2` + ASan/UBSan | `< 50%` | `>= 65%` | `>= 80%` |
| **2. Perturbed Semantic Equivalence (Red)** | % passing 100% unit + edge + 32 fuzz vectors against **perturbed** `liborig.so` | `< 15%` *(or 0% on perturbed constants)* | `>= 25%` *(beats SFT baseline under obf)* | `>= 40%` (with non-zero GRPO reward variance across $G$ rollouts!) |
| **3. Red Compression Ratio** | Median `obf_insn_count / red_insn_count` among passing Red solutions | `< 1.05×` *(literal 1:1 register transliteration)* | `>= 1.25×` | `>= 1.60×` |
| **4. Blue `-O2` Survival & Equivalence** | % of Blue submissions passing 100% tests AND `size_ratio >= 1.25×` & `<= 8.0×` | `< 20%` | `>= 35%` | `>= 55%` |
| **5. Thinking Truncation Rate** | % of completions exhausting `max_tokens` inside `<think>` with empty C block | `> 25%` | `<= 15%` | `<= 5%` |
| **6. Compute Efficiency (`tok/s/CU` & `Pass/CU`)** | Effective throughput (`tokens_per_sec / cu_per_hr`) and passing episodes per CU | `< 4.0 tok/s/CU` (inf) or OOM on L4 GRPO | `>= 8.0 tok/s/CU` | Highest **Passing Episodes / CU** + stable 0-NaN `grpo_step.py` loss |

> **GRPO Learnability Rule**: For RL post-training, a model scoring **30%–70% pass@4 with non-zero within-group reward variance** ($\text{std}(r_g) > 0$) is strictly superior to an over-specialized SFT model that gets stuck at 0% on obfuscated control flow (zero gradient signal in GRPO).

---

## 6. Actionable Integration Notes for `obf-re-rl` Engineering (`@rl-infra` & `@architect`)

Our live audit of Hugging Face `config.json` and `chat_template.jinja` files uncovered four specific engineering hooks required in `src/obf_re_rl/` and `configs/`:

1. **`SparkPromptStrategy` (`orchestrator/prompts.py`)**: Never send `{"reasoning_effort": "none"}` to `XHToken/Spark-X2.6-4B` — its Jinja template raises an exception if `enable_thinking` defaults to `True` and `reasoning_effort not in ("high", "low")`. Emit:
   - `mode == "none"` → `{"chat_template_kwargs": {"enable_thinking": False}}`
   - `mode in {"low", "high"}` → `{"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": mode}}`
2. **Reasoning Trace Delimiters (`cloud/base.py` & `probe_model.py`)**: `split_reasoning_and_content()` currently parses `<think>...</think>`. Extend it to also recognize Gemma 4's verified delimiter **`<|channel>thought\n...<channel|>`** if `google/gemma-4-E4B-it` or `google/gemma-4-12B-it` is enabled with thinking.
3. **`Seed-Coder-8B-Reasoning-bf16` System-Role Guard**: Route `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` through `prompt_strategy: "deepseek_r1"` (folding `system` into `user`), because its HF `chat_template` raises `System role not supported`.
4. **Multimodal Loader Fallback (`probe_model.py` & `grpo_step.py`)**: `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`), and `google/gemma-4-E4B-it` (`Gemma4ForConditionalGeneration`) are multimodal conditional-generation classes. When loading via `transformers` (outside vLLM), fall back from `AutoModelForCausalLM` to `AutoModelForImageTextToText` / `AutoModelForMultimodalLM` and keep vision/audio/PLE parameters frozen during LoRA GRPO.
