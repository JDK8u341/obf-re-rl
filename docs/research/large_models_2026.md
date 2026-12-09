# Large Dense (12B–36B) & Sparse MoE (16B–57B) Open-Weight Model Survey (`obf-re-rl`, Dec 2026)

> **Author**: Large & MoE Open-Weight Model Researcher (`@large-model-scout`)  
> **Target Repository**: `JDK8u341/obf-re-rl`  
> **Live Verification Date**: December 7, 2026 (Every Hugging Face repo ID verified live via `GET https://huggingface.co/api/models/<repo_id>`, `tree/main` LFS sizes, `raw/main/config.json`, `chat_template.jinja` / `tokenizer_config.json`, and first-party `README.md` benchmarks)  
> **Scope**: Expansion beyond the 1.5B–9B baseline in [`docs/model_survey.md`](../model_survey.md) into **12B–36B Dense** and **16B–57B Sparse MoE (3B–5.4B active)** open-weight base models for **x86-64 binary reverse engineering, C/LLVM obfuscation, multi-turn Python/Z3/Unicorn tool use, and decoupled LoRA/QLoRA GRPO RL post-training** on concurrent **Google Colab Pro+** GPUs (L4 24GB, A100-40GB, A100-80GB, G4 RTX PRO 6000 96GB, and H100-80GB).
> **Empirical Sync & Non-SLA Note (Dec 8, 2026)**: Live Wave 1+2 Colab Pro+ probing ([`docs/probe_results.md`](../probe_results.md)) selected **`Qwen/Qwen3.6-35B-A3B`** and **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** as our Dual-Monster backbones ([`docs/roadmap.md`](../roadmap.md)); all Colab CU/hr rates cited below and in [`docs/evidence/cu_ledger.json`](../evidence/cu_ledger.json) are account- and date-specific point-in-time observations, **NOT Google Colab SLA guarantees**.

---

## 1. Executive Summary & Critical Traps Caught by Live Audit

Opening the parameter ceiling from 9B to 12B–36B dense and 20B–57B sparse MoE (3B–4B active) unlocks a dramatic leap in **both** pure static x86-64 deobfuscation and multi-turn agentic reverse engineering (`objdump`/`r2`/Python `Z3`+`Unicorn` script synthesis + LLVM pass composition). Between March and December 2026, hybrid linear-attention/SWA dense models (`Qwen3.8-27B`, `gemma-4-31B-it`, `Muse-Glimmer-30B`) and 3B–4B-active sparse MoEs (`Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Nemotron-Cascade-2-30B-A3B`, `gemma-4-26B-A4B-it`, `GLM-4.7-Flash`) reached **80–90% LiveCodeBench v6**, **68–77% SWE-bench Verified**, and **51–73% Terminal-Bench 2.1** — surpassing 2025 frontier proprietary models at a fraction of the KV-cache and decode cost.

Equally important, our live Hugging Face API + `config.json` + LFS file-tree audit caught **nine critical traps** that would cause silent OOMs, 401/404 download failures, broken tool parsers, or invalid RL pipelines if unverified:

| # | Trap / Common Assumption | Live-Verified Ground Truth (Dec 7, 2026) | Engineering Impact on `obf-re-rl` |
| :-: | :--- | :--- | :--- |
| **1** | `Qwen/Qwen4-35B-A3B` (released Dec 4, 2026) is ~35B total (~67 GiB BF16) | **Total safetensors = `56.82B` (`105.84 GiB` BF16; `56.03 GiB` FP8)!** It packs **35B MoE + 20.5B Per-Layer N-gram Embeddings (PLE) at layer 2 (`ngram_vocab_size_base=10M`) + 2B MTP + ViT**. Also uses a custom Python `tiktoken` tokenizer (`encoding_qwen4.py`, `trust_remote_code=True`, no root `chat_template.jinja`) and requires bleeding-edge `vllm:qwen4`/`sglang:qwen4`. | **BF16 OOMs A100-80GB, H100-80GB, AND Colab G4-96GB!** Single-GPU Colab serving requires **`Qwen/Qwen4-35B-A3B-FP8`** on H100-80GB/G4-96GB (A100 lacks native FP8!) or 4-bit QLoRA with frozen PLE. Prefer **`Qwen/Qwen3.6-35B-A3B`** (`66.97 GiB` BF16, zero PLE) for turnkey GRPO today. |
| **2** | `Qwen3.5-14B` / `Qwen3.5-32B` or `Qwen3.8-14B` / `Qwen3.8-35B-A3B` exist | **All return HTTP 401 (non-existent).** `Qwen3.5` dense sizes are strictly `0.8B`, `2B`, `4B`, `9B`, **`27B`**. `Qwen3.6` has **`27B`** & **`35B-A3B`**; `Qwen3.8` has **`27B`** (plus 180B `Flash-Next` & 2.4T). | Pin **`Qwen/Qwen3.8-27B`** (`27.78B`, `51.75 GiB` BF16) as the undisputed dense Qwen flagship. |
| **3** | `google/gemma-4-27B-it` exists; Gemma 4 MoE has PLE bloat like `E4B` | **`google/gemma-4-27B-it` returns HTTP 401 (non-existent).** Gemma 4 skipped 27B in favor of **`google/gemma-4-12B-it`** (11.96B), **`google/gemma-4-26B-A4B-it`** (25.81B / 3.8B active), and **`google/gemma-4-31B-it`** (31.27B). Crucially, **all three have `hidden_size_per_layer_input=0` (ZERO PLE bloat!)** and are **Apache 2.0 & UNGATED**. | `gemma-4-26B-A4B-it` (`48.07 GiB` BF16 / `14.8 GiB` NF4) has the cleanest VRAM profile of any 25B+ MoE, with no PLE freeze trap. |
| **4** | `THUDM/GLM-4-32B` / `GLM-4.5-Air` are compact 2026 GLM options | `THUDM/GLM-4-32B-0414` returns **HTTP 401** (Zhipu migrated to **`zai-org/`**; only `THUDM/GLM-Z1-32B-0414` redirects). **`zai-org/GLM-4.5-Air` is `110.47B` BF16** (too large!). The true 2026 compact MoE is **`zai-org/GLM-4.7-Flash` (`31.22B` / ~3.6B active, MIT, MLA KV cache)**. | Always pin `zai-org/` repos; use **`zai-org/GLM-4.7-Flash`** (`58.16 GiB` BF16, `1.65 GiB` 8K $G=4$ MLA KV cache). |
| **5** | `mistralai/Devstral-Small-2-24B-Instruct-2512` is a BF16 24B model | **Ships FP8-only (`F8_E4M3: 22.23B + BF16: 1.78B = 24.02 GiB`) — no official BF16 repo exists!** Worse, the repo stores a duplicate `consolidated.safetensors` (**`48.04 GiB`** download unless excluded!), has **no native thinking mode**, and A100 lacks FP8 Tensor Cores (must upcast to `44.72 GiB` BF16, OOMing A100-40GB!). | Pass `ignore_patterns=["consolidated*.safetensors"]`; use on H100/G4 (native FP8) or L4/A100 via 4-bit QLoRA; best suited for fast non-thinking tool calling, not deep static deobfuscation. |
| **6** | DeepSeek released newer 14B–32B distills after Jan 2025 | **`DeepSeek-R1-0528-Qwen3-14B` & `32B` return HTTP 401 (do not exist).** `DeepSeek-R1-0528` only shipped an `8B` distill; smallest `DeepSeek-V4` checkpoint is `DeepSeek-V4-Flash` (**284B**). | Jan 2025 `DeepSeek-R1-Distill-Qwen-14B/32B` are obsolete vs. 2026 `Qwen3.8-27B`, `gemma-4-12B/31B-it`, and `NousCoder-14B`. |
| **7** | `openai/gpt-oss-20b` loads like standard Qwen/Llama BF16 models | **Ships native MXFP4 (`12.82 GiB` on disk: `1.80B` BF16 + `19.11B` U8 MXFP4)** — fits Colab L4 24GB natively! **Traps**: (a) **Harmony channel format is mandatory** (`<\|channel\|>analysis`/`commentary`/`final` + TypeScript `functions.` tool defs); (b) BF16 LoRA upcasting jumps to **`~39–44 GiB`** (needs A100-80GB/H100 or Unsloth QLoRA `~14–16 GiB` on L4). | Fastest L4-native 20B+ MoE, but requires dedicated `HarmonyPromptStrategy` and QLoRA/BF16-upcast awareness. |
| **8** | `Step-3.5/3.7-Flash`, `MiMo-V2/V2.6-Flash`, `Ling-3.2-air`, `Qwen3-Coder-Next`, `DeepSWE-Preview`, `EXAONE-4.5-33B` fit cleanly | Live HF audit reveals: `Qwen3-Coder-Next` (**79.67B**), `Ling-3.2-air` (**127.92B**), `Qwen3.8-Flash-Next` (**180.00B**), `Step-3.5/3.7-Flash` (**199–201B**), `MiMo-V2/V2.6-Flash` (**310B**) exceed single-GPU 40B bounds; `DeepSWE-Preview` (**`122.05 GiB` FP32**) & `DeepCoder-14B-Preview` (**`55.0 GiB` FP32**) ship FP32 weights; `EXAONE-4.5-33B` is **Non-Commercial (`EXAONE 1.2 - NC`)**; `MiniMax-H3` (33.1B) is a non-LLM media model. | Saves hours of wasted downloads and license violations; documented cleanly in Section 2.3. |
| **9** | Colab Pro+ maxes out at A100-80GB / expensive H100 | **Since Mar–Aug 2026, Colab Pro+ offers the `G4` runtime: NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB` GDDR7 VRAM, native FP8/NVFP4, `~8.9–10.5 CU/hr`!)** — **more VRAM than A100-80GB/H100-80GB at ~55% the CU cost of H100 (`~18.05 CU/hr`)!** | **Game-changer for `obf-re-rl`**: A single `G4` 96GB instance holds 27B–36B BF16 LoRA GRPO *or* `Qwen4-35B-A3B-FP8` (`56 GiB`) with ~38 GiB headroom; concurrent `G4` + `A100-80GB` enables decoupled vLLM rollout + GRPO training. |

---

## 2. Live-Verified Master Comparison Tables (Dec 7, 2026)

All weight footprints use exact `safetensors` parameter counts converted to GiB (`10^9 / 2^30`). **4-bit NF4** estimates include ~0.55 B/param quantization overhead + unquantized embeddings/LM-head/vision weights (`~0.58–0.62×` parameter count in GiB, or exact native disk size for `gpt-oss-20b` MXFP4 and `Inkling-2-Mini` NVFP4/MXFP8). **KV Cache** is calculated exactly in BF16 (`2 B/elem`) for **$G=4$ concurrent GRPO rollouts** at **8K** (static RE) and **16K** (multi-turn agentic RE) context, including fixed FP32 recurrent state for Gated DeltaNet / Mamba-2 hybrid layers and compressed latent cache for MLA.

**Colab GPU Usable VRAM Tiers (Dec 2026 Pro+):**
* **L4 (`sm_89`, Ada)**: **22.5 GiB** usable (`24 GB`), 300 GB/s, native BF16/FP8, ~1.7–4.5 CU/hr.
* **A100-40GB (`sm_80`, Ampere)**: **39.5 GiB** usable (`40 GB`), 1,555 GB/s, native BF16 (**NO native FP8**), ~5.3–12.0 CU/hr.
* **A100-80GB (`sm_80`, Ampere)**: **79.2 GiB** usable (`80 GB`), 1,935 GB/s, native BF16 (**NO native FP8**), ~6.8–15.0 CU/hr.
* **G4 (`sm_120`, Blackwell RTX PRO 6000)**: **94.5 GiB** usable (`96 GB`), native BF16/FP8/FP4, ~8.9–11.0 CU/hr *(Pro+ only)*.
* **H100-80GB (`sm_90`, Hopper)**: **79.2 GiB** usable (`80 GB`), 3,350 GB/s, native BF16/FP8, ~18.0 CU/hr *(Pro+ only)*.
* *(Non-SLA Observation Disclaimer: Dec 7 pre-probe ranges above are historical estimates; live Dec 8 account- and date-specific observations — `G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr`, NOT Google Colab SLA guarantees — are archived in [`docs/evidence/cu_ledger.json`](../evidence/cu_ledger.json).)*

### 2.1 Dense 12B–36B Open-Weight Contenders (All HTTP 200 & Ungated Verified)

| Verified HF Repo ID | License / Gated | Total Params | Arch (`config.architectures`) & Attention Layout | Native Ctx | Thinking & Tool-Calling Format | vLLM / Unsloth / TRL LoRA GRPO | BF16 / 4-bit Weights (GiB) | KV Cache 8K / 16K ($G=4$) | Colab Fit: L4 / A100-40 / A100-80 / G4-96 / H100 |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **`Qwen/Qwen3.8-27B`** | Apache-2.0 / No | **27.78B** | `Qwen3_5ForConditionalGeneration` (48 GDN + 16 Full, 4 KV, `hd=256`, VLM) | 262K | `<think>` (`reasoning_effort`: `xhigh`/`medium`/`low` + `enable_thinking` + `preserve_thinking`); XML `<tool_call><function=...>` (`qwen3_coder`) | **vLLM/SGLang native** (`--language-model-only`); **Unsloth & TRL GRPO supported** (needs `fla`/`causal-conv1d` on `sm_80+`) | **51.75 / 16.0** *(FP8: 28.8)* | **2.57 / 4.57 GiB** | L4: 4b inf tight · A40: 4b QLoRA/FP8 inf · **A80/G4/H100: BF16 LoRA GRPO** |
| **`Qwen/Qwen3.6-27B`** | Apache-2.0 / No | **27.78B** | `Qwen3_5ForConditionalGeneration` (48 GDN + 16 Full, 4 KV, `hd=256`, VLM) | 262K | `<think>` (`enable_thinking`, `preserve_thinking`); XML `<tool_call><function=...>` (`qwen3_coder`) | Same as `Qwen3.8-27B` (strictly superseded by `Qwen3.8-27B`) | **51.75 / 16.0** | **2.57 / 4.57 GiB** | L4: 4b inf tight · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA GRPO** |
| **`Qwen/Qwen3.5-27B`** | Apache-2.0 / No | **27.78B** | `Qwen3_5ForConditionalGeneration` (48 GDN + 16 Full, 4 KV, `hd=256`, VLM) | 262K | `<think>` (`enable_thinking`); XML `<tool_call><function=...>` (`qwen3_coder`) | Same as `Qwen3.8-27B` (superseded by `Qwen3.6/3.8-27B`) | **51.75 / 16.0** | **2.57 / 4.57 GiB** | L4: 4b inf tight · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA GRPO** |
| **`google/gemma-4-31B-it`** | Apache-2.0 / No | **31.27B** | `Gemma4ForConditionalGeneration` (50 SWA-1024 [16 KV, `hd=256`] + 10 Full [4 KV, `hd=512`], **PLE=0**, VLM) | 262K | `<\|channel>thought...<channel\|>` (`enable_thinking=True/False`); native `<\|call:fn{...}<call\|>` + `<\|tool_response>` | **vLLM/SGLang native**; **Unsloth Gemma-4 LoRA/GRPO notebook**; TRL native (`AutoModelForImageTextToText`) | **58.25 / 17.8** | **5.62 / 8.12 GiB** | L4: OOM · A40: 4b QLoRA GRPO · **A80/G4/H100: BF16 LoRA GRPO** |
| **`google/gemma-4-12B-it`** | Apache-2.0 / No | **11.96B** | `Gemma4UnifiedForConditionalGeneration` (40 SWA-1024 [8 KV, `hd=256`] + 8 Full [1 KV, `hd=512`], **PLE=0**) | 262K | `<\|channel>thought...<channel\|>` (`enable_thinking`); native `<\|call:fn{...}<call\|>` | **vLLM/Unsloth/TRL native** (unified encoder-free arch, cleanest 12B) | **22.28 / 6.8** | **1.75 / 2.25 GiB** | **L4: 4b QLoRA GRPO** · **A40: BF16 LoRA GRPO** · A80/G4/H100: high-batch BF16 |
| **`meta-models/Muse-Glimmer-30B`** | Apache-2.0 / No | **29.78B** | `MuseGlimmerForConditionalGeneration` (39 SWA-2048 + 13 Full-NoPE, **2 KV**, `hd=128`, 28B text + 2B ViT) | 131K | Custom **ATEM protocol** (`to=self` reasoning, `reasoning_strength`: `low`/`med`/`high`; `<atem:function_calls><atem:invoke>`) | vLLM uses `--model-impl transformers` (slower); **TRL AsyncGRPO verified on 1×H100-80GB** (tight); Unsloth GGUF | **55.46 / 17.5** | **0.71 / 1.12 GiB** | L4: 4b inf tight · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA GRPO** |
| **`mistralai/Devstral-Small-2-24B-Instruct-2512`** | Apache-2.0 / No | **24.01B** | `Mistral3ForConditionalGeneration` (40L Dense GQA, 8 KV, `hd=128`, VLM, **FP8 weights only!**) | 256K *(393K cfg)* | **Non-thinking**; first-class Mistral `[TOOL_CALLS]` (`--tool-call-parser mistral`), Vibe CLI prompt | **vLLM/SGLang native** (FP8 on `sm_89/90/120`); LoRA/GRPO requires FP8->BF16 dequant (`44.7 GiB`) or 4-bit QLoRA | **44.72* / 13.5** *(Native FP8: 24.02)* | **5.00 / 10.00 GiB** | L4: 4b QLoRA only (FP8 24G OOMs 22.5G!) · A40: 4b QLoRA (no FP8!) · **A80/G4/H100: FP8/BF16 LoRA** |
| **`Qwen/Qwen3-32B`** | Apache-2.0 / No | **32.76B** | `Qwen3ForCausalLM` (64L Dense GQA, 8 KV, `hd=128`, text-only) | 40K *(131K YaRN)* | `<think>` (`enable_thinking` + `/think` `/no_think`); `<tool_call>` JSON (`hermes`) | **100% Day-0 Gold Standard** in vLLM, Unsloth `FastLanguageModel`, TRL GRPO (zero VLM/SSM quirks) | **61.03 / 18.3** | **8.00 / 16.00 GiB** | L4: OOM · A40: 4b QLoRA GRPO · **A80/G4/H100: BF16 LoRA GRPO** |
| **`Qwen/Qwen3-14B`** | Apache-2.0 / No | **14.77B** | `Qwen3ForCausalLM` (40L Dense GQA, 8 KV, `hd=128`, text-only) | 40K *(131K YaRN)* | `<think>` (`enable_thinking` + `/think` `/no_think`); `<tool_call>` JSON (`hermes`) | **100% Day-0 Gold Standard** in vLLM, Unsloth, TRL GRPO | **27.51 / 8.3** | **5.00 / 10.00 GiB** | **L4: 4b QLoRA GRPO** · **A40: BF16 inf / QLoRA GRPO** · **A80/G4/H100: BF16 LoRA GRPO** |
| **`NousResearch/NousCoder-14B`** | Apache-2.0 / No | **14.77B** | `Qwen3ForCausalLM` (40L Dense GQA, 8 KV, `hd=128`, RL on Qwen3-14B) | 80K | `<think>` + `<tool_call>` (inherits Qwen3 template; 67.87% LCB v6!) | **100% Day-0 Gold Standard** (pure `Qwen3ForCausalLM`, Unsloth/vLLM/TRL) | **27.51 / 8.3** | **5.00 / 10.00 GiB** | **L4: 4b QLoRA GRPO** · **A40: BF16 inf / QLoRA GRPO** · **A80/G4/H100: BF16 LoRA GRPO** |
| **`Qwen/Qwen2.5-Coder-32B-Instruct`** | Apache-2.0 / No | **32.76B** | `Qwen2ForCausalLM` (64L Dense GQA, 8 KV, `hd=128`, text-only) | 32K | **Non-thinking**; `<tool_call>` JSON (`hermes`) | **100% Day-0 Gold Standard** (clean non-thinking C11 syntax baseline) | **61.03 / 18.3** | **8.00 / 16.00 GiB** | L4: OOM · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA GRPO** |
| **`Qwen/Qwen2.5-Coder-14B-Instruct`** | Apache-2.0 / No | **14.77B** | `Qwen2ForCausalLM` (48L Dense GQA, 8 KV, `hd=128`, text-only) | 32K | **Non-thinking**; `<tool_call>` JSON (`hermes`) | **100% Day-0 Gold Standard** (14B non-thinking C11 control) | **27.51 / 8.3** | **6.00 / 12.00 GiB** | **L4: 4b QLoRA** · **A40: BF16 inf / QLoRA** · **A80/G4/H100: BF16 LoRA** |
| **`Qwen/QwQ-32B`** | Apache-2.0 / No | **32.76B** | `Qwen2ForCausalLM` (64L Dense GQA, 8 KV, `hd=128`, text-only) | 40K *(131K)* | Always-on `<think>` (`deepseek_r1` parser); `<tool_call>` JSON | **100% Day-0 Gold Standard** (superseded by `Qwen3-32B` & `Qwen3.8-27B`) | **61.03 / 18.3** | **8.00 / 16.00 GiB** | L4: OOM · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA** |
| **`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` / `32B`** | MIT / No | **14.77B / 32.76B** | `Qwen2ForCausalLM` (48L / 64L Dense GQA, 8 KV, `hd=128`) | 131K | Always-on `<think>` (no system role recommended); **no native tool-call template** | **100% Day-0 Gold Standard** — *but Jan 2025 checkpoints heavily outdated vs. 2026 models* | **27.51 / 8.3** & **61.03 / 18.3** | **6.0 / 12.0** & **8.0 / 16.0 GiB** | 14B: L4 QLoRA / A40 BF16 · 32B: A40 QLoRA / A80 BF16 |
| **`microsoft/Phi-4-reasoning-plus`** *(and `Phi-4-reasoning`)* | MIT / No | **14.66B** | `Phi3ForCausalLM` (40L Dense GQA, 10 KV, `hd=128`, text-only) | 32K | Always-on `<think>` (`deepseek_r1` parser); **no native tool-call template** | vLLM/Unsloth/TRL native — *official card warns: math-only scope (53.1% LCB)* | **27.31 / 8.2** | **6.25 / 12.50 GiB** | **L4: 4b QLoRA** · **A40: BF16 inf / QLoRA** · A80/G4/H100: BF16 LoRA |
| **`zai-org/GLM-Z1-32B-0414`** *(and `GLM-4-32B-0414`)* | MIT / No | **32.57B** | `Glm4ForCausalLM` (61L Dense GQA, **2 KV**, `hd=128`, text-only) | 32K *(131K Rum.)* | `<think>` (Z1) / Non-thinking (GLM-4); custom GLM tool tags | vLLM/SGLang/TRL native; Unsloth supported; tiny KV cache (2 KV) — *2025 gen* | **60.66 / 18.2** | **1.91 / 3.81 GiB** | L4: OOM · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA** |
| **`mistralai/Ministral-3-14B-Reasoning-2512`** | Apache-2.0 / No | **13.95B** | `Mistral3ForConditionalGeneration` (40L Dense GQA, 8 KV, `hd=128`, VLM) | 262K | `[THINK]...[/THINK]` (`--reasoning-parser mistral`); `[TOOL_CALLS]` (`mistral`) | vLLM/SGLang/Unsloth/TRL native *(exclude duplicate `consolidated.safetensors`!)* | **25.97 / 7.9** | **5.00 / 10.00 GiB** | **L4: 4b QLoRA** · **A40: BF16 inf / QLoRA** · A80/G4/H100: BF16 LoRA |
| **`mistralai/Magistral-Small-2509`** | Apache-2.0 / No | **24.01B** | `Mistral3ForConditionalGeneration` (40L Dense GQA, 8 KV, `hd=128`, VLM) | 131K | `[THINK]...[/THINK]` (`mistral`); `[TOOL_CALLS]` (`mistral`) | vLLM/Unsloth/TRL native *(exclude duplicate `consolidated.safetensors`!)* | **44.72 / 13.5** | **5.00 / 10.00 GiB** | L4: 4b inf · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA** |
| **`ByteDance-Seed/Seed-OSS-36B-Instruct`** | Apache-2.0 / No | **36.15B** | `SeedOssForCausalLM` (64L Dense GQA, 8 KV, `hd=128`, text-only) | 512K | `<seed:think>` with explicit `--thinking_budget` token cap; `<function=...>` (`seed_oss`) | vLLM/TRL native (`auto_map=False`); heavy 67.3 GiB BF16 weights | **67.34 / 20.2** | **8.00 / 16.00 GiB** | L4: OOM · A40: 4b QLoRA · A80/H100: BF16 inf tight · **G4-96: BF16 LoRA** |
| **`allenai/Olmo-3.1-32B-Think`** *(and `Olmo-3-32B-Think`)* | Apache-2.0 / No | **32.23B** | `Olmo3ForCausalLM` (48 SWA-4096 + 16 Full, 8 KV, `hd=128`, fully open RLVR) | 64K | `<think>` + `functions.` tool calling | vLLM/Unsloth/TRL native (`auto_map=False`); fully open data/recipes | **60.04 / 18.0** | **5.00 / 7.00 GiB** | L4: OOM · A40: 4b QLoRA · **A80/G4/H100: BF16 LoRA** |
| **`nvidia/OpenCodeReasoning-Nemotron-32B`** *(and `14B`)* | Apache-2.0 / No | **32.76B / 14.77B** | `Qwen2ForCausalLM` (64L / 48L Dense GQA, 8 KV, `hd=128`) | 32K | `<think>` (code-reasoning SFT on Qwen2.5); `<tool_call>` | **100% Day-0 Gold Standard** (pure Qwen2) — *mid-2025 gen* | **61.03 / 18.3** | **8.00 / 16.00 GiB** | 32B: A40 QLoRA / A80 BF16 (14B: L4 QLoRA / A40 BF16) |

*\*`Devstral-Small-2-24B-Instruct-2512` stores weights on HF in FP8 (`24.02 GiB` shards + duplicate `24.02 GiB` consolidated file); `44.72 GiB` is its dequantized BF16 footprint required for BF16 LoRA or A100 execution.*

---

### 2.2 Sparse MoE 16B–57B Contenders (All HTTP 200 & Ungated Verified)

| Verified HF Repo ID | License / Gated | Total / Active Params | Arch & Expert / Attention Geometry | Native Ctx | Thinking & Tool-Calling Format | vLLM / Unsloth / TRL LoRA GRPO | BF16 / 4-bit Weights (GiB) | KV Cache 8K / 16K ($G=4$) | Colab Fit: L4 / A100-40 / A100-80 / G4-96 / H100 |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **`Qwen/Qwen3.6-35B-A3B`** | Apache-2.0 / No | **35.95B / ~3.0B** | `Qwen3_5MoeForConditionalGeneration` (256E/top8 + 1 shared; 30 GDN + 10 Full, 2 KV, `hd=256`, **ZERO PLE**, MTP) | 262K | `<think>` (`enable_thinking`, `preserve_thinking`); XML `<tool_call><function=...>` (`qwen3_coder`) | **vLLM/SGLang native** (`--language-model-only` + MTP); **Unsloth BF16 Split-LoRA + GSPO** *(no BnB 4-bit MoE QLoRA!)* | **66.97 / 20.0** *(FP8: 35.1)* | **0.86 / 1.49 GiB** | L4: OOM · A40: 4b inf only · A80/H100: BF16 inf / tight LoRA · **G4-96: BF16 Split-LoRA GSPO!** |
| **`Qwen/Qwen4-35B-A3B`** *(and **`Qwen4-35B-A3B-FP8`**)* | Apache-2.0 / No | **56.82B** *(35B MoE + 20.5B PLE + 2B MTP)* / **~3.8B** | `Qwen4MoeForConditionalGeneration` (256E/top8 + 1 shared; 30 GDN + 10 QSA [2K budget], 2 KV, `hd=256`, 10M N-gram PLE) | **1,048K (1M)** | `<think>` (`reasoning_effort`: `xhigh`/`high`/`low`/`off` + `preserve_thinking`); custom `tiktoken` tokenizer (`trust_remote_code=True`); `--tool-call-parser qwen4` | **Day-0 vLLM/SGLang `qwen4` Docker images**; **TRL AsyncGRPO verified** (HF cyber triage demo on **2×H200**); Unsloth GGUF (**BF16 105.8 GiB OOMs single Colab GPUs!**) | **105.84 / ~35.0** *(Official FP8: **56.03**)* | **0.86 / 1.49 GiB** | **BF16 OOMs ALL single Colab GPUs!** · A40: 4b GGUF inf · **G4-96 & H100-80: Official FP8 inf!** (Multi-GPU/H200 for BF16 RL) |
| **`Qwen/Qwen3.5-35B-A3B`** | Apache-2.0 / No | **35.95B / ~3.0B** | `Qwen3_5MoeForConditionalGeneration` (256E/top8 + 1 shared; 30 GDN + 10 Full, 2 KV, `hd=256`, MTP) | 262K | `<think>` (`enable_thinking`); XML `<tool_call><function=...>` (`qwen3_coder`) | **vLLM/Unsloth BF16 Split-LoRA + GSPO** *(superseded by `Qwen3.6-35B-A3B`, same exact arch)* | **66.97 / 20.0** | **0.86 / 1.49 GiB** | L4: OOM · A40: 4b inf only · A80/H100: BF16 inf · **G4-96: BF16 Split-LoRA GSPO** |
| **`google/gemma-4-26B-A4B-it`** | Apache-2.0 / No | **25.81B / 3.8B** | `Gemma4ForConditionalGeneration` (128E/top8 + 1 shared; 25 SWA-1024 [8 KV, `hd=256`] + 5 Full [2 KV, `hd=512`], **PLE=0**, VLM) | 262K | `<\|channel>thought...<channel\|>` (`enable_thinking`); native `<\|call:fn{...}<call\|>` | **vLLM/SGLang native**; **Unsloth official `gemma-4-26B-A4B-it` BF16 Split-LoRA + GSPO**; TRL native | **48.07 / 14.8** | **1.41 / 2.03 GiB** | **L4: 4b inf (~18 GiB)** · A40: 4b inf · **A80/G4/H100: BF16 Split-LoRA GSPO!** |
| **`nvidia/Nemotron-Cascade-2-30B-A3B`** | NVIDIA Open Model / No | **31.58B / ~3.5B** | `NemotronHForCausalLM` (**`auto_map=True`**; 128E/top6 + 1 shared; **23 Mamba-2 + 23 MoE + 6 Full Attn**, 2 KV, `hd=128`) | 262K | `<think>` (`enable_thinking` + `reasoning_budget`, `--reasoning-parser nano_v3`); XML `<tool_call><function=...>` (`qwen3_coder`) | vLLM/SGLang (`--trust-remote-code --mamba-ssm-cache-dtype float32`); Unsloth BF16 LoRA (Mamba-2 kernels require `sm_80+`, extra RL complexity) | **58.82 / 17.6** | **0.37 / 0.55 GiB** | L4: 4b inf tight · A40: 4b inf · **A80/G4/H100: BF16 LoRA GSPO** |
| **`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** | OpenMDW-1.1 / No | **32.91B** *(31.58B + MTP)* / **~3.5B** | `NemotronHForCausalLM` (**`auto_map=False`** native!; 128E/top6 + 1 shared; 23 Mamba-2 + 23 MoE + 6 Attn, 2 KV, `hd=128`, MTP) | 262K *(1M NVFP4)* | `<think>` (`enable_thinking`, `truncate_history_thinking`, `--reasoning-parser nemotron_v3`); XML `<tool_call><function=...>` (`qwen3_coder`) | **vLLM/SGLang native** (MTP/DFlash/DSpark); **Unsloth Nemotron-3.5 BF16 LoRA**; GRPO-pretrained by NVIDIA (`NeMo Gym`) | **61.31 / 18.4** *(NVFP4: ~19.5)* | **0.37 / 0.55 GiB** | L4: 4b inf tight · A40: 4b inf · **A80/G4/H100: BF16 LoRA GSPO** |
| **`zai-org/GLM-4.7-Flash`** | MIT / No | **31.22B / ~3.6B** | `Glm4MoeLiteForCausalLM` (**`auto_map=False`**; 64E/top4 + 1 shared; 47L **MLA** `kv_lora_rank=512`, 1 MTP) | 202K | `<think>` + **Preserved Thinking** (`--reasoning-parser glm45`); XML `<tool_call>{fn}<arg_key>...<arg_value>...</tool_call>` (`glm47`) | **vLLM/SGLang native**; **Unsloth official GLM-4.7-Flash BF16 LoRA notebook**; TRL/PEFT native | **58.16 / 17.4** | **1.65 / 3.30 GiB** | L4: 4b inf tight · A40: 4b inf · **A80/G4/H100: BF16 Split-LoRA GSPO** |
| **`openai/gpt-oss-20b`** | Apache-2.0 / No | **20.91B / 3.6B** | `GptOssForCausalLM` (**`auto_map=False`**; 32E/top4; 12 SWA-128 + 12 Full, 8 KV, `hd=64`, **native MXFP4**) | 131K | **Mandatory Harmony format** (`<\|channel\|>analysis`/`commentary`/`final`; `reasoning_effort`: `low`/`med`/`high`; TS `functions.` + built-in `python`) | **vLLM/SGLang/TRL/Unsloth native** — **ONLY 20B+ MoE supporting 4-bit RL on L4 (~15 GiB via Unsloth FlexAttn)** *(pass `ignore_patterns=["original/*"]` to skip duplicate 12.8 GiB!)* | **38.95* / 12.82** *(Native MXFP4!)* | **0.76 / 1.51 GiB** | **L4: Native MXFP4 inf (~15 GiB) + QLoRA!** · **A40: QLoRA/MXFP4** · **A80/G4/H100: BF16 LoRA GSPO** |
| **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** | Apache-2.0 / No | **30.53B / 3.3B** | `Qwen3MoeForCausalLM` (128E/top8; 48L pure GQA, 4 KV, `hd=128`, text-only) | 262K | **Non-thinking only**; XML `<tool_call><function=...>` (`qwen3_coder`) | **100% Rock-Solid Standard MoE** in vLLM, **Unsloth BF16 Split-LoRA + GSPO** (~63–72 GiB; no VLM, no Mamba, no GDN!) | **56.87 / 17.0** | **3.00 / 6.00 GiB** | L4: 4b inf tight · A40: 4b inf · **A80/G4/H100: BF16 Split-LoRA GSPO!** |
| **`Qwen/Qwen3-30B-A3B-Thinking-2507`** *(also `Instruct-2507` & base `Qwen3-30B-A3B`)* | Apache-2.0 / No | **30.53B / 3.3B** | `Qwen3MoeForCausalLM` (128E/top8; 48L pure GQA, 4 KV, `hd=128`, text-only) | 262K *(40K orig)* | Always-on `<think>` (`deepseek_r1`); `<tool_call>` JSON (`hermes`) | **100% Rock-Solid Standard MoE** in vLLM, **Unsloth BF16 Split-LoRA + GSPO** (zero exotic kernels) | **56.87 / 17.0** | **3.00 / 6.00 GiB** | L4: 4b inf tight · A40: 4b inf · **A80/G4/H100: BF16 Split-LoRA GSPO!** |
| **`thinkingmachines/Inkling-2-Mini`** | Apache-2.0* / No | **26.39B / 3.4B** *(5.4B eff. via 3× loop)* | `Inkling2LoopForConditionalGeneration` (128E/top8; 24 physical -> **48 looped passes**, layers 6–17 ×3; **NVFP4+MXFP8 mixed**) | **1,048K (1M)** | Continuous `reasoning_effort` (`0.0–0.99` or `none`..`max`); custom `<\|message_model\|>` + tool specs | SGLang/Transformers/llama.cpp day-0; **NOT turnkey for Unsloth/TRL GRPO** (looped weights + NVFP4/MXFP8 + refusal risk!) | **~49.1* / 18.78** *(Native mixed FP4/FP8)* | **1.63 / 2.63 GiB** | L4: ~22G (too tight) · A40: inf (dequant) · **G4-96: Native NVFP4/MXFP8 inf!** |
| **`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`** | NVIDIA Nemotron / No | **31.58B / ~3.5B** | `NemotronHForCausalLM` (`auto_map=True`; 128E/top6 + 1 shared; 23 Mamba-2 + 23 MoE + 6 Attn) | 262K | `<think>` (`enable_thinking`, `nano_v3`); XML `<tool_call><function=...>` | vLLM/Unsloth supported — *superseded by `Nemotron-Cascade-2` & `Nemotron-3.5-Lightning`* | **58.82 / 17.6** | **0.37 / 0.55 GiB** | A40: 4b QLoRA · A80/G4/H100: BF16 LoRA |
| **`arcee-ai/Trinity-Mini`** | OpenMDW-1.1 / No | **26.12B / 3.0B** | `AfmoeForCausalLM` (`auto_map=True`; 128E/top8 + 1 shared; 24 SWA-2048 + 8 Full, 4 KV, `hd=128`) | 131K | `<think>` + `<tool_call>` | Custom `AfmoeForCausalLM` (`trust_remote_code=True`); limited Unsloth/GRPO recipes | **48.66 / 15.0** | **0.88 / 1.38 GiB** | L4: 4b inf · A40: 4b QLoRA · A80/G4/H100: BF16 LoRA |
| **`inclusionAI/Ling-mini-2.0`** | MIT / No | **16.26B / 1.4B** | `BailingMoeV2ForCausalLM` (`auto_map=True`; 256E/top8 + 1 shared; 20L GQA, 4 KV, `hd=128`) | 32K *(128K YaRN)* | `<think>` + `<tool_call>` | Custom `BailingMoeV2` (`trust_remote_code=True`); tiny 1.4B active limits deep RE capacity | **30.28 / 9.2** | **1.25 / 2.50 GiB** | **L4: 4b QLoRA** · **A40: BF16 inf / QLoRA** · A80/G4/H100: BF16 LoRA |

*\*`openai/gpt-oss-20b` (`12.82 GiB` MXFP4) and `thinkingmachines/Inkling-2-Mini` (`18.78 GiB` mixed NVFP4/MXFP8) ship pre-quantized; BF16 column shows upcast memory. Note also `Qwen/Qwen-AgentWorld-35B-A3B` (`34.66B` BF16, Apache-2.0) is a specialized **environment-simulation world model** (predicting next tool/OS state, not a code-generation policy) — excluded as a policy base, though intriguing as a future synthetic verifier simulator.*

---

### 2.3 Audited Exclusions, Non-Existent Repo IDs & Oversized Models (Verification Ledger)

| Repo ID Audited | Live Status / Size | Reason Excluded from `obf-re-rl` 12B–40B Pool |
| :--- | :--- | :--- |
| `Qwen/Qwen3.5-14B`, `Qwen3.5-32B`, `Qwen3.6-14B`, `Qwen3.8-14B`, `Qwen3.8-35B-A3B` | **HTTP 401 (Does Not Exist)** | Never released; `27B` is the only Qwen3.5/3.6/3.8 large dense checkpoint. |
| `google/gemma-4-27B-it` / `gemma-4-27b-it` | **HTTP 401 (Does Not Exist)** | Gemma 4 sizes jump `12B-it` -> `26B-A4B-it` -> `31B-it`. |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-14B` & `32B` | **HTTP 401 (Does Not Exist)** | Only `8B` was released; DeepSeek-V4 starts at 284B (`DeepSeek-V4-Flash`). |
| `THUDM/GLM-4-32B`, `THUDM/GLM-Z1-32B`, `THUDM/GLM-4-32B-0414` | **HTTP 401 (Migrated)** | Use `zai-org/GLM-4-32B-0414`, `zai-org/GLM-Z1-32B-0414`, or `zai-org/GLM-4.7-Flash`. |
| `mistralai/Devstral-Small-2-24B-Instruct-2512-BF16` | **HTTP 401 (Does Not Exist)** | Official release is FP8-only (`mistralai/Devstral-Small-2-24B-Instruct-2512`). |
| `agentica-org/DeepSWE-Preview` (`32.76B`) & `DeepCoder-14B-Preview` (`14.77B`) | HTTP 200 (**FP32 Safetensors!**) | **122.05 GiB** and **55.0 GiB** FP32 downloads — avoid on ephemeral Colab disks; superseded by `Qwen3.8-27B` & `NousCoder-14B`. |
| `LGAI-EXAONE/EXAONE-4.5-33B` (`34.35B` BF16) | HTTP 200 (**Non-Commercial**) | Governed by **EXAONE AI Model License Agreement 1.2 - NC** (research-only, non-commercial); strictly dominated by Apache-2.0 `Qwen3.8-27B`. |
| `MiniMaxAI/MiniMax-H3` (`33.12B`) | HTTP 200 (Non-LLM) | Missing causal LM config/tokenizer (Hailuo-3 media foundation checkpoint). |
| `Qwen/Qwen3-Coder-Next` (**79.67B**), `zai-org/GLM-4.5-Air` (**110.47B**), `Qwen/Qwen3.5-122B-A10B` (**125.09B**), `inclusionAI/Ling-3.2-air` (**127.92B**), `Qwen/Qwen3.8-Flash-Next` (**180.00B**), `stepfun-ai/Step-3.5-Flash` (**199.38B**), `Step-3.7-Flash` (**201.37B**), `XiaomiMiMo/MiMo-V2-Flash` (**309.77B**), `MiMo-V2.6-Flash-RL` (**310.76B**) | HTTP 200 (**Oversized 80B–310B**) | Exceed the single-GPU BF16 ceiling (148–579 GiB BF16); even in 4-bit, `Qwen3-Coder-Next` (80B) and `GLM-4.5-Air` (110B) leave minimal GRPO headroom on a single Colab GPU. *(Note: `Qwen3-Coder-Next` 4-bit ~45 GiB is a viable inference-only teacher on A100-80GB/G4-96GB if distillation is ever desired.)* |
| `allenai/OLMoE-1B-7B-0125-Instruct` (`6.92B` / 1.3B active, 4K ctx) | HTTP 200 (Obsolete) | 4K context window and 2024 coding strength; far behind 2026 MoEs. |
| `google/diffusiongemma-26B-A4B-it` | HTTP 200 (Diffusion LM) | Non-autoregressive masked-diffusion architecture — incompatible with standard autoregressive GRPO logprob updates. |

---

## 3. First-Party Verified Benchmark Matrix (Static Coding vs. Agentic RE)

Every score below was extracted directly from official Hugging Face model cards (`README.md`) or verified launch announcements (noting harness differences explicitly):

| Model | Class | LiveCodeBench v6 | Competitive Prog / Math | SWE-bench Verified | SWE-bench Pro | Terminal-Bench (Ver.) | DeepSWE 1.1 | GPQA Diamond | Tool / Agentic (Tau / MCP) |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **`Qwen/Qwen3.8-27B`** | 27.8B Dense | **90.3%** | — | *(QwenSWE: 79.0%)* | **61.7%** | **73.0%** *(TB 2.1)* / 5.6% *(TB 4.1)* | 42.2% | **89.2%** | Agents' Last Exam: 42.9 |
| **`Qwen/Qwen4-35B-A3B`** | 56.8B (3.8B act) | *(FrontierCode 2.0: 16.1%)* | — | — | *(NL2Repo: **51.7%**)* | **21.2%** *(TB 4.1)* | **61.8%** | 86.9% | AutomationBench: **57.9%**, APEX: 59.0% |
| **`Qwen/Qwen3.6-27B`** | 27.8B Dense | 83.9% | AIME26: 94.1% | **77.2%** | 53.5% | 63.4% *(TB 2.1)* / 59.3% *(TB 2.0)* | 13.3% | 87.8% | MCP-Atlas: 62.5% |
| **`Qwen/Qwen3.6-35B-A3B`** | 36.0B (3.0B act) | 80.4% | IMO-Ans: 78.9% | 73.4% *(NV: 70.1%)* | 49.5% | 51.5% *(TB 2.0)* / **44.4%** *(TB 2.1 NV)* | — | 86.0% | TAU3: 67.2%, MCPMark: 37.0%, Pinch: **88.1%** |
| **`nvidia/Nemotron-Cascade-2-30B-A3B`** | 31.6B (3.5B act) | **87.2%** *(88.4%†)* | **IOI'25 Gold (439.3), ICPC'25 Gold (10/12), AIME25: 92.4%** | 50.2% *(OpenHands)* | — | 21.1% *(TB 2.0)* | — | 76.1% | BFCL v4: 52.9% |
| **`google/gemma-4-31B-it`** | 31.3B Dense | 80.0% | **CF ELO 2150**, AIME26: 89.2% | 66.6% *(Meta)* / 52.0% *(Qwen)* | 36.9% | 43.4% *(TB 2.1)* | — | 84.3% | Tau2: **76.9%**, MCP-Atlas: 54.2% |
| **`google/gemma-4-26B-A4B-it`** | 25.8B (3.8B act) | 77.1% | **CF ELO 1718**, AIME26: 88.3% | **57.4%** *(NV)* / 17.4% *(Qwen\*)* | 13.8% *(Qwen\*)* | **37.2%** *(TB 2.1 NV)* / 34.2% *(TB 2.0)* | — | 82.3% | Tau2: 68.2%, SciCode: **40.3%** |
| **`meta-models/Muse-Glimmer-30B`** | 29.8B Dense | — | **AIME26: 94.7%** | 76.0% | 51.2% | 51.7% *(TB 2.1)* | — | 83.5% | **MCP-Atlas: 75.5%**, SciCode: **43.6%** |
| **`thinkingmachines/Inkling-2-Mini`** | 26.4B (3.4B/5.4B) | *(FrontierCode 2.0: 15.1%)* | — | — | *(NL2Repo: 41.8%)* | 5.6% *(TB 4.1)* | 48.2% | 86.9% | APEX-Agents: 50.9% |
| **`zai-org/GLM-4.7-Flash`** | 31.2B (3.6B act) | 64.0% | AIME25: 91.6% | 59.2% | — | — | — | 75.2% | **Tau2: 79.5%**, BrowseComp: 42.8% |
| **`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B`** | 32.9B (3.5B act) | — | — | 51.6% *(NV)* | — | 24.6% *(TB 2.1 NV)* | — | 75.4% | PinchBench: 85.4%, BrowseComp: 37.0% |
| **`mistralai/Devstral-Small-2-24B-Instruct-2512`** | 24.0B Dense (FP8) | — | *(Non-thinking)* | **68.0%** | — | 22.5% *(TB 2.0)* | — | — | Built for Vibe CLI / OpenHands tool loops |
| **`google/gemma-4-12B-it`** | 12.0B Dense | **72.0%** | **CF ELO 1659**, AIME26: 77.5% | — | — | — | — | 78.8% | Tau2: 69.0% |
| **`NousResearch/NousCoder-14B`** | 14.8B Dense | **67.9%** | RL on Qwen3-14B (+7.1 pts) | — | — | — | — | — | Inherits Qwen3-14B tool calling |
| **`openai/gpt-oss-20b`** | 20.9B (3.6B act) | 61.0–63.8% | AIME25: 91.7% | 52.4% *(NV)* / 60.7% *(OH)* | — | 15.2% *(TB 2.1 NV)* | — | 71.5% | Tau2: 47.7%, SciCode: 38.6%, built-in `python` |
| **`Qwen/Qwen3-30B-A3B-Thinking-2507`** | 30.5B (3.3B act) | 66.0% | AIME25: 85.0% | 22.0% | — | — | — | 73.4% | BFCL-v3: 72.4%, Tau2: 49.0% |
| **`mistralai/Magistral-Small-2509`** | 24.0B Dense | 70.9% *(v5)* | AIME25: 77.3% | — | — | — | — | 70.1% | Native `[TOOL_CALLS]` |
| **`mistralai/Ministral-3-14B-Reasoning-2512`** | 14.0B Dense | 64.6% | AIME25: 85.0% | — | — | — | — | 71.2% | Native `[TOOL_CALLS]` |
| **`ByteDance-Seed/Seed-OSS-36B-Instruct`** | 36.2B Dense | 67.4% | AIME25: 84.7% | 56.0% *(OpenHands)* | — | — | — | 71.4% | Tau1-Retail: 70.4% |
| **`microsoft/Phi-4-reasoning-plus`** | 14.7B Dense | 53.1% | AIME25: 78.0% | — | — | — | — | 68.9% | **No native tool calling** (math-scoped) |

*\*Harness Alert*: On Qwen's internal bash/file-edit scaffold, `gemma-4-26B-A4B-it` scored just `17.4%` on SWE-bench Verified, whereas on **NVIDIA's independent `NeMo Evaluator` harness** (using native Gemma tool syntax), `gemma-4-26B-A4B-it` scored **`57.40%` SWE-bench Verified** and **`37.22%` Terminal-Bench 2.1** — confirming that **matching the exact native tool-calling template is critical** for Gemma 4!

---

## 4. Deep Technical Audit & MoE / Large-Dense GRPO Engineering

### 4.1 Qwen 3.8 / 3.6 / 3.5 Dense (`27B`) vs. Sparse MoE (`35B-A3B`, `Qwen4-35B-A3B`, `Qwen3-30B-A3B`)
* **`Qwen/Qwen3.8-27B` (The Overall Heavyweight Dense King)**: Same rock-solid `Qwen3_5ForConditionalGeneration` architecture as `Qwen3.5-27B` and `Qwen3.6-27B` (`48` Gated DeltaNet + `16` Full Attention layers, `4` KV heads, `head_dim=256`, `27.78B` BF16 = `51.75 GiB`), but with a **massive post-training leap**: **90.3% LiveCodeBench v6**, **73.0% Terminal-Bench 2.1**, **61.7% SWE-bench Pro**, and **42.2% DeepSWE 1.1**. Because 75% of layers are fixed-state Gated DeltaNet, its **16K $G=4$ KV cache is only `4.57 GiB`** (vs. `16.00 GiB` for dense `Qwen3-32B`!).
  * *Operational Guard*: Defaults to `reasoning_effort="xhigh"`, which can burn 10K+ tokens overthinking simple turns. Always pass `reasoning_effort="medium"` or `"low"` during early RL rollouts and enable `preserve_thinking=True` for multi-turn agentic RE loops. Use `--language-model-only` in vLLM to skip loading the unused vision tower during text-only x86-64/C rollouts.
* **`Qwen/Qwen3.6-35B-A3B` (The Practical 2026 MoE Workhorse)**: `35.95B` total (`66.97 GiB` BF16 / `~20.0 GiB` 4-bit) with **~3B active** (`256` experts, `8` routed + `1` shared) and **zero PLE bloat**. Hits **73.4% SWE-bench Verified**, **49.5% SWE-bench Pro**, **80.4% LiveCodeBench v6**, **51.5% Terminal-Bench 2.0**, and **88.1% PinchBench**, with an ultra-lean **`0.86 GiB` 8K $G=4$ KV cache** (`1.49 GiB` at 16K!). Runs BF16 inference on A100-80GB/H100, BF16 LoRA GRPO on **Colab G4 (96GB)**, and 4-bit QLoRA GRPO on **A100-40GB/80GB** with mature Unsloth/TRL MoE recipes (`LR ≈ 5e-5`).
* **`Qwen/Qwen4-35B-A3B` (Dec 4, 2026 — Bleeding-Edge Agentic Giant with PLE Caveat)**: Introduces **Qwen Sparse Attention (QSA)** (2,048-token dynamic retrieval budget over 1M native context), 4-stream gated residuals, and a **20.5B Per-Layer N-gram Embedding (PLE) table** at layer 2 (`56.82B` total = **`105.84 GiB` BF16** / **`56.03 GiB` FP8**). Crushes `Qwen3.8-27B` on **DeepSWE 1.1 (`61.8%` vs `42.2%`)**, **Terminal-Bench 4.1 (`21.2%` vs `5.6%`)**, and **NL2Repo (`51.7%` vs `42.3%`)**; Hugging Face even validated **TRL `AsyncGRPOTrainer` LoRA RL on CyberDefense Bench** on Day 0!
  * *Why It Is #2 (Not #1 Yet) for Colab GRPO*: (1) BF16 (`105.84 GiB`) OOMs every single Colab GPU; (2) single-GPU Colab inference requires `Qwen4-35B-A3B-FP8` (`56.03 GiB`) on **H100-80GB or G4-96GB** (won't run native FP8 on A100); (3) requires bleeding-edge `vllm/vllm-openai:qwen4` container + custom `tiktoken` tokenizer (`trust_remote_code=True` or `huggingface/Qwen4-35B-A3B-processor`); (4) verbose default thinking (~205K tokens on AA tasks — must cap via `reasoning_effort="low"|"high"`). As soon as Unsloth/TRL lands single-GPU 4-bit QLoRA + frozen-PLE offloading on G4-96GB, `Qwen4-35B-A3B` becomes our #1 MoE RL base.
* **`Qwen/Qwen3-Coder-30B-A3B-Instruct` & `Qwen3-30B-A3B-Thinking-2507` (Zero-Exotic-Kernel MoE Fallback)**: Pure `Qwen3MoeForCausalLM` (`30.53B` / `3.3B` active, `56.87 GiB` BF16, zero VLM, zero GDN/Mamba custom kernels). If any Colab CUDA/Triton environment hits `flash-linear-attention` issues with Qwen3.5/3.6/3.8, these two are 100% plug-and-play fallbacks (`Coder-30B-A3B` for ultra-fast non-thinking multi-turn tool use; `Thinking-2507` for CoT).

### 4.2 Google Gemma 4 (`12B-it`, `26B-A4B-it`, `31B-it`) — Apache-2.0, Ungated, Zero-PLE
* **Major Architectural Win Over `E2B`/`E4B`**: All three large Gemma 4 checkpoints have **`hidden_size_per_layer_input=0` (ZERO Per-Layer Embeddings)**, eliminating the PLE optimizer-OOM trap documented in [`docs/model_survey.md`](../model_survey.md). Their 5:1 sliding-window (`W=1024`) to global attention ratio with `num_global_key_value_heads ∈ {1, 2, 4}` (`global_head_dim=512`) keeps 16K $G=4$ KV caches lean (`2.25 / 2.03 / 8.12 GiB`).
* **Strengths & Tradeoffs**: Exceptional **algorithmic & symbolic math/coding precision** (`31B-it`: **80.0% LCB v6, 2150 Codeforces ELO**; `26B-A4B-it`: **77.1% LCB v6, 1718 CF ELO, 40.3% SciCode**; `12B-it`: **72.0% LCB v6, 1659 CF ELO**), making Gemma 4 arguably the **best pure static deobfuscation family per GB of VRAM**. For multi-turn agentic RE, Gemma 4 lags Qwen3.6/3.8 out-of-the-box (`37–43%` TB 2.1 vs. `51–73%`) and is sensitive to tool-format prompts (`<|call:name{...}<call|>`), so it benefits heavily from GRPO post-training on our exact tool schema.
* **Unsloth/TRL Support**: Official Unsloth BF16/4-bit LoRA & GRPO notebooks exist for `gemma-4-12B-it`, `gemma-4-26B-A4B-it`, and `gemma-4-31B-it`. `gemma-4-26B-A4B-it` is uniquely lightweight (`48.07 GiB` BF16 -> fits **A100-80GB BF16 LoRA GRPO** cleanly, whereas `Qwen3.6-35B-A3B` at `66.97 GiB` BF16 needs G4-96GB or QLoRA!).

### 4.3 NVIDIA Nemotron 30B-A3B Mamba-2 Hybrid MoEs (`Cascade-2` & `3.5-Lightning`)
* **`nvidia/Nemotron-Cascade-2-30B-A3B` (Algorithmic / Symbolic Execution Dark Horse)**: Built on the 31.58B / ~3.5B active Mamba-2 + MoE + Attention backbone (`23` Mamba-2 + `23` MoE + only `6` Full Attention layers -> **microscopic `0.37 GiB` 8K $G=4$ KV+SSM cache!**). Post-trained via cascade domain-wise RL to achieve **IOI 2025 Gold Medal (`439.3`)**, **ICPC World Finals 2025 Gold (`10/12`)**, and **87.2% LiveCodeBench v6** — crushing every other 30B–35B MoE on deep algorithmic reasoning!
  * *Caveats*: Requires `trust_remote_code=True` (`auto_map=True`), `--mamba-ssm-cache-dtype float32`, NVIDIA Open Model License (non-Apache), and weaker out-of-the-box terminal agency (`21.1%` TB 2.0, `50.2%` SWE-bench Verified).
* **`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`**: Upgraded Dec 2026 release under permissive **OpenMDW-1.1** with **`auto_map=False`** (native `transformers`), MTP drafter, and **up to 4× higher agentic throughput** (`85.4%` PinchBench, `51.6%` SWE-bench Verified, `24.6%` TB 2.1). Trained via multi-environment GRPO (`NeMo Gym`) with official Unsloth support. Best used as a **high-speed rollout / subagent contender** when decoding speed dominates CU cost, though behind `Qwen3.6-35B-A3B` on hard coding tasks (`51.6%` vs `70.1%` SWE-bench Verified on NVIDIA's own table).

### 4.4 `zai-org/GLM-4.7-Flash` (31.2B / 3.6B Active, MIT, MLA)
* **Why It Stands Out**: The **only MIT-licensed 30B-class MoE with Multi-Head Latent Attention (MLA)** (`kv_lora_rank=512`, `auto_map=False`, 202K ctx, MTP layer), delivering **59.2% SWE-bench Verified**, **79.5% Tau2-Bench**, and **91.6% AIME 25** with just **`1.65 GiB` KV cache** at 8K $G=4$ (`3.30 GiB` at 16K). Official **Preserved Thinking** mode + clean XML `<tool_call>` + Unsloth fine-tuning support make it a strong, legally unencumbered MIT alternative to Qwen3.6-35B-A3B (though ~14 pts behind Qwen3.6-35B-A3B on SWE-bench Verified and ~16 pts behind on LiveCodeBench v6).

### 4.5 `meta-models/Muse-Glimmer-30B`, `mistralai/Devstral-Small-2-24B`, `openai/gpt-oss-20b`, & `Inkling-2-Mini`
* **`meta-models/Muse-Glimmer-30B`** (Apache-2.0, `29.78B` BF16 = `55.46 GiB`): Meta's Aug 2026 local agent flagship (`28B` text + `2B` Perception Encoder, `39` SWA-2048 + `13` Full-NoPE, only **2 KV heads** -> **`0.71 GiB` 8K $G=4$ KV cache**!). Dominates MCP tool use (**75.5% MCP-Atlas**, **76.0% SWE-bench Verified**, **51.2% SWE-bench Pro**, **94.7% AIME 2026**), and HF validated **TRL AsyncGRPO** on it. **Caveats**: Custom ATEM tool protocol (`<atem:function_calls>`) requires a dedicated `AtemPromptStrategy`, vLLM falls back to slower `--model-impl transformers`, and `Qwen3.8-27B` beats it by +21.3 pts on Terminal-Bench 2.1 (`73.0%` vs `51.7%`).
* **`mistralai/Devstral-Small-2-24B-Instruct-2512`** (Apache-2.0, `24.01B` FP8): Punching way above 24B on repo-level SWE (**68.0% SWE-bench Verified**, native `[TOOL_CALLS]`), with zero thinking token latency. **Three traps**: (1) FP8-only checkpoint (`24.02 GiB`) OOMs L4 (22.5 GiB usable) and lacks native Tensor Cores on A100 (upcasts to `44.72 GiB`); (2) duplicate `consolidated.safetensors` doubles download to `48.04 GiB`; (3) zero `<think>` CoT hurts single-shot static deobfuscation of MBA/CFF assembly. Keep as a **fast non-thinking agentic control** on H100/G4 or A100 QLoRA.
* **`openai/gpt-oss-20b`** (Apache-2.0, `20.91B` / `3.6B` active): **Unique L4 Champion!** Native MXFP4 (`12.82 GiB` on disk) + tiny `0.76 GiB` 8K $G=4$ KV cache + built-in `python` tool execution format + Unsloth QLoRA (~14–16 GiB VRAM) means it is the **only 20B+ MoE that runs BOTH native-precision rollouts AND QLoRA GRPO on a single cheap Colab L4 (24GB, ~2–4.5 CU/hr)!** Caveat: requires implementing `HarmonyPromptStrategy` (`<|channel|>analysis`/`commentary`/`final`), and trails 2026 30B+ rivals on Terminal-Bench 2.1 (`15.2%`) and LCB v6 (`61–64%`).
* **`thinkingmachines/Inkling-2-Mini`** (Apache-2.0*, `26.39B` / `3.4B` active, `5.4B` eff. via 3× loop): Fascinating Nov 2026 architecture (48.2% DeepSWE 1.1, `18.78 GiB` mixed NVFP4/MXFP8), **deferred for v1 GRPO** due to (1) looped weight sharing (3× gradient compounding in LoRA), (2) lack of turnkey Unsloth/TRL GRPO kernels for NVFP4/MXFP8, and (3) documented aggressive refusal behavior on sensitive/security-adjacent prompts (high false-refusal risk on binary obfuscation/RE tasks).

### 4.6 MoE & Large-Dense GRPO/GSPO Engineering Playbook for Concurrent Colab Pro+ GPUs

1. **MoE LoRA Stability Rules (Avoid Expert Collapse & OOMs)**:
   * **Use BF16 Unsloth Split-LoRA + GSPO — NOT 4-bit BitsAndBytes QLoRA on MoEs**: Because `transformers v5` packs MoE experts into 3D `nn.Parameter` tensors (`gate_up_proj`), BitsAndBytes 4-bit QLoRA is unsupported on MoEs (exception: **`openai/gpt-oss-20b`**, whose native MXFP4 weights run ~15 GiB RL on L4 via Unsloth FlexAttn). Run 26B–36B MoE RL strictly in **BF16 Split-LoRA** on **G4-96GB** (or A100-80GB for 26B–30B MoEs), while **dense 12B–32B models** (`gemma-4-12B-it`, `Qwen3-14B`, `Qwen3.8-27B`, `gemma-4-31B-it`) support both 4-bit QLoRA (L4/A100-40GB) and BF16 LoRA (A100-80GB/G4-96GB).
   * **GSPO + Frozen Routers**: Token-level GRPO destabilizes MoEs (~10% expert routing flips/step). Use sequence-level **GSPO** (`importance_sampling_level="sequence"`, tight clip bounds `eps_low=3e-4, eps_high=4e-4`), **freeze MoE routers (`gate`)** with `aux_loss_coef=0`, and attach Split-LoRA (`r=16..32`, `alpha=32..64`) to attention + shared expert (+ routed experts via `grouped_mm`/`unsloth_triton`).
   * **Freeze all Embedding / PLE / Vision Tower weights** (`modules_to_save=[]`) — mandatory on `Qwen4-35B-A3B` (20.5B PLE) and VLM checkpoints (`Qwen3.8-27B`, `gemma-4-31B-it`, `Muse-Glimmer-30B`) to prevent FP32 optimizer-state OOMs.
   * **Learning Rate & Entropy**: Community and Qwen RL recipes show MoE LoRA prefers higher LR (`3e-5` to `5e-5`) than full-parameter dense RL (`1e-6`), with `kl_coef=0.02..0.04` and `temperature=1.0, top_p=0.95` (never greedy `T=0` during rollouts).
2. **Concurrent Colab Pro+ Multi-Instance Topologies**:
   * **Topology A — Cost-Optimal High-Capacity (`1× G4 96GB` or `2× L4 24GB`)**:
     * **Single `G4` (RTX PRO 6000 96GB, ~9–11 CU/hr)**: Enough VRAM to run **decoupled BF16 vLLM rollouts + BF16 Split-LoRA GSPO/GRPO** on `Qwen3.8-27B` (`51.75 GiB`), `Qwen3.6-35B-A3B` (`66.97 GiB`), `gemma-4-31B-it` (`58.25 GiB`), or `gemma-4-26B-A4B-it` (`48.07 GiB`) — **cheaper per hour than A100-80GB/H100 with +16 GB more VRAM!**
     * **2× Concurrent `L4` (~3.5–9.0 CU/hr total)**: Parallel probing/self-play for `google/gemma-4-12B-it` (QLoRA), `NousResearch/NousCoder-14B` (QLoRA), `Qwen/Qwen3-14B` (QLoRA), and `openai/gpt-oss-20b` (native MXFP4 + Unsloth FlexAttn QLoRA) — one L4 serving Red, one serving Blue (or rollout + trainer).
   * **Topology B — High-Throughput Async Self-Play (`1× G4 96GB` Rollout + `1× A100-80GB` or `G4 96GB` Trainer, ~18–22 CU/hr)**:
     * Dedicated vLLM server on GPU-1 (BF16 or FP8 with `--enable-prefix-caching` + MTP speculative decoding for 1.5–2× faster `G=8` multi-turn tool rollouts; keep KV cache BF16 on `G4` `sm_120`) feeding local Docker verifier (`0 CU`), while GPU-2 runs asynchronous TRL/Unsloth LoRA updates and hot-swaps updated LoRA adapters back to vLLM via `--enable-lora`.
   * **Avoid H100 (`~18 CU/hr`) unless FP8 throughput is strictly bottlenecked**: `G4` (96GB Blackwell) offers **more VRAM (96 vs 80 GB)**, **native FP8 + NVFP4**, and **~40–45% lower CU/hr** than Colab H100! *(Note: `"G4"` is now implemented in `GPUTier` inside [`protocol.py`](../../src/obf_re_rl/protocol.py#L30-L40).)*

---

## 5. Top 6 Larger-Model Finalists — Ranked for Static RE vs. Multi-Turn Agentic RE

Because static single-shot deobfuscation and multi-turn tool-augmented agentic RE stress different capabilities (deep symbolic/bitwise CoT fidelity vs. fast low-latency tool loops, `Z3`/`Unicorn` Python scripting, and LLVM pass orchestration), we rank our **Top 6 Finalists** explicitly across **both tracks**:

### 5.1 Dual-Track Finalist Ranking

| Overall Tier | Canonical Live-Verified HF Repo ID | Track A Rank: Pure Static RE / Deobf | Track B Rank: Multi-Turn Agentic RE (`r2`/`Z3`/`Unicorn` + LLVM) | Colab Sweet Spot | Why It Wins for `obf-re-rl` |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **#1 Overall (Dense King)** | **`Qwen/Qwen3.8-27B`** | **#1** *(90.3% LCB v6, 89.2% GPQA)* | **#1** *(73.0% TB 2.1, 61.7% SWE-Pro)* | **G4-96 / A100-80** (BF16 LoRA) · A40 (QLoRA) | Unmatched dual-track ceiling in <30B dense; 48 GDN + 16 Full keeps 16K $G=4$ KV at `4.57 GiB`; `reasoning_effort` + `preserve_thinking` + `qwen3_coder` XML tools; mature Unsloth/TRL GRPO. |
| **#2 Overall (MoE Workhorse)** | **`Qwen/Qwen3.6-35B-A3B`** | **#4** *(80.4% LCB v6, 86.0% GPQA)* | **#2** *(73.4% SWE-V, 51.5% TB 2.0, 88.1% Pinch)* | **G4-96** (BF16 Split-LoRA GSPO) · A80 (BF16/FP8 inf) | **Best throughput-to-intelligence MoE for RL today**: ~3B active = 3–4× faster multi-turn rollouts than 27B–31B dense, `0.86 GiB` 8K KV, zero PLE bloat, proven Unsloth BF16 Split-LoRA GSPO (`~76–84 GiB`). |
| **#3 Overall (Static & Math Sniper)** | **`google/gemma-4-31B-it`** *(or **`gemma-4-26B-A4B-it`** for MoE speed)* | **#2** *(80.0% LCB v6, **2150 CF ELO**)* | **#5** *(66.6% SWE-V, 43.4% TB 2.1; 57.4%/37.2% for 26B-A4B)* | **A100-80 / G4-96** (BF16 LoRA/GSPO) · A40 (31B QLoRA) | Highest competitive-programming ELO (2150) of any open <35B model -> elite static MBA/CFF algebraic simplification & clean C11 generation; Apache-2.0, zero PLE, official Unsloth LoRA. Pair `26B-A4B-it` (`48.1 GiB` BF16) for A100-80GB BF16 Split-LoRA GSPO. |
| **#4 Overall (Symbolic Algorithm MoE)** | **`nvidia/Nemotron-Cascade-2-30B-A3B`** | **#3** *(**87.2% LCB v6, IOI & ICPC'25 Gold**)* | **#6** *(50.2% SWE-V, 21.1% TB 2.0; needs RL for bash)* | **G4-96 / A100-80** (BF16 LoRA GSPO) | **Strongest pure algorithmic MoE on Earth at 3B active**: IOI/ICPC Gold directly maps to tracing perturbed crypto/hash/compression x86-64 loops and synthesizing exact `Z3` constraints, with `0.37 GiB` 8K KV cache! *(Caveat: Mamba-2 kernels + NVIDIA license.)* |
| **#5 Overall (Next-Gen 1M Agentic MoE)** | **`Qwen/Qwen4-35B-A3B`** *(via **`Qwen4-35B-A3B-FP8`**)* | **#5** *(86.9% GPQA, 16.1% FrontierCode 2.0)* | **#2-tie*** *(**61.8% DeepSWE 1.1**, **21.2% TB 4.1**, **51.7% NL2Repo**)* | **G4-96 / H100-80** (FP8 inf only; BF16 RL needs 2×80G/H200) | **Highest raw agentic/terminal ceiling** (nearly 4× `Qwen3.8-27B` on brutal TB 4.1!) and Day-0 HF CyberDefense TRL AsyncGRPO proof. Ranked #5 *operationally* today solely due to 105.8 GiB BF16 PLE footprint + bleeding-edge `qwen4` stack — ideal as an **FP8 Teacher / distillation generator on G4-96GB** until single-GPU PLE-offload RL matures. |
| **#6 Overall (Budget L4 & MIT MoE Tier)** | **`google/gemma-4-12B-it`** *(Dense L4/A40)* + **`zai-org/GLM-4.7-Flash`** *(MIT MLA MoE)* + **`openai/gpt-oss-20b`** *(L4 MXFP4 MoE)* | **#6** (`gemma-4-12B-it`: 72.0% LCB, 1659 CF ELO) | **#4** (`GLM-4.7-Flash`: 59.2% SWE-V, 79.5% Tau2; `gpt-oss-20b`: L4-native `python` tool) | **L4-24GB** (`12B-it` / `gpt-oss-20b` QLoRA) · **G4-96/A80** (`GLM-4.7-Flash` BF16 LoRA) | Covers budget/concurrent L4 scaling and strict MIT requirements: `gemma-4-12B-it` runs BF16 LoRA on A100-40GB & QLoRA on L4; `GLM-4.7-Flash` is the cleanest MIT MLA MoE; `gpt-oss-20b` is the **only 20B+ MoE that trains and serves natively on cheap L4s**. |

*(Honorable Mention — **`meta-models/Muse-Glimmer-30B`**: #3 on pure MCP tool orchestration at 75.5% MCP-Atlas & 76.0% SWE-bench Verified with tiny 0.71 GiB KV cache, held back only by slower `--model-impl transformers` vLLM serving and custom ATEM tool syntax vs. `Qwen3.8-27B`.)*

### 5.2 Recommended Asymmetric Blue ↔ Red Self-Play Pairings
* **Flagship Balanced Pairing (G4-96GB / A100-80GB)**:
  * **Red (Agentic Deobfuscator)**: **`Qwen/Qwen3.8-27B`** (dense symbolic precision + 73.0% Terminal-Bench 2.1 for `r2`/`objdump` + `Z3`/`Unicorn` Python script synthesis) OR **`Qwen/Qwen3.6-35B-A3B`** (when fast $G=8$ multi-turn rollouts dominate CU budget).
  * **Blue (Obfuscator / LLVM Pass Composer)**: **`Qwen/Qwen3.6-35B-A3B`** or **`google/gemma-4-26B-A4B-it`** (fast 3B–3.8B active MoE generation for exploring diverse C obfuscations, MBA identities, and LLVM pass pipelines at high rollout throughput).
* **Budget Concurrent L4 / A100-40GB Probing Pair**:
  * **Red**: **`google/gemma-4-12B-it`** (72.0% LCB v6, QLoRA on L4 / BF16 LoRA on A40) or **`NousResearch/NousCoder-14B`** (67.9% LCB v6, pure `Qwen3ForCausalLM`).
  * **Blue**: **`openai/gpt-oss-20b`** (native MXFP4 on L4, 3.6B active) or **`Qwen/Qwen3-14B`** (zero-friction dual-mode baseline).

---

## 6. Drop-In `protocol.py`-Compliant YAML Config Snippets (Larger & MoE Tier)

Aligned strictly with `HardwareProfile` and `ModelSpec` (`extra="forbid"`) in [`src/obf_re_rl/protocol.py`](../../src/obf_re_rl/protocol.py):

```yaml
hardware_profiles:
  colab_a100_40gb_qlora:
    name: colab_a100_40gb
    gpu_tier: A100
    backend_kind: colab
    vram_gb: 40.0
    supports_bf16: true
    preferred_dtype: bfloat16
    default_quantization: nf4       # Dense QLoRA (12B-32B); set none for 12B-14B BF16
    high_mem: true
    estimated_cu_per_hour: 7.0      # Late-2026 observed ~5.3-7.0 (conservative cap: 12.0)
    max_cu_budget: 60.0
    max_context_tokens: 16384
    recommended_param_range_b: [12.0, 32.0]

  colab_a100_80gb_bf16:
    name: colab_a100_80gb
    gpu_tier: A100_80GB
    backend_kind: colab
    vram_gb: 80.0
    supports_bf16: true
    preferred_dtype: bfloat16
    default_quantization: none      # Full BF16 LoRA/GSPO up to 31B dense & 30B MoE
    high_mem: true
    estimated_cu_per_hour: 9.0      # Late-2026 observed ~6.8-8.9 (conservative cap: 15.0)
    max_cu_budget: 100.0
    max_context_tokens: 16384
    recommended_param_range_b: [20.0, 36.0]

  colab_h100_80gb_fp8:
    name: colab_h100_80gb
    gpu_tier: H100                  # Tip: Add "G4" (RTX PRO 6000 96GB, ~10 CU/hr) to GPUTier!
    backend_kind: colab
    vram_gb: 80.0
    supports_bf16: true
    preferred_dtype: bfloat16
    default_quantization: none
    high_mem: true
    estimated_cu_per_hour: 18.0
    max_cu_budget: 120.0
    max_context_tokens: 32768
    recommended_param_range_b: [24.0, 57.0]

large_probe_candidates:
  - model_id: Qwen/Qwen3.8-27B
    family: qwen3_8
    params_b: 27.78
    architecture: hybrid            # 48 Gated DeltaNet + 16 Full Attention
    dtype: bfloat16
    quantization: none              # Use nf4 on A100-40GB; none on A100-80GB / G4-96GB
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: medium           # Avoid xhigh default overthinking in early RL rollouts
    thinking_budget_tokens: 4096
    prompt_strategy: qwen3
    trust_remote_code: false
    extra_engine_args:
      language_model_only: true
      enable_prefix_caching: true
      reasoning_parser: qwen3
      tool_call_parser: qwen3_coder

  - model_id: Qwen/Qwen3.6-35B-A3B
    family: qwen3_6_moe
    params_b: 35.95
    active_params_b: 3.0
    architecture: moe
    dtype: bfloat16
    quantization: none              # BF16 Unsloth Split-LoRA GSPO on G4-96GB (no BnB 4-bit MoE!)
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: auto
    thinking_budget_tokens: 4096
    prompt_strategy: qwen3
    trust_remote_code: false
    extra_engine_args:
      language_model_only: true
      enable_prefix_caching: true
      reasoning_parser: qwen3
      tool_call_parser: qwen3_coder

  - model_id: google/gemma-4-31B-it
    family: gemma4
    params_b: 31.27
    architecture: dense
    dtype: bfloat16
    quantization: none              # Zero PLE! BF16 LoRA on A100-80GB/G4-96GB; nf4 on A40
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 4096
    prompt_strategy: gemma4
    trust_remote_code: false
    extra_engine_args: {enable_prefix_caching: true}

  - model_id: google/gemma-4-26B-A4B-it
    family: gemma4_moe
    params_b: 25.81
    active_params_b: 3.8
    architecture: moe
    dtype: bfloat16
    quantization: none              # Zero PLE! 48.07 GiB BF16 fits A100-80GB BF16 Split-LoRA GSPO
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 4096
    prompt_strategy: gemma4
    trust_remote_code: false
    extra_engine_args: {enable_prefix_caching: true}

  - model_id: nvidia/Nemotron-Cascade-2-30B-A3B
    family: nemotron_h_moe
    params_b: 31.58
    active_params_b: 3.5
    architecture: moe
    dtype: bfloat16
    quantization: none              # BF16 Split-LoRA GSPO on A100-80GB/G4-96GB
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 4096
    prompt_strategy: qwen3          # Uses <think> + qwen3_coder XML tool_call format
    trust_remote_code: true         # Mandatory: auto_map=True for NemotronHForCausalLM
    extra_engine_args:
      mamba_ssm_cache_dtype: float32
      reasoning_parser: nano_v3
      tool_call_parser: qwen3_coder

  - model_id: zai-org/GLM-4.7-Flash
    family: glm4_moe
    params_b: 31.22
    active_params_b: 3.6
    architecture: moe
    dtype: bfloat16
    quantization: none              # BF16 Split-LoRA GSPO on A100-80GB/G4-96GB
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: high
    thinking_budget_tokens: 4096
    prompt_strategy: glm47
    trust_remote_code: false
    extra_engine_args:
      enable_prefix_caching: true
      reasoning_parser: glm45
      tool_call_parser: glm47

  - model_id: Qwen/Qwen4-35B-A3B-FP8
    family: qwen4_moe
    params_b: 56.82                 # 35B MoE + 20.5B PLE + 2B MTP (FP8 = 56.03 GiB!)
    active_params_b: 3.8
    architecture: moe
    dtype: bfloat16
    quantization: none              # Pre-quantized FP8; requires H100 (sm_90) or G4 (sm_120)!
    max_model_len: 32768
    supports_thinking: true
    thinking_mode: high             # Supported: xhigh, high, low, off
    thinking_budget_tokens: 4096
    prompt_strategy: qwen4
    trust_remote_code: true         # Mandatory for Qwen4 tiktoken tokenizer
    extra_engine_args:
      reasoning_parser: qwen4
      tool_call_parser: qwen4

  - model_id: openai/gpt-oss-20b
    family: gpt_oss_moe
    params_b: 20.91
    active_params_b: 3.6
    architecture: moe
    dtype: bfloat16
    quantization: fp4               # Native MXFP4 (12.82 GiB on disk — fits Colab L4 24GB!)
    max_model_len: 16384
    supports_thinking: true
    thinking_mode: medium           # Harmony effort: low, medium, high
    thinking_budget_tokens: 4096
    prompt_strategy: harmony        # Mandatory Harmony channel format
    trust_remote_code: false
```
