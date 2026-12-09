# RE-Specialized & Agentic-Coding Model Scout (Dec 7, 2026)

Owner: `re-domain-scout`. Scope: which open model (≤ ~32B dense / ~35B MoE) should be the **RL starting point** for `obf-re-rl`, now that the task may grow from single-turn static RE into **multi-turn tool-using RE** (`objdump`/`r2`/Python+Z3+Unicorn/LLVM passes).

**Verification method.** Every repo ID below was hit live on 2026-12-07 with `curl https://huggingface.co/api/models/<id>` (HTTP code, `gated`, license tag, `safetensors.parameters`, `config.architectures`) and enumerated with `…/api/models?author=<org>`. READMEs/configs were fetched raw where a claim depends on them. Paper numbers were taken from the arXiv HTML. Nothing here was run on Colab (0 CU).

> **Empirical Outcome Sync (Dec 8, 2026)**: Live Wave 1+2 Colab Pro+ probing ([`docs/probe_results.md`](../probe_results.md)) empirically validated this audit's #1 recommendation: single-shot decompilers collapsed (`AutoDecompiler-6.7B-e2e`: `7.14%` compile / `SIGSEGV`; `AutoDecompiler-30B-e2e`: 4× vLLM CUDA OOM), while **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** and **`Qwen/Qwen3.6-35B-A3B`** won and now anchor our Dual-Monster campaign in [`docs/roadmap.md`](../roadmap.md).

---

## 0. Executive summary

1. **Do not start the agentic RL from a decompiler specialist.** LLM4Decompile/AutoDecompiler are single-function, fixed-prompt, SFT(+GRPO) models trained on small GCC functions. They have no tool-call training, 8–16K context (6.7B ones), and MHA-32-KV caches. They are the right *baselines* and *warm-start data sources*, not the right *policy init* for a multi-turn tool agent.
2. **New finding the old survey missed: `AutoDecompiler/AutoDecompiler-30B-e2e` exists** (Qwen3-MoE, 30.5B-A3B-class, 128 experts/top-8, 262K ctx, Qwen-Coder tool-capable chat template). It is a Qwen3-Coder-30B-A3B fine-tune, so it is a free **A/B arm** against vanilla Qwen3-Coder-30B-A3B. Caveat: **no license on HF, no model card**, raw trainer checkpoint (contains `rng_state_*.pth`, `zero_to_fp32.py`).
3. **Recommended policy init (primary): `Qwen/Qwen3-Coder-30B-A3B-Instruct`** (Apache-2.0, ungated, 30.53B total / ~3B active, native agentic tool-calling, tiny KV cache: 4 KV heads). **Dense fallback: `Qwen/Qwen3-14B`** (Apache-2.0, 14.77B, thinking toggle, the most boring/best-supported GRPO target; also the base of rStar2 and Nemotron-Cascade-14B).
4. **Strongest dense agentic specialist: `mistralai/Devstral-Small-2507`** (24B BF16 text-only `MistralForCausalLM`, Apache-2.0) – prefer it over `Devstral-Small-2-24B-Instruct-2512` (FP8+BF16 mixed, VLM wrapper, awkward for LoRA/GRPO).
5. **Security-tuned models (Foundation-Sec, WhiteRabbitNeo, antares) are not worth it** for x86-64/C/Z3 work (see §3).
6. **rStar2-Agent has no official HF repo**: `microsoft/rStar2-Agent-14B` returns 401 (does not exist). Only the community/author reproduction `rstar2-reproduce/rStar2-Agent-14B` exists (MIT, math-only). Use its *recipe* (GRPO-RoC), not its weights.
7. The decompiler benchmarks (HumanEval/MBPP-Decompile) are **near-saturated for the best specialists** (AutoDecompiler-E2E-30B: 88.06% avg re-exe on HumanEval) but those are tiny non-obfuscated GCC functions; LLM4Decompile's own README reports >90% drops under flattening-style obfuscation (per project `README`/old survey). That gap is exactly our headroom.

---

## 1. Binary RE / decompilation models

### 1.1 Audited map of `LLM4Binary/*` (live `author=LLM4Binary` listing = 11 repos)

| Repo ID | HTTP | Gated | License | Params / dtype | Arch | **Input it expects** | Last mod |
|---|:-:|:-:|:-:|---|---|---|---|
| `LLM4Binary/llm4decompile-1.3b-v1.5` | 200 | no | MIT | 1.35B BF16 | Llama | **Raw asm (`End`)** | 2024-06 |
| `LLM4Binary/llm4decompile-6.7b-v1.5` | 200 | no | MIT | 6.74B BF16 | Llama (32 KV, MHA) | **Raw asm (`End`)**, `objdump -d` text | 2024-06 |
| `LLM4Binary/llm4decompile-1.3b-v1.6` | 200 | no | MIT | 1.35B BF16 | Llama | Raw asm ("DCBench", Decompile-Bench 10%) | 2025-05 |
| `LLM4Binary/llm4decompile-6.7b-v1.6` | 200 | no | MIT | 6.74B BF16 | Llama | Raw asm (DCBench) | 2025-06 |
| `LLM4Binary/llm4decompile-1.3b-v2` | 200 | no | MIT | 1.35B BF16 | Llama | **Ghidra pseudo-C (`Ref`)** | 2024-06 |
| `LLM4Binary/llm4decompile-6.7b-v2` | 200 | no | MIT | 6.74B BF16 | Llama | **Ghidra pseudo-C (`Ref`)** | 2024-06 |
| `LLM4Binary/llm4decompile-9b-v2` | 200 | no | MIT | 8.83B BF16 | Llama (GQA) | **Ghidra pseudo-C (`Ref`)** | 2024-09 |
| `LLM4Binary/llm4decompile-22b-v2` | 200 | no | MIT | 22.25B BF16 | **`MistralForCausalLM`** | **Ghidra pseudo-C (`Ref`)** | 2024-06 |
| `LLM4Binary/sk2decompile-struct-6.7b` | 200 | no | MIT | 6.74B **FP32** | Llama | IDA/Ghidra pseudo-C, phase 1 (skeleton) | 2026-01 |
| `LLM4Binary/sk2decompile-ident-6.7b` | 200 | no | MIT | 6.74B **FP32** | Llama | pseudo-C + skeleton, phase 2 (identifier naming, RL) | 2026-01 |
| `LLM4Binary/binaryLLM` | 200 | no | MIT | empty repo | – | – | 2024-05 |

Facts and traps:
- **No v2.2 / v3 / 33B / 2026 LLM4Decompile checkpoint exists** on HF. Newest are v1.6 (mid-2025) and SK2Decompile (Jan 2026). There is no "Decompile-Bench model" repo other than the v1.6 DCBench models.
- **End vs Ref**: README prompt for both is the same literal wrapper `"# This is the assembly code:\n" + body + "\n# What is the source code?\n"`; for `End` the body is raw `objdump -d` asm, for `v2`/`Ref` the body is the Ghidra-headless pseudo-C (README builds a `.pseudo` file). Raw completion format, **no chat template, no tool-calling**.
- Context: 4K trained (v1.5/v2). README numbers (HumanEval-Decompile avg re-exe): End-6.7B 45.4%, End-33B 34.0% (bigger was *worse*), Ghidra 20.1%, +Ref-6.7B 52.7%. The v2 22B repo is not the "Ref-33B" row in the table (stale README).
- `sk2decompile-*` are FP32 (~27 GB each); two-model pipeline; pseudo-C input → not usable with our raw-`objdump` verifier without a Ghidra stage.

### 1.2 `AutoDecompiler/*` (live `author=AutoDecompiler` = 6 repos; paper arXiv 2606.16162, v2 Oct 3 2026)

| Repo ID | HTTP | Gated | License tag | Params | Arch | Input | Ctx | Updated |
|---|:-:|:-:|:-:|---|---|---|---|---|
| `AutoDecompiler/AutoDecompiler-1.3B-e2e` | 200 | no | **none** | 1.35B BF16 | Llama | raw asm (IDA) | – | 2026-10-15 |
| `AutoDecompiler/AutoDecompiler-6.7B-e2e` | 200 | no | **none** | 6.74B BF16 (3 shards, 13.5 GB; HF metadata `total=266240` is a bug, `BF16=6740512768` is right) | Llama, **32 KV heads MHA, 32L** | raw asm | **16,384** | 2026-10-15 |
| `AutoDecompiler/AutoDecompiler-30B-e2e` | 200 | no | **none** | ~30.5B BF16 (13 shards ≈ 60 GB) | `Qwen3MoeForCausalLM`, 48L, 128 experts/top-8, **4 KV**, `router_aux_loss_coef=0.0` | raw asm | **262,144** | 2026-10-15 |
| `AutoDecompiler/AutoDecompiler-{1.3B,6.7B,30B}-pscode` | 200 | no | **none** | as above | as above | IDA pseudo-C | – | 2026-06/10 |

- Paper: SFT → GRPO → **multi-turn GRPO** (compile/exec/IO feedback fed back as next-turn text; progress-aware trajectory reward). Base: DeepSeek-Coder (1.3B/6.7B) and **Qwen3-Coder (30B)**. TRL for RL, LLaMA-Factory for SFT. Training set: CID, 10K RL samples, only small functions (≤10 CFG nodes). Code repo `LiuPeiP-CS/AutoDecompilers` is Apache-2.0 (a TRL fork), paper CC-BY-4.0, **but HF weights carry no license** → treat as "research use, license unverified".
- Headline numbers (Table II, HumanEval avg Re-exe): E2E-1.3B 73.2, **E2E-6.7B 79.3, E2E-30B 88.1**, CIM-6.7B 62.1, LLM4Decompile-DCBench-6.7B 39.5, GPT-5.6 60.1, Codex(GPT-5.6) 66.3. MBPP: 6.7B 66.4, 30B 69.5. These are IDA-asm from **GCC O0–O3 non-obfuscated** HumanEval/MBPP functions.
- Gotchas: (a) 6.7B/1.3B chat template is the DeepSeek-Coder `### Instruction/### Response` template whose default system prompt says it *"will refuse … security and privacy issues"*; always pass an explicit system prompt. (b) 6.7B has MHA-32-KV → KV cache = 2·32·32·128·2 B = **0.5 MiB/token** (8K tokens × G=8 ≈ 32 GiB). (c) 30B has 4 KV heads (~96 KiB/token at head_dim 128). (d) Checkpoints are raw trainer dumps (optimizer-free but with rng/zero scripts); download only `*.safetensors`.
- Key point for us: the multi-turn feedback loop is *conceptually the same RL we want* (compile/execute feedback), so the paper is a valuable **recipe reference** (stage-aware diagnostics, progress-aware trajectory reward, `R_exe` ladder −1/−0.6/−0.3/+1), even if we do not use the weights.

### 1.3 Other RE/decompiler checkpoints found (live-verified)

| Repo ID | Verdict |
|---|---|
| `lt-asset/nova-6.7b`, `nova-6.7b-bcr`, `nova-1.3b`, `nova-1.3b-bcr` (BSD-3-Clause-Clear, `NovaForCausalLM`, Sep 2025) | Raw asm, hierarchical attention; needs Nova's custom repo/attention mask → **won't load in vanilla vLLM/Unsloth**. Skip. |
| `ylfeng/ReF-Decompile` (MIT, 6.74B BF16 Llama, Nov 2025); `ylfeng/ReF-Decompile-lora` | Raw asm with **relabeling + function-call (data-section lookup)**; paper 61.43% re-exe. Interesting because it is a *tool-calling* decompiler (read-only data fetch) – mini-precedent for our tool-RE design. 7B-class only. |
| `xwcg/Qwen2.5-decompile-14B-r4` / `-r2` (Apache-2.0, LoRA r32 on Qwen2.5-Coder-14B-Instruct, GGUF Q5_K_M + adapter) | **MSVC x64 → C++ matching decompilation with a repair loop** (trained on wrong-attempt + compiler/byte-diff feedback). Wrong target (MSVC/C++), but a nice existence proof of "14B Qwen + repair-turn SFT". No safetensors weights (GGUF + adapter only). |
| `ASAP-Decompile/asap-9b-v1` (Aug 2026, no license tag) | Anonymous paper, custom `modeling_asap.py` (asm encoder + Q-Former + LLM4Decompile). Not loadable by standard stacks. Skip. |
| `sillykiwi/Qwen2.5-Coder-7B-Instruct-Ghidra-v2`, `Divij/Qwen3.5-4B-SFT-decompiler-O0-full` (Apache-2.0), `kirakira-dev/GhidraQwen3.6-27B-BF16` (no card/weights metadata), `ejschwartz/ghidra-O{0,2}-qwen2.5-coder-3b-…-idioms-functions` | Individual hobby/academic fine-tunes, pseudo-C or O0-only, tiny download counts. Not credible starting points. |
| *Deobfuscation specifically* | Live HF search for `deobfuscat*`, `ghidra`, `decompil*` returns only (i) Korean text-spelling deobfuscators, (ii) JS/py source deobfuscators, (iii) `Deobfuscation/LLM4Decompile-SFT-Deobfuscate-v0.1.1-test-*` (≈40 downloads, fine-tuned test runs of llm4decompile-1.3b). **No credible open binary-deobfuscation model exists** – confirms headroom and that we must train it. Related papers (not models): arXiv 2604.08083 "Can LLMs Deobfuscate Binary Code?", 2608.11469 (contamination-free RE benchmark), 2606.06838 (LLM-agent RE with quantitative validation), Quesma **BinaryAudit** (Ghidra+agents backdoor finding). |

---

## 2. Cybersecurity-specialized models – honest evaluation

| Repo ID | HTTP | Gated | License | Params | Base / Arch | Notes |
|---|:-:|:-:|:-:|---|---|---|
| `fdtn-ai/Foundation-Sec-8B-Reasoning` | 200 | no | `other` (see NOTICE.md) | 8.03B BF16 | **Llama-3.1-8B** `LlamaForCausalLM`, 32K ctx | Jan 2026. Trained on security *text* (CVE/CWE/ATT&CK/threat reports), SFT+RL for security Q&A. Model card lists "generate malware or other malicious code" as out-of-scope. |
| `fdtn-ai/Foundation-Sec-1.1-8B-Instruct`, `Foundation-Sec-8B-Instruct` | 200 | no | `other` | 8.03B | Llama-3.1-8B | Same family. |
| `fdtn-ai/antares-1b`, `antares-350m` | 200 | **gated (`auto`)** | Apache-2.0 | 1.84B / 0.35B | `GraniteMoeHybridForCausalLM` | README returns "restricted"; purpose unverifiable → ignore. |
| `WhiteRabbitNeo/WhiteRabbitNeo-33B-v1.5` (Feb 2024), `…-2.5-Qwen-2.5-Coder-7B` (Oct 2024, Apache-2.0, 7.6B) | 200 | no | `other` / Apache | 33.3B F16 / 7.6B | Llama(DeepSeek-coder 33B) / Qwen2.5-Coder | Stale (≥ 2 years), uncensored-offensive chat tuning, no asm/RE objective. |

**Verdict: weak fit.** (1) Their domain data is *natural-language security knowledge*, not x86-64 → C semantics, SMT, or tool-use; I found **no published asm/decompilation/RE benchmark** for any of them. (2) The base is Llama-3.1-8B (code ability well below Qwen3/Qwen2.5-Coder at the same size) with a restrictive custom license. (3) A reasoning-style security RL does not transfer to verifying `objdump` semantics; our reward is a differential test, not security trivia. (4) Possible narrow value: as *Blue-side prompt/knowledge* (e.g., naming obfuscation techniques) – replaceable by a system prompt on a stronger coder. **Exclude from the probe matrix** (at most one 8B sanity row if budget allows).

---

## 3. Agentic-coding / tool-calling candidates (all live-verified)

| Repo ID | HTTP | Gated | License | Params / dtype | Arch | Key facts | RL-start suitability |
|---|:-:|:-:|:-:|---|---|---|---|
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | 200 | no | Apache-2.0 | 30.53B BF16 | `Qwen3MoeForCausalLM`, 48L, 128 experts/top-8, 4 KV | Non-thinking; trained for agentic coding/tool use; 1.8M dl/mo; Unsloth+vLLM+SGLang supported; Unsloth docs: Qwen3-30B-A3B 16-bit LoRA ≈ 63 GB | **A (primary)** – MoE-RL caveats owned by `moe-rl-economist` |
| `Qwen/Qwen3-Coder-Next` | 200 | no | Apache-2.0 | 79.67B BF16 | `Qwen3NextForCausalLM` | 80B-A3B hybrid; too large for single-GPU RL | C (teacher/eval only) |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct` | 200 | no | Apache-2.0 | 480B | Qwen3Moe | far too large | – |
| `Qwen/Qwen3-14B` | 200 | no | Apache-2.0 | 14.77B BF16 | `Qwen3ForCausalLM` dense | `/think` toggle, Hermes-style tools; base of rStar2/Cascade-14B | **A (dense fallback)** |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` / `-Thinking-2507` | 200 | no | Apache-2.0 | 30.53B | Qwen3Moe | General (non-Coder) siblings; Thinking variant for long reasoning | B |
| `Qwen/Qwen3.5-27B`, `Qwen3.6-27B`, `Qwen3.8-27B` | 200 | no | Apache-2.0 | 27.78B BF16 | `Qwen3_5ForConditionalGeneration` (VLM wrapper; hybrid Gated-DeltaNet : attention 3:1) | Newest dense line (Nov 2026); Unsloth has `qwen3_5` guides (first run compiles DeltaNet kernels) | B+ (high ceiling, higher infra risk) |
| `Qwen/Qwen3.5-35B-A3B`, `Qwen3.6-35B-A3B` | 200 | no | Apache-2.0 | 35.95B BF16 | `Qwen3_5MoeForConditionalGeneration` | Unsloth: bf16 LoRA ≈ 74 GB; "MoE QLoRA not recommended" | B (A100-80 only) |
| `Qwen/Qwen3.5-9B` | 200 | no | Apache-2.0 | 9.65B | `Qwen3_5ForConditionalGeneration` | Best small new Qwen | B+ (small tier) |
| `mistralai/Devstral-Small-2507` | 200 | no | Apache-2.0 | 23.57B BF16 | `MistralForCausalLM` (text-only) | Agentic SWE (OpenHands/SWE-agent style); vLLM `--tool-call-parser mistral` | **A− (best dense agentic; 24B ⇒ 80 GB or QLoRA)** |
| `mistralai/Devstral-Small-2505` | 200 | no | Apache-2.0 | 23.57B BF16 | `MistralForCausalLM` | Superseded by 2507 | C |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | 200 | no | Apache-2.0 | 24.0B **BF16+F8_E4M3** | `Mistral3ForConditionalGeneration` (VLM, 256K ctx) | Card: **SWE-bench Verified 68.0%, Multilingual 55.7%, Terminal-Bench-2 22.5%**; base `Mistral-Small-3.1-24B-Base-2503`; needs `mistral_common≥1.8.6`, `MistralCommonBackend` tokenizer | B (FP8 + VLM wrapper hurts LoRA/GRPO) |
| `mistralai/Devstral-2-123B-Instruct-2512` | 200 | no | `other` (modified MIT-style) | 125B | `Ministral3` | 72.2% SWE-V; too large | – |
| `mistralai/Devstral-Small-2501` | **401** | – | – | – | – | **Does not exist** (trap) | – |
| `microsoft/rStar2-Agent-14B` | **401** | – | – | – | – | **Does not exist** (trap) | – |
| `rstar2-reproduce/rStar2-Agent-14B` | 200 | no | MIT | 14.77B BF16 | `Qwen3ForCausalLM` | Card: "a **reproduced version**" of rStar2-Agent; **math** reasoning + Python tool; GRPO-RoC; 65 dl; SGLang `--tool-call-parser qwen25` | B− (recipe > weights; math-tuned, tiny community) |
| `agentica-org/DeepCoder-14B-Preview` | 200 | no | MIT | 14.77B **FP32** (~59 GB) | Qwen2 (R1-Distill-Qwen-14B) | Pure RL code-contest model, **no tool use** | C (FP32 download, saturated on LiveCodeBench-style) |
| `agentica-org/DeepSWE-Preview` | 200 | no | MIT | 32.76B **FP32** (~131 GB) | `Qwen3ForCausalLM` (Qwen3-32B) | RL on SWE (R2E-Gym, rLLM/verl); 32B dense; 40K ctx | C (size/disk; great reference recipe) |
| `agentica-org/DeepSWE-Verifier` | 200 | no | `other` | metadata empty | – | Verifier head/model repo | – |
| `OpenHands/openhands-lm-32b-v0.1` (+`-ep3`, `-7b-v0.1`); old `all-hands/*` ids → **HTTP 307** (moved) | 200 | no | MIT | 32.76B / 7.6B BF16 | Qwen2 (Qwen2.5-Coder-32B-Instruct) | Apr 2025, 37.2% SWE-V; stale | C |
| `SWE-bench/SWE-agent-LM-32B` / `-7B` | 200 | no | Apache-2.0 | 32.76B / 7.6B BF16 | Qwen2 (Qwen2.5-Coder) | SWE-smith SFT on 5K trajectories; stale but clean | C (7B useful as small SFT baseline) |
| `moonshotai/Kimi-Dev-72B` | 200 | no | MIT | 72.7B | Qwen2 | Too large | – |
| `ByteDance-Seed/Seed-Coder-8B-Reasoning` / `-Instruct` | 200 | no | MIT | 8.25B (**F32** / BF16) | `LlamaForCausalLM` | Strong 8B coder; no native tool/agent training | B− |
| `nvidia/Nemotron-Cascade-14B-Thinking` | 200 | no | `other` (NVIDIA) | 14.77B BF16 | `Qwen3ForCausalLM` (from Qwen3-14B-Base) | Dec 2025, Cascade-RL already saturated for code/math; NVIDIA license | B− (less malleable) |
| `nvidia/Nemotron-Cascade-2-30B-A3B` | 200 | no | `other` | 31.6B | `NemotronHForCausalLM` (Mamba hybrid MoE) | Jul 2026; non-standard arch for Unsloth/PEFT | C |
| `nvidia/AceReason-Nemotron-14B`, `-1.1-7B` | 200 | no | `other` | 14.77B / 7.6B | Qwen2 (R1-distill base) | Math/code RL, saturated | C |
| `open-r1/OlympicCoder-32B` / `-7B` | 200 | no | Apache-2.0 | 32.76B / 7.6B | Qwen2 | Competitive programming CoT; no tools | C |
| `NovaSky-AI/Sky-T1-32B-Preview` | 200 | no | Apache-2.0 | 32.76B F16 | Qwen2 | Jan 2025, stale | C |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | 200 | no | MIT | 8.19B BF16 | `Qwen3ForCausalLM` | Strong 8B reasoner distill; long CoT, weak native tool format | B (small reasoning probe) |
| `google/gemma-4-12B-it` / `gemma-4-26B-A4B-it` | 200 | no | Apache-2.0 | 11.96B / 25.81B BF16 | `Gemma4UnifiedForConditionalGeneration` / `Gemma4ForConditionalGeneration` (MoE-4B active) | VLM wrappers; probe candidates only | B |
| `openai/gpt-oss-20b` | 200 | no | Apache-2.0 | 20.9B (BF16+U8 MXFP4) | `GptOssForCausalLM` | MoE; harmony format; 5.5M dl | B (probe) |

### Evaluation against our needs
Criteria: (i) multi-turn Python/bash tool-calling and structured reasoning, (ii) not already saturated by someone else's RL (room for our reward to teach something), (iii) standard HF/vLLM/PEFT/Unsloth path, (iv) permissive license, (v) small enough KV/optimizer footprint on L4/A100.

- **Qwen3-Coder-30B-A3B-Instruct**: only candidate that is simultaneously *agent-native* (trained with long-horizon tool use), *Apache*, *cheap per token* (3B active), and *KV-light* (4 KV heads). Non-thinking by default → shorter trajectories, which matters for multi-turn token budgets. Risk: MoE RL (router stability, LoRA on experts, rollout↔trainer logprob mismatch) – defer to `large_scale_rl_economics.md`.
- **Qwen3-14B**: least risky; dense, thinking/non-thinking, widely RL'd (rStar2, Cascade bases); fits A100-40GB with LoRA; weaker native agentic behavior than Coder-30B.
- **Devstral-Small-2507**: highest dense agentic quality at 24B, but 24B BF16 LoRA ≈ 48 GB weights ⇒ A100-80GB (or 4-bit QLoRA on 40GB); Mistral tool format; Small-2 (2512) is better on paper (68.0% SWE-V) but FP8/VLM packaging.
- **rStar2/DeepCoder/DeepSWE/AceReason/Cascade/OlympicCoder**: *recipes are valuable, weights are not.* They were RL-ed on math/contest/SWE reward and are either saturated on their own benchmarks, not tool-using (DeepCoder/OlympicCoder/AceReason), shipped FP32 (DeepCoder 59 GB, DeepSWE 131 GB), or carry custom licenses (NVIDIA "other").
- **Qwen3.5/3.6/3.8 hybrid line**: newest and best raw capability in the 9B/27B range; but multimodal wrappers (`Qwen3_5ForConditionalGeneration`), Gated-DeltaNet kernels (first-run compile), larger infra surface for GRPO. Worth one probe row (`Qwen3.5-9B` small tier, `Qwen3.6-27B` large tier), not the default.

---

## 4. Head-to-head verdict

| Option | Start point | Pros | Cons | Verdict |
|---|---|---|---|---|
| **A. Domain decompiler** | `AutoDecompiler-6.7B-e2e` / `llm4decompile-22b-v2` | Already speaks asm→C; 79% (6.7B) / 88% (30B) HumanEval re-exe | Single-turn fixed prompt; no tool tokens; 16K ctx; MHA-32-KV (0.5 MiB/tok); DeepSeek template refuses "security" by default; **no license**; benchmarks are saturated/unobfuscated; 22B-v2 is `Ref` (pseudo-C), not raw asm; learned format may fight tool-calling | **Baseline + data source, not policy init.** |
| **B. General coder/reasoner** | `Qwen3-Coder-30B-A3B-Instruct` (MoE) / `Qwen3-14B` (dense) | Native tool-calling & Python/bash agent behavior; Apache; best infra support; small KV; headroom (no RE specialization to unlearn) | Must learn asm semantics from our reward (cold start); MoE RL risk | **Winner.** |
| **C. Agentic RL specialist** | `Devstral-Small-2507` / rStar2 / DeepCoder | Best SWE-style tool loops (Devstral) | 24B memory cost; rStar2 repro is math-only, DeepCoder/DeepSWE FP32 & not RE; saturated reward shapes | **Devstral-2507 as the one dense ablation**; others recipe-only. |

**Recommended plan (probe → RL), in priority order**
1. **Policy init:** `Qwen/Qwen3-Coder-30B-A3B-Instruct`; **dense fallback `Qwen/Qwen3-14B`** if the MoE LoRA-GRPO pipeline is not stable.
2. **A/B arm:** `AutoDecompiler/AutoDecompiler-30B-e2e` (same architecture, domain-specialized). If its tool-calling template still works and static re-exe on our held-out C corpus beats vanilla Coder-30B by a clear margin, use it as the init for the *static* lane; otherwise drop it. (License must be clarified before any redistribution of derived weights.)
3. **Baselines for the Red static lane:** `AutoDecompiler-6.7B-e2e` (strongest), `LLM4Binary/llm4decompile-6.7b-v1.6` (MIT, raw asm), `…-1.3b-v1.6` (T4 smoke).
4. **One dense agentic ablation:** `mistralai/Devstral-Small-2507` (BF16 text-only).
5. **Small-tier probes:** `Qwen/Qwen3.5-9B`, `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`.
6. **Recipe borrowing (no weights):** AutoDecompiler multi-turn GRPO (stage-aware diagnostics, progress-aware trajectory reward), rStar2 GRPO-RoC (resample-on-correct to drop tool-error-laden positive trajectories), DeepSWE/rLLM (verl multi-turn SWE RL), ReF-Decompile (function-call lookup of data sections).
7. **Skip:** Foundation-Sec/antares/WhiteRabbitNeo, Nova/ASAP (custom code), sk2decompile (FP32 pseudo-C two-stage), Devstral-2-123B / Kimi-Dev-72B / DeepSWE FP32 on Colab.

### Suggested probe prompts/format notes for the cloud scripts
- Raw-asm LLM4Decompile: raw completion string `# This is the assembly code:\n{objdump -d text}\n# What is the source code?\n` (no chat template).
- AutoDecompiler 6.7B/1.3B: DeepSeek chat template + **explicit system prompt**; 30B: Qwen chat template with `tools=`.
- Devstral-2507/Small-2: `--tool-call-parser mistral`; Small-2 additionally needs `mistral_common>=1.8.6`.
- Qwen3-Coder: use Qwen's native tool-call parser in vLLM (`qwen3_coder`; **verify the parser name against the pinned vLLM version**).
- Always download only `*.safetensors` + tokenizer/config (AutoDecompiler repos ship `rng_state_*.pth`/`zero_to_fp32.py`; DeepSWE/DeepCoder are FP32 → pass `torch_dtype=bfloat16` and expect 2× disk).

### Open items / not verified
- AutoDecompiler's exact prompt (the paper says "CIW format" from CIM; the HF repos have no card) – confirm by reading `AutoDecompilers/train_examples` before probing.
- No head-to-head of Qwen3-Coder-30B-A3B vs `AutoDecompiler-30B-e2e` on *obfuscated* binaries exists in the literature; that is the first probe to run.
- SWE-bench numbers for Devstral-Small-2507/2505 were not re-verified (only the Small-2 card numbers above were read live).
