# Large-Scale RL & Colab Pro+ Compute Economics (`obf-re-rl`)

> **Author**: Large-Scale RL & Colab Compute Economics Researcher (`@moe-rl-economist`)  
> **Target Repository**: `JDK8u341/obf-re-rl`  
> **Audit Date**: December 7, 2026 (Live-verified against `google-colab-cli==0.8.1` local source, Hugging Face Hub API + `config.json`, NVIDIA datasheets, Unsloth/TRL/vLLM/verl late-2026 docs, and Colab Pro+ telemetry)  
> **Budget Scope**: **2,500 Colab Pro+ Compute Units (CU)** · Concurrent multi-GPU instances enabled · Model scale expanded to **12B–35B+ Dense & Sparse MoE** · **Multi-Turn Agentic Tool-Use RE** (`objdump` / `radare2` / `Z3` / `Unicorn` Red + LLVM Pass / C Blue)
>
> **Implementation & Live-Rate Sync Note (Dec 8, 2026)**: (1) All CU/hr burn rates and the `2,500.00 CU` starting balance are **account- and date-specific point-in-time observations**, **NOT Google Colab SLA guarantees**; (2) live Dec 8 observed rates were `G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr` (`53.97 CU` spent across Wave 1+2, **`2,446.03 CU` settled remaining** in [`docs/evidence/cu_ledger.json`](../evidence/cu_ledger.json)); (3) `"G4"` tier, 512-token chunked masked `lm_head`, GSPO/SAPO/Seq-CISPO, `adamw_8bit`, and persistent single-`G4` session reuse have since been implemented; and (4) the pre-Wave-1 §5.2 `2,500 CU` portfolio (incl. 8B–14B distillation) is superseded by the live Dual-Monster allocation in [`docs/roadmap.md`](../roadmap.md).

---

## 1. Executive Summary & Strategic Verdicts

Expanding `obf-re-rl` from single-turn 4B–8B static deobfuscation to **12B–35B+ Dense / Sparse MoE** and **Multi-Turn Agentic Tool-Use RL** changes our compute economics in four decisive ways discovered during this live Dec 2026 audit:

1. **Colab Pro+ `G4` (NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB GDDR7) is the Unrivaled Large-Model & MoE Workhorse**:
   - Added to Colab in March 2026 and made **Pro+ exclusive in August 2026**, `G4` is natively supported in our installed `google-colab-cli==0.8.1` (`Accelerator.G4`), delivers **96 GB ECC GDDR7 (~95.5 GiB usable) + ~176 GB DDR5 host RAM**, **1,597 GB/s** memory bandwidth, **~500–504 TFLOPS dense BF16** (1.6× A100), and native FP8/FP4 Tensor Cores — at **~8.9–11.5 CU/hr** (roughly **half the cost of H100's ~18–22 CU/hr**, with **+16 GB more VRAM** than both A100-80GB and H100-80GB, and **zero 40GB/80GB lottery**).
   - **Codebase Gap Caught**: `VALID_COLAB_GPU_FLAGS` in [`src/obf_re_rl/cloud/colab_backend.py`](../../src/obf_re_rl/cloud/colab_backend.py) (L56) already includes `"G4"`, but `GPUTier` in [`src/obf_re_rl/protocol.py`](../../src/obf_re_rl/protocol.py) (L30–39) and `GPU_TIER_TO_CLI_FLAG` in `colab_backend.py` (L58–64) **omit `"G4"`** — a 2-line patch unlocks 96 GB Blackwell sessions immediately.
2. **MoE RL Feasibility Verdict — BF16 LoRA on G4/A100-80GB + GSPO is Mandatory (4-Bit MoE QLoRA is Broken Except `gpt-oss-20b`)**:
   - **No 4-bit BnB QLoRA on standard MoEs**: Because `transformers v5` packs MoE experts into 3D `nn.Parameter` tensors (`gate_up_proj`), BitsAndBytes 4-bit QLoRA is **explicitly unsupported / not recommended** by Unsloth for `Qwen3-30B-A3B`, `Qwen3.5/3.6-35B-A3B`, and `gemma-4-26B-A4B-it`. **Only `openai/gpt-oss-20b`** (shipping **12.81 GiB** native MXFP4 weights + Unsloth Flex Attention) supports 4-bit MoE RL on L4/T4 (`~15 GiB`).
   - **Vanilla PEFT OOMs MoE; Unsloth Split-LoRA + `G4` Solves It**: Standard PEFT materializes `delta = B @ A.T` across all $E$ experts (+56–66 GiB instant OOM). Unsloth's 2026 **Split-LoRA** + `torch._grouped_mm` / `unsloth_triton` kernels fit `Qwen3-30B-A3B` BF16 LoRA in **~63 GiB** (`r=16`, or 80.9–85.5 GiB at `r=64`, 8K–16K ctx) and `Qwen3.5/3.6-35B-A3B` in **~74–82 GiB** — **tight/OOM on A100-80GB at 16K multi-turn context, comfortable on G4 (96 GB)**.
   - **Vanilla Token-Level GRPO Collapses on MoE — Switch to GSPO**: On `Qwen3-30B-A3B`, ~10% of routed experts flip after a single gradient step, making token-level importance ratios explode. **GSPO** (Qwen, arXiv:2507.18071; `importance_sampling_level="sequence"`) with **frozen routers**, **`aux_loss_coef=0`**, and **tight sequence clip bounds (`eps_low=3e-4, eps_high=4e-4` — 2 orders of magnitude smaller than GRPO's `0.2`)** resolves MoE collapse cleanly.
   - **Hidden 32 GiB Logit OOM Bomb Caught in `grpo_step.py:351`**: Materializing `outputs.logits[:, :-1, :].float()` + `log_softmax` at 16K context on `Qwen3.5` (248K vocab) or `Gemma 4` (262K vocab) spikes **30.3–32.0 GiB** for a single sample! Projecting `lm_head` only on unmasked assistant tokens (`action_mask == 1`) in 512-token chunks slashes this to **< 1.2 GiB**.
   - **Watch Out for `Qwen/Qwen4-35B-A3B` (Dec 4, 2026)**: Live HF API verification shows **56.82B total params (105.84 GiB BF16)** due to a 20B layer-2 n-gram engram lookup table + 2B MTP head — exceeds 96 GB G4 VRAM unless CPU-offloaded; treat as an inference-only teacher/probe, not Day-1 single-GPU RL.
3. **Asymmetric Portfolio Allocation Beats Pure Single-Size Training**:
   - Allocate **2,500 CU** as a portfolio: **(1)** Deterministic/Parameterized **LLVM Pass Pipeline Blue (0 CU)** for Levels 1–4 before introducing a Neural Blue at Level 5; **(2)** **Teacher-to-Student RFT/OPD** using a 27B–35B-A3B MoE teacher on G4 (~85 CU) to warm-start a **Compact 8B–14B Dense Red Agent** (600 CU RL + 700 CU co-evolution) that exports as a **5–9 GB Q4_K_M GGUF** for local 8–16 GB GPUs; **(3)** a **550 CU Flagship 30B–35B-A3B MoE GSPO ceiling run** on G4; plus **150 CU eval** and **400 CU surge reserve**.
4. **Fast 4-Way Concurrent Probing Plan (`~8.8 CU` Empirical / `~12.8 CU` Conservative, Strictly `< 15 CU`, `32–35 min` Wall-Clock)**:
   - Launch `1×T4 + 2×L4 + 1×G4` simultaneously (with isolated `--config` files and automatic `G4 → A100 --high-mem` fallback) to benchmark **13 models** across Small (4B / MXFP4-20B), Medium Dense (7B–14B + `AutoDecompiler` baseline), and Large/MoE (24B–35B-A3B) on **BOTH Static RE and Multi-Turn Tool-Assisted RE**, plus **3 real 1-step RL memory/gradient smoke checks** — all in **~35 minutes wall-clock**.

---

## 2. Colab Pro+ 2026 GPU Tiers, CU/hr Rates & Concurrency

### 2.1 Live Audit of Installed `google-colab-cli==0.8.1`

Direct read-only inspection of `~/.local/share/uv/tools/google-colab-cli/lib/python3.12/site-packages/colab_cli/` confirms the exact CLI accelerator contract:

- **Exact `Accelerator` Enum (`colab_cli/client.py:67–76`)**: `NONE`, `G4`, `T4`, `L4`, `A100`, `H100`, `V5E1`, `V6E1`.
- **Accepted `--gpu` Flags (`colab_cli/commands/session.py:45–52`)**: `T4`, `L4`, `G4`, `H100`, `A100` (case-insensitive; unknown values now fail fast with `typer.BadParameter` in v0.8+, fixing pre-0.8 silent fallback to A100).
- **Single-Shape Accelerators (`colab_cli/client.py:97–114`)**: `HIGH_MEM_ONLY_ACCELERATORS = {L4, V5E1, V6E1}` — `--high-mem` is ignored for `L4` (always ships with its single ~53 GB RAM shape), whereas `T4`, `A100`, `G4`, and `H100` pass `Shape.HIGH_RAM` when `--high-mem` is set.
- **Account Billing Telemetry (`colab_cli/consumption.py:21–49`)**: `colab usage` queries `GET /tun/m/ccu-info` at **0 CU** and prints `Current balance`, **aggregate** `Usage rate: X.XX/hr` (summed across *all* active VMs), and `Active assignments: N`.
- **Codebase Integration Gap**:
  - [`src/obf_re_rl/cloud/colab_backend.py:56`](../../src/obf_re_rl/cloud/colab_backend.py) already puts `"G4"` in `VALID_COLAB_GPU_FLAGS`, **but**:
    - [`src/obf_re_rl/protocol.py:30–39`](../../src/obf_re_rl/protocol.py) (`GPUTier`) omits `"G4"`.
    - [`src/obf_re_rl/cloud/colab_backend.py:58–64`](../../src/obf_re_rl/cloud/colab_backend.py) (`GPU_TIER_TO_CLI_FLAG`) omits `"G4": "G4"`.
  - Adding `"G4"` to both registries (and `HardwareProfile` config `configs/default_g4.yaml`) is a trivial, zero-risk prerequisite before probing `G4`.

### 2.2 Complete Late-2026 Colab Pro+ Hardware & CU Economics Table

Google does not publish an official CU/hr rate table, and Colab rates fluctuate dynamically with regional demand — notably surging **~25–31%** starting Oct 29–Nov 24, 2026 (documented across Colab's issue tracker and Dec 2026 benchmarks). We therefore track **three** rate regimes: **Mid-2026 measured (Jul 2026)**, **Late-2026 surged (Oct–Nov 2026)**, and our **Conservative Planning Cap** used for budget guardrails. *(Non-SLA Observation Disclaimer: All historical estimates below and the Dec 8, 2026 live observed rates [`G4: 12.35`, `A100-80GB: 13.10`, `L4: 2.73`, `T4: 1.32 CU/hr` in [`docs/evidence/cu_ledger.json`](../evidence/cu_ledger.json)] are account- and date-specific point-in-time observations, NOT Google Colab SLA guarantees.)*

| Colab Tier (`--gpu`) | Assigned GPU Hardware | Arch (`sm_XX`) | Usable VRAM / Host RAM | Mem Bandwidth | Dense BF16 TFLOPS *(FP8 / FP4)* | Plan Gate (Aug 2026+) | Measured CU/hr (Jul 2026) | Surged CU/hr (Oct–Nov 2026) | Conservative Budget Rate | Hours per 2,500 CU *(Surged → Cons.)* | Bandwidth per CU/hr *(Surged)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T4`** | NVIDIA Tesla T4 | Turing (`sm_75`) | **15.0 GiB** (16 GB) / 12–51 GB | 300 GB/s (GDDR6) | 65 *(FP16 only; **NO BF16/FA2**)* | Free / Pro / Pro+ | 1.07–1.27 | ~1.25–1.50 | **1.90 CU/hr** | 1,667–2,000 h *(1,316 h)* | 200–240 |
| **`L4`** | NVIDIA L4 | Ada (`sm_89`) | **22.5 GiB** (24 GB) / ~53 GB | 300 GB/s (GDDR6) | 121 *(242 FP8)* | Pro / Pro+ | 1.54–1.71 | **1.70–1.94** | **4.50 CU/hr** | 1,289–1,471 h *(556 h)* | 155–176 |
| **`A100`** *(Std)* | NVIDIA A100-SXM4-40GB | Ampere (`sm_80`) | **39.5 GiB** (40 GB) / ~83 GB | 1,555 GB/s (HBM2) | 312 *(no native FP8)* | Pro / Pro+ | 5.30–5.40 | **~7.00** | **12.00 CU/hr** | ~357 h *(208 h)* | **222** |
| **`A100 --high-mem`** | NVIDIA A100-SXM4-80GB* | Ampere (`sm_80`) | **79.2 GiB** (80 GB) / ~167 GB | 1,935–2,039 GB/s (HBM2e) | 312 *(no native FP8)* | Pro / Pro+ | 6.77–7.52 | **8.88–9.50** | **15.00 CU/hr** | 263–282 h *(167 h)* | **213–218** |
| **`G4`** ★ | **NVIDIA RTX PRO 6000 Blackwell Server Ed.** | Blackwell (`sm_120`) | **95.5 GiB** (96 GB ECC) / **~176 GB DDR5** | **1,597 GB/s** (GDDR7, 512-bit) | **~500–504** *(1,000 FP8 / 2,000 FP4)* | **Pro+ Only** | 8.71–8.90 | **10.0–11.5** | **12.00 CU/hr** | 217–250 h *(208 h)* | **139–160** *(+1.6× BF16, +FP8/FP4!)* |
| **`H100`** | NVIDIA H100 80GB HBM3 | Hopper (`sm_90`) | **79.2 GiB** (80 GB) / ~167 GB | **3,350 GB/s** (HBM3) | **~989** *(1,979 FP8)* | **Pro+ Only** | 18.05 | **~20.0–23.0** *(est.)* | **24.00 CU/hr** | 109–125 h *(104 h)* | 146–168 |
| *`V5E1` / `V6E1`* | *Cloud TPU v5e-1 / v6e-1* | *XLA TPU* | *16 / 32 GB HBM* | *—* | *—* | *Free / Pro+* | *2.92 / 4.08* | *—* | *N/A* | *Out of scope (non-CUDA)* | *—* |

*\*Dollar benchmark: Colab Pro+ provides 600 CU/mo for \$49.99 (~\$0.083/CU); Pay-As-You-Go is \$9.99/100 CU (~\$0.10/CU). Thus 1 hr on `G4` at 10.5 CU/hr costs **~\$0.87–\$1.05/hr** — cheaper than commercial RTX PRO 6000 / H100 cloud rentals (\$1.50–\$3.10/hr)! Remember CU batches **expire 90 days** after grant/purchase.*

### 2.3 Critical Colab Pro+ Provisioning, Scarcity & Concurrency Realities

1. **A100 40GB vs. 80GB Allocation Lottery (`google-colab-cli#47`, Nov 2026)**:
   - Even with `colab new --gpu A100 --high-mem`, Colab's assignment API selects the physical machine shape dynamically; users report occasionally receiving a 40 GB A100 instead of 80 GB, or hitting `ReadTimeout` after 3 retries (~9.5 min) during peak demand.
   - **Operational Rule**: Every automated worker script MUST probe `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` within 5 seconds of allocation. If a job strictly requires ≥ 78 GiB VRAM and receives A100-40GB, immediately `colab stop` and fall back or quantize. **By contrast, `--gpu G4` deterministically assigns 96 GB GDDR7 ECC (~98 GB decimal) + 176 GB DDR5 host RAM.**
2. **Pro+ Tier Scarcity Ranking (Empirical Allocation Reliability)**:
   - `T4` & `L4`: Near-100% first-attempt allocation.
   - `G4` & `A100`: High availability on Pro+, occasional HTTP 503 (`Service Unavailable`) or HTTP 412 (`TooManyAssignmentsError`) during US weekday peaks — retry with exponential backoff or spill over `G4 ↔ A100 --high-mem`.
   - `H100`: Severe scarcity in late 2026 (frequent multi-retry allocation failures), ~2× CU/hr of `G4`, and **less VRAM (80 GB vs 96 GB)**. **Verdict: Never schedule H100 as primary on Colab; use `G4` for all ≥ 24B Dense / MoE workloads.**
3. **Blackwell `sm_120` Software Hygiene on `G4`**:
   - `RTX PRO 6000 Blackwell` is **`sm_120`** (GB202, compute capability 12.0 — distinct from datacenter B200 `sm_100`).
   - Requires **PyTorch ≥ 2.7+cu128** (or cu130), **vLLM ≥ 0.25** (late-2026 stable is `0.30–0.31`), and **Unsloth ≥ Feb 2026** (`torch._grouped_mm` verified on RTX PRO 6000!).
   - **Known `sm_120` vLLM Bug (`vllm#41651`)**: FlashInfer + `--kv-cache-dtype fp8` + CUDA graphs caused corrupted long-context outputs specifically on `sm_120` (RTX PRO 6000). **Mitigation**: Keep KV cache in **BF16 (`--kv-cache-dtype auto`)** on `G4` (96 GB gives abundant headroom!) and run a 2-second determinism smoke prompt right after vLLM startup.
4. **Concurrent Multi-GPU Sessions on Colab Pro+**:
   - Google does not publish a fixed concurrent-VM cap; limits scale dynamically by tier, recent usage, and GPU scarcity. On Pro+, **3–5 concurrent mixed-tier GPU sessions** (e.g., `1×T4 + 2×L4 + 1×G4` or `1×A100`) run reliably; requesting 3+ simultaneous scarce GPUs (`G4`/`A100`/`H100`) risks HTTP 412 (`TooManyAssignmentsError`).
   - **Mandatory `--config` State Isolation (`colab_cli/SKILL.md`)**: Never share `~/.config/colab-cli/sessions.json` across parallel processes! Every parallel worker MUST invoke:
     ```bash
     colab --config /tmp/colab_worker_${IDX}.json new -s w${IDX} --gpu ...
     ```
   - **Single-SSH Tunnel Constraint (HTTP 429)**: Colab permits **only 1 concurrent `colab ssh` connection per VM** (a second SSH returns HTTP 429). Multiplex HTTP inference through a single persistent `colab ssh -L` tunnel (or run `probe_model.py` via `colab exec` and reserve SSH strictly for persistent vLLM serving).
   - **Session Lifetime & Billing Trap**: Pro+ supports background execution up to **24 hours max**, after which `/content` is wiped. Runtimes bill CU **every second they exist** regardless of GPU utilization — always wrap orchestrators in `try...finally` / `trap` calling `colab stop`, checkpoint LoRA adapters locally after every step, and check `colab usage` before every wave.
   - *(Bonus Pro+ Perk)*: Linked Pro+ accounts receive **+30 extra free Kaggle GPU hours/week** (2× T4, 0 Colab CU) — optionally usable for offline 4B benchmark reruns.

---

## 3. Dense 14B–32B vs. Sparse MoE (20B–35B-A3B/A4B) Feasibility Matrix

### 3.1 Exact Live-Verified Architecture & VRAM Math (8K–16K Multi-Turn Context)

All parameter counts, dtypes, layer types, GQA/SWA/GDN geometries, and safetensors byte sizes below were **live-verified via Hugging Face Hub API + `config.json` on December 7, 2026**.

**Exact KV + Recurrent-State Formula** (BF16 KV = 2 B/elem, Gated DeltaNet FP32 recurrent state = 4 B/elem, $B = G$ concurrent rollouts, sequence length $S$, shared prefix length $P$ under vLLM `--enable-prefix-caching`):

$$\text{KV}_{\text{bytes}}(S, B, P) = 4\,L_{\text{full}} \bigl(P + B(S - P)\bigr) H_{\text{kv}}^{\text{full}} d_{\text{full}} \;+\; 4\,L_{\text{swa}}\,B\,\min(S, W)\,H_{\text{kv}}^{\text{swa}} d_{\text{swa}} \;+\; B\,L_{\text{gdn}}\bigl(4\,H_v d_k d_v + 8\,H_v d_v\bigr)$$

| Live-Verified Model (`Apache-2.0` / `MIT`, All Ungated) | Type (Active / Total) | Exact Weights: BF16 / FP8 / 4-bit (GiB) | KV Cache 8K, $G=4$ (GiB) | KV Cache 16K, $G=8$ Naive / Prefix-4K (GiB) | LoRA $r=16$ Params: All-Lin / Attn+Sh (M) | Unchunked 16K FP32 Logit Spike* (GiB) | Inference Probing Feasibility (vLLM, 16K, $G=8$) | Decoupled RL Training Feasibility (BF16 LoRA / QLoRA, 8K–16K) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | Dense (8.19B) | 15.26 / — / 4.67 | 4.50 | 18.00 / 14.06 | 43.6 / 43.6 | 18.55 | L4 (4-bit/8K BF16); A100-40G (BF16 16K) | **L4 (QLoRA ~11G)** · A100-40G (BF16 LoRA ~22G) |
| `Qwen/Qwen3.5-9B` | Hybrid GDN (9.65B) | 17.97 / — / 6.07 | **1.19** | **4.38 / 3.51** | 41.2 / 41.2 | 30.31 | **L4 (BF16 16K!)** · A100-40G | **L4 (QLoRA ~12G)** · A100-40G (BF16 LoRA ~25G) |
| `google/gemma-4-12B-it` | Dense SWA (11.96B) | 22.28 / — / 6.64 | **1.75** | **4.50 / 4.06** | 66.1 / 66.1 | 32.00 | L4 (NF4) · **A100-40G (BF16 16K)** | **L4 (QLoRA ~14G)** · A100-40G (BF16 LoRA ~29G) |
| `Qwen/Qwen3-14B` *(+ `-FP8`)* | Dense (14.77B) | 27.51 / **15.21** / 8.10 | 5.00 | 20.00 / 15.62 | 64.2 / 64.2 | 18.55 | L4 (FP8 8K / NF4) · **A100-40G (FP8 16K)** · A100-80G/G4 (BF16) | **L4 (QLoRA ~16G)** · **A100-40G (BF16 LoRA ~34G)** · G4/A100-80G |
| `mistralai/Devstral-Small-2507` *(text BF16)* / `Devstral-Small-2-24B-Instruct-2512` *(VLM FP8)* | Dense (23.57B / 24.01B) | 43.90–44.72 / **24.01** / 13.5 | 5.00 | 20.00 / 15.62 | 92.4 / 92.4 | 16.00 | **A100-40G (FP8 8K)** · **G4 / A100-80G (BF16/FP8 16K)** | A100-40G (QLoRA ~22G) · **G4 / A100-80G (BF16 LoRA ~51G)** *(prefer text-only `2507` for clean BF16 RL per #41)* |
| `Qwen/Qwen3.5-27B` / `Qwen3.8-27B` *(+ `-FP8`)* | Hybrid GDN (27.78B) | 51.74 / **28.75** / 16.0 | **2.57** | **9.14 / 7.39** | 109.6 / 109.6 | 30.31 | **A100-40G (FP8 16K)** · **G4 / A100-80G (BF16 16K)** | L4 (QLoRA tight ~22–24G†) · **A100-80G / G4 (BF16 LoRA ~56–62G)** |
| `google/gemma-4-31B-it` | Dense SWA (31.27B) | 58.24 / — / 17.8 | 5.62 | 16.25 / 14.06 | 123.6 / 123.6 | 32.00 | **A100-80G / G4 (BF16 16K)** · A100-40G (NF4) | L4 (QLoRA ~22G at 2K) · A100-40G (QLoRA 16K) · **G4 / A100-80G (BF16 ~66G)** |
| `Qwen/Qwen3-32B` *(+ `-FP8`)* | Dense (32.76B) | 61.02 / **31.97** / 18.2 | 8.00 | **32.00 / 25.00** | 134.2 / 134.2 | 18.55 | **A100-80G (FP8 16K)** · **G4 (BF16 16K!)** *(A100-80G OOMs BF16 16K $G=8$!)* | A100-40G (QLoRA ~27G) · **G4 / A100-80G (BF16 LoRA ~70G)** |
| **`openai/gpt-oss-20b`** | **MoE MXFP4** (3.6B / 20.91B, 32E) | 38.95 / — / **12.81‡** | **0.76** | **3.02 / 2.37** | 220.3 / 8.0 | 24.55 | **T4 (MXFP4 8K!)** · **L4 (MXFP4 16K $G=8$!)** | **L4 (MXFP4 4-bit RL ~15G via Unsloth FlexAttn!)** · G4 (BF16 ~47–55G) |
| **`google/gemma-4-26B-A4B-it`** | **MoE SWA** (4.0B / 25.81B, 128E) | 48.07 / — / *N/A§* | **1.41** | **4.06 / 3.52** | **667.7** / 18.9 | 32.00 | **A100-80G / G4 (BF16 16K)** *(OOMs A100-40G in BF16)* | **A100-80G (~58G) / G4-96G (BF16 LoRA; MoE QLoRA N/A§)** |
| **`Qwen/Qwen3-30B-A3B`** *(Coder-30B-A3B / Thinking-2507 / `AutoDecompiler-30B-e2e`)* | **MoE GQA** (3.3B / 30.53B, 128E) | 56.87 / **29.03** / *N/A§* | 3.00 | 12.00 / 9.38 | **843.8** / 13.4 | 18.55 | **A100-40G (FP8 8K–16K!)** · **G4 / A100-80G (BF16 16K)** | **A100-80G (BF16 Split-LoRA $r=16$: ~63–72G)** · **G4-96G (8K–16K + $r=64$!)** |
| **`Qwen/Qwen3.5-35B-A3B` / `Qwen3.6-35B-A3B`** *(+ `-FP8`)* | **Hybrid GDN MoE** (3.0B / 35.95B, 256E) | 66.96 / **34.89** / *N/A§* | **0.86** | **2.98 / 2.43** | **1,273.9** / 15.6 | 30.31 | **A100-40G (FP8 8K!)** · **A100-80G (FP8/BF16 16K)** · **G4 (BF16 16K)** | A100-80G (**Tight ~74G at 2K; OOM risk at 16K full-expert LoRA**) · **G4-96G (~76–84G safe; ~70G Attn+Shared LoRA!)** |
| **`Qwen/Qwen4-35B-A3B`** *(Dec 4, 2026)* | **GDN MoE + 20B Engram** (3.8B / **56.82B**) | **105.84** / — / *GGUF* | **0.86** | **2.98 / 2.43** | 1,273.9 / 15.6 | 30.31 | **G4 ONLY w/ CPU-offloaded 20B engram** (or FP8/GGUF) | **Not viable for Day-1 single-GPU BF16 RL** (105.84 GiB > 96 GB G4; Attn-only LoRA w/ engram offload experimental) |

*Notes:*  
- **\*Logit Spike Warning (`grpo_step.py:351`)**: Assumes naive full-sequence `shift_logits.float()` + `log_softmax` (`2 × S × V × 4 bytes`). Implementing chunked masked `lm_head` projection (512-token chunks over `action_mask == 1` tokens) eliminates this spike to **< 1.2 GiB** across all models — **mandatory before running any 16K RL!**  
- **†`Qwen3.5` QLoRA Caveat**: Unsloth explicitly cautions against 4-bit QLoRA on `Qwen3.5` models due to elevated quantization drift; prefer BF16 LoRA on A100-80GB/G4 (or `Qwen3.8-27B` QLoRA on 24 GB if dense).  
- **‡`openai/gpt-oss-20b` Download Trap**: The HF repo stores BOTH root shards (`model-00000..00002.safetensors` = **12.81 GiB**) AND an identical duplicate `original/model.safetensors` (`12.82 GiB`, total repo = `25.63 GiB`). Always pass `ignore_patterns=["original/*"]` to halve Colab disk usage and download time!  
- **§MoE 4-bit QLoRA Limitation**: BitsAndBytes 4-bit does **not** cleanly support `transformers v5` 3D `nn.Parameter` MoE experts (`gate_up_proj`); all non-MXFP4 MoE RL must use **BF16 LoRA** (`load_in_4bit=False`).

### 3.2 Two Architectural Superpowers Revealed by the Math

1. **The MoE LoRA Parameter & Checkpoint Bloat Trap (`1,274M` vs. `15.6M` Params)**:
   - On `Qwen3.5-35B-A3B` (256 experts, $m=2048, n=512$), attaching LoRA $r=16$ to *all* routed experts creates **1.274 billion** trainable adapter parameters (**19.0 GiB** under FP32 AdamW, **~7.1 GiB** under `adamw_8bit`, and **2.37 GiB per `.tar.gz` adapter upload/download every RL step**!). At $r=64$, expert LoRA exceeds 5B params!
   - By contrast, **Attention + Shared-Expert LoRA** (or Attention + Shared + low-rank $r=8$ experts) has just **15.6M params** (~0.09 GiB optimizer, **~30 MiB** checkpoint!).
   - **Actionable Rule**: For `Qwen3-30B-A3B` and `Qwen3.5/3.6-35B-A3B`, **always use `adamw_8bit`** (never FP32 `torch.optim.AdamW` as currently hardcoded in `grpo_step.py:398`!), keep expert LoRA rank at **`r=8..16`** (never $r=64$ on 80 GB GPUs!), or start with **Attention + Shared-Expert LoRA (`r=16`)** for blazing-fast 30 MiB checkpoint syncs and near-zero MoE routing perturbation.
2. **Why Hybrid GDN (`Qwen3.5/3.6`) & SWA (`Gemma 4`) Crush Full GQA at 16K Multi-Turn Context**:
   - At 16K context with $G=8$ (4K shared prefix cached), `Qwen3-32B` consumes **25.00 GiB** of KV cache, pushing BF16 serving to **86.0 GiB** (OOM on A100-80GB and H100-80GB!).
   - Under identical 16K $G=8$ load, `Qwen3.5/3.6-35B-A3B` uses just **2.43 GiB** (**10.3× less KV memory!**) and `gemma-4-26B-A4B-it` uses **3.52 GiB**, leaving massive batching headroom for 32–64 concurrent multi-turn trajectories on a single `G4`!

---

## 4. Critical 2025–2026 MoE RL Gotchas & Multi-Turn Agentic GRPO/GSPO Design

### 4.1 Framework Reality Check on Single Colab GPUs (40–96 GB)

| Framework | Single-GPU MoE LoRA RL Verdict (Dec 2026) | Strengths | Hard Gotchas & Limitations |
| :--- | :---: | :--- | :--- |
| **Unsloth + TRL (`1.17+`)** | **RECOMMENDED (Primary)** | Custom **Split-LoRA** + `torch._grouped_mm` / `unsloth_triton` kernels (1.8× faster on G4, 2.5× faster on A100, **>35% less VRAM** than TF v5); native 1-line **GSPO** (`importance_sampling_level="sequence"`); native **Flex Attention** for `gpt-oss-20b` 4-bit RL (15 GB); `adamw_8bit` + `"unsloth"` gradient checkpointing. | (1) `load_in_4bit=False` (BF16 LoRA only) for Qwen3/3.5/Gemma-4 MoEs; (2) Unsloth recommends `fast_inference=False` for colocated vLLM RL on `Qwen3.5`, `Gemma 4`, and `gpt-oss-20b` — cleanly bypassed by our **decoupled** rollout/learner design! (3) Requires `transformers >= 5.1`. |
| **Stock HF `transformers v5` + `PEFT` + `TRL`** | **Fallback for Dense Only — AVOID on MoE** | TRL `1.17` natively ships `environment_factory`, `tool_mask`, `loss_type="dapo" / "dr_grpo" / "sapo"`, and `importance_sampling_level="sequence"` (note: TRL `1.13` removed `PPOTrainer`, making `GRPOTrainer` canonical). | Stock PEFT materializes `delta = B @ A.T` across all $E$ MoE experts (`Emn`), consuming **104.8–116.6 GiB** on `Qwen3-30B-A3B` (instant OOM on A100-80G/H100/G4!). Only safe for Dense models or Attention-only LoRA on MoE. |
| **`verl` (HybridFlow / SGLang)** | **NOT Recommended for Single Colab VM** | Industry gold standard for **multi-node 8×H100/H200** clusters; mature async `AgentLoop` & `verl-tool` multi-turn architecture (2×+ rollout speedup) + Rollout Routing Replay (R3). | Heavy Ray/FSDP2/Megatron-Core dependency stack; Megatron-Bridge Qwen3-MoE checkpoint bugs (`verl#4990`); poor ergonomics on ephemeral single-GPU Colab VMs. **Adopt `verl-tool`'s async trajectory scheduler pattern inside our local orchestrator instead!** |
| **`vLLM` (`0.25–0.31`)** | **RECOMMENDED Rollout Engine** | Continuous batching, automatic prefix caching (`--enable-prefix-caching`), FP8 W8A16 Marlin on A100 (`v0.9+`), native FP8/BF16 on G4, **Sleep Mode** (Level 1: 0.1–0.8s wake; Level 2: 0.8–2.6s wake), **Routed Experts Return (R3)**, and fused Multi-LoRA MoE (`--enable-lora --enable-mixed-moe-lora`). | (1) `vllm#49354` (Jul 2026): verify `--enable-lora` actually changes logits on hybrid GDN `Qwen3.5/3.6` (if no-op, use fast in-RAM merged BF16 reload via Sleep Mode Level 2); (2) `vllm#41651`: avoid `--kv-cache-dtype fp8` on `sm_120` G4; (3) `vLLM` lacks LoRA RL support for `gpt-oss-20b`. |

### 4.2 MoE RL Stability Stack: Why Vanilla GRPO Fails & How to Fix It

1. **Freeze the Router & Zero Out Auxiliary Load-Balancing Loss**:
   - **Router Freezing**: Exclude router gate weights (`mlp.gate` / `router`) from LoRA `target_modules` (Unsloth disables router fine-tuning by default). Updating the router under high-variance sparse RL rewards causes rapid expert collapse (90%+ tokens funneling into 1–2 experts) and severe train/inference routing drift.
   - **Auxiliary Loss (`aux_loss_coef = 0.0`)**: Do **not** enable Switch-Transformer load-balancing auxiliary losses during RL post-training (confirmed by *Stabilizing MoE RL*, arXiv:2510.11370, and DeepSeek's loss-free balancing). When the router is frozen, auxiliary loss gradients are zero or inject noisy interference against the RL reward signal.
2. **Use GSPO (Not Token-Level GRPO) for All MoE Models**:
   - **Root Cause (Qwen GSPO, arXiv:2507.18071)**: On 48-layer `Qwen3-30B-A3B`, even one optimizer step flips ~10% of active experts for the same sequence. In token-level GRPO, the per-token importance ratio $\rho_{i,t} = \pi_\theta(y_{i,t}) / \pi_{\theta_{\text{old}}}(y_{i,t})$ spikes violently at routing-flipped tokens, causing irreversible reward/entropy collapse over long runs.
   - **GSPO Sequence-Level Surrogate (Masked for Multi-Turn Action Tokens $M_i$)**:
     $$s_i(\theta) = \exp\!\left(\frac{1}{|M_i|}\sum_{t \in M_i} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\right), \qquad \mathcal{L}_{\text{GSPO}} = -\frac{1}{G}\sum_{i=1}^{G} \min\!\Bigl(s_i(\theta)\hat{A}_i,\;\operatorname{clip}\bigl(s_i(\theta),\, 1-\varepsilon_{\text{low}},\, 1+\varepsilon_{\text{high}}\bigr)\hat{A}_i\Bigr) + \beta\,\widehat{\mathrm{KL}}_{M_i}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
   - **CRITICAL CLIPPING GOTCHA**: Because $s_i(\theta)$ is a geometric mean across $|M_i|$ tokens (often 1,000–4,000 assistant tokens in multi-turn RE), its numerical scale is **two orders of magnitude narrower** than token-level ratios. Use Qwen/Unsloth's verified GSPO clip bounds: **`epsilon_low = 3e-4`, `epsilon_high = 4e-4`** (NOT GRPO's `0.2`!). Leaving `clip_eps = 0.2` from `grpo_step.py:151` completely disables clipping!
3. **Orthogonal 2025–2026 Enhancements to Pair with GSPO**:
   - **DAPO Dynamic Sampling (arXiv:2503.14476)**: Drop prompt groups whose $G$ rollouts have zero reward variance (all pass or all fail — common under our strict differential fuzz SLA) before running backward passes, saving 30–50% wasted training FLOPs on Colab.
   - **Dr.GRPO Length-Bias Fix (arXiv:2503.20783)**: Standard GRPO's $1/|o_i|$ normalization shrinks per-token negative penalties on *long failing* multi-turn trajectories, causing runaway tool-call rambling. Use Dr.GRPO normalization (`loss_type="dr_grpo"`, constant length normalizer $L_{\max}$ and optional `scale_rewards=False`) to keep failed trajectories concise.
   - **SAPO (Qwen, arXiv:2511.20347, Dec 2025)**: Replaces brittle hard clipping with a smooth temperature-controlled soft gate (`loss_type="sapo"` in TRL 1.17), reducing GSPO oscillation on very long MoE runs — ideal secondary ablation toggle.
   - **Rollout–Learner Precision Alignment & R3 (arXiv:2510.11370)**: Serving rollouts in FP8 while training in BF16 introduces 5–12% MoE routing mismatch. **Best practice on `G4` (96 GB)**: run *both* rollout serving and LoRA training in **matching BF16** (eliminating quantization routing drift), and if FP8 rollouts are used on A100-40GB, enable vLLM's logged `old_logprobs` + GSPO + moderate KL anchoring (`beta = 0.01–0.04`).
4. **vLLM Sleep Mode & LoRA Weight-Sync Latency**:
   - Cold-restarting vLLM on a 30B–35B model wastes **40–100 s** of GPU billing per RL step.
   - With `VLLM_SERVER_DEV_MODE=1 --enable-sleep-mode`, **Sleep Level 1** offloads BF16 weights to G4's 176 GB DDR5 host RAM and frees >90% VRAM in ~1 s; after `grpo_step.py` saves the updated LoRA adapter (30 MiB for attn+shared; 1.5–2.4 GiB for full-expert), `POST /wake_up` resumes vLLM in **0.5–1.5 s** (or **1.5–3.0 s** at Level 2 if host RAM is tight) and hot-swaps the adapter via `/v1/load_lora_adapter` (**no full weight broadcast or cold reload!**).

### 4.3 Multi-Turn Agentic GRPO/GSPO Architecture (Local Docker ↔ Cloud GPU)

Upgrading Red to invoke **`objdump` / `radare2` / `Python + Z3` / `Unicorn`** (and Blue to compose **LLVM Obfuscator Passes + C**) across $K=4\text{--}6$ turns requires three concrete upgrades to our protocol and training loop:

#### A. Strict Observation-Token Loss & KL Masking (`action_mask`)
In a multi-turn trajectory $\tau = (p, a_1, o_1, a_2, o_2, \dots, a_K)$, the environment's tool stdout $o_k$ (disassembly slices, `r2` CFGs, Z3 SAT models, Unicorn register dumps, `clang` stderr) typically makes up **40–60%** of total tokens.
- **Invariant**: Construct a binary per-token mask $m_t \in \{0, 1\}$ where $m_t = 1$ **exclusively** on model-generated tokens (`<think>`, tool-call JSON/code, final C submission) and $m_t = 0$ on prompt $p$ and every tool output $o_k$.
- Apply $m_t$ to **both** the GSPO/GRPO policy gradient (denominator $|M_i| = \sum_t m_{i,t}$) **and** the $k_3$ KL divergence term against `disable_adapter()`. Unmasked tool stdout causes the policy to waste capacity memorizing deterministic `objdump` formatting and amplifies KL explosions whenever tool output varies.
- **Concrete Codebase Hooks Needed (for Implementation Phase)**:
  - `src/obf_re_rl/protocol.py`: Extend `RolloutSample` with optional `turns: list[dict[str, Any]]` (or `action_token_spans: list[tuple[int, int]]`) while preserving backward compatibility with single-turn `completion`.
  - `src/obf_re_rl/cloud/remote_worker/grpo_step.py`:
    1. Replace L351 full-sequence `shift_logits = outputs.logits[:, :-1, :].float()` with **chunked masked `lm_head` logprobs** over `mask == 1` indices (fixes the 32 GiB OOM bomb!).
    2. Add `--importance-sampling-level {token,sequence}` (GSPO), asymmetric `--clip-eps-low` / `--clip-eps-high`, and `--loss-type {grpo,dapo,dr_grpo,sapo}`.
    3. Swap L398 `torch.optim.AdamW` → `bitsandbytes.optim.AdamW8bit` (`adamw_8bit`) and add `gate_up_proj` support (with router explicitly excluded) for `transformers v5` MoE models.

#### B. Trajectory Length & Credit-Assignment Guardrails
- **Turn & Tool-Output Caps**: Cap episodes at `max_turns = 5`, truncate each tool observation $o_k$ deterministically to `<= 1,024` tokens (structured JSON / head+tail window), and enforce a hard `max_trajectory_tokens = 12,288` (16,384 stretch).
- **Thought Pruning Across Turns**: Follow Gemma 4 and Qwen3.5 multi-turn guidelines — strip intermediate `<think>...</think>` chains from *prior* completed turns when assembling the next turn's prompt (retaining the prior tool call + concise tool observation) so context grows linearly in tool facts rather than quadratically in verbose scratchpads.
- **Dense Process + Outcome Shaping**: To break cold-start zero-variance groups without enabling reward hacking, layer lightweight bounded shaping onto our authoritative hard-SLA verifier: `+0.05` syntactically valid tool call (capped once/episode), `+0.10` compiles cleanly under `clang -O2`, `+0.30 * fuzz_pass_frac` partial equivalence, **`+1.00 + compression_bonus`** full 100% fuzz + ASan/UBSan equivalence, `-0.05` repeated/malformed tool call, `-2.0` anti-cheat. *(Implementation Sync Note: In live [`scoring.py`](../../src/obf_re_rl/verifier/scoring.py), failed-episode shaping is kept strictly negative — default `-1.0 + 0.5 * frac` or strictly opt-in `plugin_params["process_shaping_ablation"] = True` bounded in `[-0.85, -0.10] < 0`, with `anti_cheat == -2.0` — so failing trajectories can never earn positive rewards.)*

#### C. Eliminating Cloud GPU Idling via Pipelined Async Batched Rollouts

The biggest hidden CU leak in a decoupled **Local Docker Verifier ↔ Cloud GPU** multi-turn loop is synchronous GPU idling: if the orchestrator steps 1 trajectory at a time ($T_{\text{gpu}} \approx 2.0\text{ s}$ decode, $T_{\text{tool}} \approx 1.5\text{--}3.0\text{ s}$ local Docker `r2`/`Z3`/`clang`), the Colab GPU sits idle **43–60% of the time**, burning CU on nothing!

```mermaid
flowchart LR
    subgraph LocalHost["Local Host (0 CU, asyncio Orchestrator + 16-Worker Docker Pool)"]
        Queue["Active Episode Pool<br/>(16 tasks x G=4 = 64 in-flight trajectories)"]
        Pool["Docker Tool & Verifier Pool<br/>(16 parallel sandboxes: r2 / objdump / Z3 / Unicorn / clang)"]
        Scorer["DAPO Filter + Group Advantage<br/>+ Action-Mask Builder"]
    end

    subgraph ColabG4["Persistent Colab Pro+ G4 (96 GB VRAM, 176 GB DDR5)"]
        vLLM["vLLM Continuous-Batching Server<br/>(--enable-prefix-caching --enable-sleep-mode<br/>--max-num-seqs 64, 1x SSH -L tunnel)"]
        GSPO["Unsloth Split-LoRA GSPO Learner<br/>(grpo_step.py on woken/freed GPU)"]
    end

    Queue -->|"Async HTTP /v1/chat/completions<br/>(32-64 concurrent turns)"| vLLM
    vLLM -->|"Next assistant turn (action_k)"| Pool
    Pool -->|"Tool observation o_k (mask=0)<br/>or terminal Verifier score"| Queue
    Queue -->|"Completed batch (128-256 trajectories)"| Scorer
    Scorer -->|"1. POST /sleep?level=1 (~1s)<br/>2. Upload scored RolloutBatch JSON"| GSPO
    GSPO -->|"3. Save LoRA + POST /wake_up (~1s)<br/>+ Hot-load LoRA adapter"| vLLM
```

- **Utilization Proof (Little's Law)**: With mean GPU turn compute $T_{\text{gpu}} = 2.0\text{ s}$ (batched across $B_{\text{gpu}}$ active turns) and mean local Docker tool latency $T_{\text{tool}} = 1.5\text{ s}$ across 16 CPU workers, keeping **$C = 32\text{--}64$ concurrent trajectories** (`8–16` tasks × $G=4$) in flight guarantees an average of $C \cdot \frac{T_{\text{gpu}}}{T_{\text{gpu}} + T_{\text{tool}}} \approx 18\text{--}36$ requests continuously queued inside vLLM's scheduler -> **GPU utilization stays at 85–95%**, eliminating idle CU waste!
- **Batch Horizon Amortization**: Run **128–256 full multi-turn trajectories** per RL synchronization epoch (~10–15 min continuous rollout + ~3–5 min GSPO update + ~2 s Sleep/Wake swap) so transition overhead is **< 2%** of total CU spend!

---

## 5. Asymmetric Pairing & 2,500 CU Compute Allocation Strategy

> **Historical Pre-Wave-1 Budget Note**: Section 5 below records the Dec 7 pre-Wave-1 `2,500 CU` plan; the live settled **`2,446.03 CU`** Dual-Monster allocation (`0 CU` spent on 8B–14B distillation) is governed by **[`docs/roadmap.md`](../roadmap.md)** and **[`docs/evidence/cu_ledger.json`](../evidence/cu_ledger.json)**.

### 5.1 Head-to-Head Regime Economics Comparison

Using empirical late-2026 surged CU rates (`L4 = 1.94 CU/hr`, `A100-80G = 8.88 CU/hr`, `G4 = 10.5 CU/hr`; conservative ceilings in parentheses):

| Strategy | Model(s) & Role Split | Primary GPU Tier | Est. Throughput (Batched $C=32$, Multi-Turn) | Est. CU per RL Step *(16 tasks × $G=4$, 4 turns)* | Total RL Steps per 1,000 CU | Local Laptop Deployability (8–16 GB GPU) | Ceiling & Strategic Trade-Off |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **(A) Symmetric Small Dense** | `4B–9B` Dense (e.g., `DeepSeek-R1-0528-Qwen3-8B` or `Qwen3.5-9B`) for both Red & Blue | **`L4`** (24 GB, ~1.94–4.5 CU/hr) | ~250–400 agg. tok/s | **~0.55–1.25 CU/step** *(~17 min/step)* | **800–1,800 steps** | **Excellent** (4.8–6.0 GB Q4_K_M GGUF) | Massive step count, rock-solid QLoRA, **BUT** weak zero-shot Z3/Unicorn tool synthesis -> risks cold-start zero-reward plateau on hard CFF+MBA. |
| **(B) Large Dense / Sparse MoE Solo** | `Qwen3.5/3.6-35B-A3B` or `Qwen3-Coder-30B-A3B` (or `Qwen3.5/3.8-27B` Dense) | **`G4`** (96 GB, ~10.5–12.0 CU/hr) | **~1,200–2,000 agg. tok/s** *(MoE 3B-active + 5.3× BW!)* | **~0.95–1.35 CU/step** *(~5.5–7 min/step!)* | **740–1,050 steps** | **Poor** (20–24 GB GGUF; needs ≥ 24 GB GPU or CPU offload) | **Shocking CU parity with L4!** Because `G4` has 5.3× bandwidth + 4.1× BF16 FLOPS + 3B active params, **cost per RL step on G4 MoE is only ~1.2–1.7× L4 8B while running 2.5–3× faster wall-clock!** Downside: MoE GSPO infra complexity + heavier local deployment. |
| **(C) Asymmetric Pairing + Distillation (RECOMMENDED)** | **Blue**: Deterministic LLVM Pass Pipeline (0 CU, L1–L4) → `30B–35B-A3B` Neural Blue (L5)<br>**Red**: `27B–35B-A3B` Teacher RFT/OPD → **Compact `8B–14B` Red Student** + optional Flagship MoE Red | **`L4` + `G4` Hybrid** | Best of both: G4 for fast batched teacher/MoE/14B BF16; L4 for long cheap student runs | **~0.60–1.10 CU/step** *(0 CU Blue in L1–L4!)* | **900–1,600+ effective Red steps** | **Excellent** (5–9 GB Q4_K_M GGUF Student!) + Cloud Flagship MoE | **Dominates A & B**: 0-CU LLVM Blue eliminates early self-play collapse and doubles Red RL compute; Teacher RFT trajectories break cold-start zero-reward plateaus; yields **both** a portable 8–16 GB local Red Agent AND a frontier 35B-A3B benchmark! |

> **Key Economic Discovery — Why `G4` Beats `L4` on Batched Multi-Turn Speed-per-CU**:  
> On single-stream decoding ($B=1$), `T4`/`L4` can look cheap per hour. Under batched multi-turn RL ($C=32\text{--}64$ concurrent trajectories at 8K–16K context), `L4`'s 300 GB/s bandwidth and 121 TFLOPS saturate quickly, whereas `G4`'s **1,597 GB/s + 500 BF16 TFLOPS + 96 GB VRAM** executes **3B-active MoE** or **14B dense BF16** rollouts **3–5× faster in wall-clock** — cutting wall-clock research turnaround from days to hours at nearly the same CU per RL step!

### 5.2 Recommended 2,500 CU Strategic Portfolio Budget

| Phase | Objective & Compute Strategy | Target GPU(s) | Planned CU | % of 2,500 CU | Expected Deliverable |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Fast Concurrent Multi-Tier Probing + 1-Step GSPO/GRPO Smoke** (13 models, Static + Multi-Turn RE) | `1×T4 + 2×L4 + 1×G4` | **15 CU** *(8.8–12.8 est.)* | 0.6% | Empirically ranked Shortlist (Compact Student + Flagship Teacher/MoE) + verified peak VRAM |
| **2** | **Teacher Rejection-Sampling (RFT) & Cold-Start SFT** (`27B–35B-A3B` generates verified `objdump`/`r2`/`Z3`/`Unicorn` traces → SFT warm-start on Compact `8B–14B` Red) | `G4` (gen) + `L4`/`G4` (SFT) | **85 CU** | 3.4% | 1,500–2,500 verified multi-turn RE trajectories + tool-fluent Red Student checkpoint (breaks 0-reward plateau) |
| **3** | **Compact Red Student (`8B–14B` Dense) Multi-Turn RL vs. Deterministic LLVM Pass Blue (0 CU Blue)** (Curriculum L1–L4: O2 → MBA → CFF → Combined OLLVM+Perturb; ~450–600 RL steps) | `L4` (QLoRA) / `G4` (BF16 fast) | **600 CU** | 24.0% | High-equivalence tool-using `8B–14B` Red Agent; zero-CU Blue prevents co-evolutionary cycling |
| **4** | **Adversarial Self-Play Co-Evolution + Hall-of-Fame League** (Introduce Neural Blue — LLM composing novel C obfuscations + LLVM pass schedules — co-evolving against Red Student with HoF sampling) | `G4` + `L4` | **700 CU** | 28.0% | Co-evolved Blue/Red Pareto frontier; robust against unseen obfuscations & memorization |
| **5** | **Flagship Sparse MoE (`30B–35B-A3B`) GSPO Ceiling Run + Step-Wise On-Policy Distillation (SOD/OPD)** (Train flagship MoE with GSPO + Unsloth Split-LoRA on G4, optionally distilling to Compact Student) | `G4` (96 GB BF16) | **550 CU** | 22.0% | State-of-the-art open-weight Agentic RE MoE + distilled `8B–14B` student uplift |
| **6** | **Held-Out Benchmark Eval, Ablations & GGUF Quant Verification** (Static vs. Multi-Turn, GRPO vs. GSPO, Q4_K_M/Q8_0 local GGUF equivalence checks) | `L4` + `G4` | **150 CU** | 6.0% | Publication-grade eval tables & verified local 8–16 GB GGUF artifacts |
| **Buf** | **Dynamic CU Rate-Surge, Preemption & Retry Reserve** (Protects against Oct–Nov-style +30% Colab rate hikes & scarce GPU retries) | — | **400 CU** | 16.0% | Zero mid-experiment budget exhaustion |
| **Sum** | **Full End-to-End 2,500 CU Program** | — | **2,500 CU** | **100.0%** | — |

---

## 6. Fast Concurrent Colab Probing Plan (`< 15 CU`, `32–35 min` Wall-Clock)

**Goal**: Benchmark the top **Small (4B & MXFP4-20B)**, **Medium Dense (7B–14B + Raw-Asm Decompiler Control)**, and **Large Dense / Sparse MoE (24B–35B-A3B)** candidates head-to-head on **BOTH Static RE and Multi-Turn Tool-Assisted RE** — plus verify 1-step RL training stability — in **one 35-minute parallel burst** for **~8.8 CU empirical (~12.8 CU conservative, strictly `< 15 CU` cap)**.

### 6.1 Standardized Dual-Track Probe Benchmark (0 CU Local Setup)

Before allocating any GPU, spin up the local Docker verifier + tool sandbox (`16` parallel CPU workers, **0 CU**) and pre-generate deterministic tasks (`seed=2026`):
- **Track 1 — Static Single-Turn RE**: **8** perturbed obfuscated functions (4 medium CFF/MBA + 4 hard combined) × $n=2$ = **16 completions/model** (`max_tokens=4096`).
- **Track 2 — Multi-Turn Tool-Assisted RE** (`objdump`, `r2`, `Python+Z3`, `Unicorn`, max `4` turns, `1024`-tok tool output cap): **6** hard CFF+MBA functions × $n=2$ = **12 trajectories/model** (~36–48 model turns).
- **Track 3 — 1-Step RL Smoke Validation**: Run **1 real `grpo_step.py` update** (QLoRA/BF16 GRPO on L4; Unsloth Split-LoRA **GSPO** on G4) on the leading Dense & MoE candidates to record actual peak VRAM, sec/step, `max_grad_norm`, and zero-NaN health.

### 6.2 4-Session Concurrent Schedule (`1×T4 + 2×L4 + 1×G4`)

All 4 Colab sessions launch **simultaneously** at $T=0$ with isolated CLI state files (`--config /tmp/colab_w{1..4}.json`) and stream batched HTTP requests back to the single local Docker Verifier (`127.0.0.1:8787`):

| Parallel Worker & CLI Flag | Assigned Models (Sequential Queue Inside Worker) | Precision / Serving Mode | Est. Wall Time *(incl. setup + download + infer)* | Est. CU *(Oct–Nov Rate)* | Est. CU *(Conservative Cap)* | Evaluation Role |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Worker 1**<br>`--gpu T4`<br>`--config /tmp/cw1.json` | 1. `Qwen/Qwen3-4B-Thinking-2507`<br>2. `XHToken/Spark-X2.6-4B` (`trust_remote_code`)<br>3. `openai/gpt-oss-20b` *(ignore `original/*`)* | 1–2: vLLM/HF NF4 (FP16)<br>3: Native **MXFP4 (12.81 GiB)** | **30 min**<br>*(3 + 8 + 9 + 10 min)* | **0.63 CU**<br>*(at 1.25/hr)* | **0.95 CU**<br>*(at 1.90/hr)* | Ultra-cheap 4B dense + 20B native-MXFP4 MoE floor |
| **Worker 2**<br>`--gpu L4`<br>`--config /tmp/cw2.json` | 1. `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`<br>2. `Qwen/Qwen3.5-9B`<br>3. `AutoDecompiler/AutoDecompiler-6.7B-e2e` *(Static Red control, 4K ctx)*<br>4. **Track 3**: 1-step 8B QLoRA GRPO smoke | BF16 + `--enable-prefix-caching` *(QLoRA for Track 3)* | **32 min**<br>*(3 + 7 + 7 + 5 + 8 min + 2 buf)* | **1.04 CU**<br>*(at 1.95/hr)* | **2.40 CU**<br>*(at 4.50/hr)* | Primary 8B–9B compact Red Student finalists + domain baseline |
| **Worker 3**<br>`--gpu L4`<br>`--config /tmp/cw3.json` | 1. `ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16` *(`deepseek_r1` prompt)*<br>2. `google/gemma-4-12B-it`<br>3. `Qwen/Qwen3-14B-FP8` *(or NF4)*<br>4. **Track 3**: 1-step 14B QLoRA GRPO smoke | 1: BF16 · 2: NF4 · 3: **FP8 (15.2 GiB)** *(native Ada `sm_89`!)* | **32 min**<br>*(3 + 7 + 7 + 7 + 8 min)* | **1.04 CU**<br>*(at 1.95/hr)* | **2.40 CU**<br>*(at 4.50/hr)* | Code-RL 8B dark horse + 12B–14B Medium Dense stretch tier |
| **Worker 4**<br>`--gpu G4` *(96 GB)*<br>*(Fallback: `A100 --high-mem`)*<br>`--config /tmp/cw4.json` | 1. `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` *(primary MoE init per #41)*<br>2. `Qwen/Qwen3.5-35B-A3B-FP8` *(or `AutoDecompiler-30B-e2e` A/B arm on obfuscated binaries per #41)*<br>3. `google/gemma-4-26B-A4B-it` *(BF16, 48.1 GiB)*<br>4. `mistralai/Devstral-Small-2507` *(BF16 text-only, 43.9 GiB)* or `Qwen/Qwen3.5-27B-FP8`<br>5. **Track 3**: 1-step **BF16 Unsloth Split-LoRA GSPO** smoke on `Qwen3-Coder-30B-A3B` | 1–2: FP8 (`~1.2 min` DL!) · 3–4: BF16 · 5: **BF16 Split-LoRA GSPO** *(BF16 KV cache only — avoids `vllm#41651`!)* | **35 min**<br>*(3 + 4.5 + 4.5 + 5.5 + 5.0 + 10 min + 2.5 buf)* | **6.13 CU**<br>*(at 10.5/hr)* | **7.00 CU**<br>*(at 12.0/hr)* | Flagship 24B–35B-A3B MoE & Large Dense head-to-head + MoE GSPO feasibility proof |
| **TOTAL (4 Parallel VMs)** | **13 Models Across All 4 Size Tiers + 3 Live RL Smoke Checks** | — | **35 min Wall-Clock** *(129 GPU-min total)* | **8.83 CU** | **12.75 CU** | **Strictly `< 15 CU` cap** (2.25–6.17 CU safety buffer!) |

### 6.3 Fault-Tolerant Execution & Safety Checklist (Before Spending 1 CU)

1. **Pre-Flight (0 CU)**:
   - Run `colab usage` -> record exact live CU balance & confirm `Active assignments: 0`.
   - Start local Docker verifier + tool sandbox (`16` workers) and pass `--backend mock` E2E dry run.
   - Verify `HF_HUB_ENABLE_HF_TRANSFER=1` (or `hf_xet`) is exported in remote worker bootstrap so 30–67 GB checkpoints download in 1–2.5 min instead of 10+ min.
2. **Graceful Scarcity Fallback on Worker 4 (`G4`)**:
   - Attempt `colab --config /tmp/cw4.json new -s probe_w4 --gpu G4`.
   - If HTTP 503 or HTTP 412 persists after 3 retries (60 s total): automatically fall back to `--gpu A100 --high-mem` and immediately inspect `nvidia-smi`:
     - **If 80 GB assigned**: run identical queue (switch Track 3 MoE GSPO smoke to `Qwen3-30B-A3B` or Attention+Shared LoRA `Qwen3.5-35B-A3B` at `8K` ctx so VRAM stays `< 74 GiB`).
     - **If 40 GB assigned**: run FP8 W8A16 Marlin probes (`Qwen3-Coder-30B-A3B-Instruct-FP8`, `Qwen3.5-35B-A3B-FP8` at 8K, `Devstral-Small-2-24B-FP8`) cleanly on 40 GB and defer BF16 MoE GSPO smoke to off-peak `G4` allocation.
3. **Guaranteed Zero-Leak Teardown**:
   - Wrap each worker subshell in `trap 'colab --config /tmp/cw${i}.json stop -s probe_w${i}' EXIT INT TERM`.
   - Immediately after Wave completion (~35 min), run `colab sessions` and `colab usage` to assert `Active assignments: 0`, `Usage rate: 0.00/hr`, and exact actual CU spent.

---

## 7. Summary of Required Codebase Extensions (Zero Files Edited Here)

To unlock the `G4` 96 GB Blackwell tier, MoE GSPO stability, and zero-idle multi-turn RL documented above, the implementation wave requires only five surgical updates:

1. **Enable `G4` Tier**: Add `"G4"` to `GPUTier` ([`src/obf_re_rl/protocol.py:30–39`](../../src/obf_re_rl/protocol.py)) and `"G4": "G4"` to `GPU_TIER_TO_CLI_FLAG` ([`src/obf_re_rl/cloud/colab_backend.py:58–64`](../../src/obf_re_rl/cloud/colab_backend.py)), plus add `configs/default_g4.yaml`.
2. **Chunked Masked Logprobs (`grpo_step.py:351`)**: Replace full-sequence FP32 `shift_logits` materialization with chunked `lm_head` log-softmax restricted to `action_mask == 1` tokens (eliminates the **18.5–32.0 GiB** 16K-context OOM spike).
3. **GSPO + MoE LoRA Support (`grpo_step.py`)**: Add `importance_sampling_level="sequence"` with GSPO clip bounds (`eps_low=3e-4, eps_high=4e-4`), Dr.GRPO/DAPO/SAPO loss modes, `adamw_8bit`, `gate_up_proj` MoE Split-LoRA targeting (with router explicitly frozen & `aux_loss_coef=0.0`), and `action_mask` masking on both PG and KL losses.
4. **vLLM Sleep Mode + Dynamic LoRA + `sm_120` Guard (`serve_vllm.py`)**: Add `--enable-sleep-mode`, `--enable-prefix-caching`, optional `--enable-mixed-moe-lora`, and automatic BF16 KV enforcement on `sm_120`.
5. **Async Pipelined Multi-Turn Scheduler (`orchestrator/`)**: Drive `16–32` concurrent episodes (`32–64` trajectories) asynchronously between local Docker tool workers and persistent vLLM so Colab GPU utilization stays **> 85%** throughout multi-turn tool calls.
