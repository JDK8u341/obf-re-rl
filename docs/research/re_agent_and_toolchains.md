# Binary Reverse Engineering Agents, Obfuscation Toolchains & Self-Play Architecture (`obf-re-rl`, Dec 2026)

> **Scope**: Evidence-based scientific and systems-engineering analysis answering whether pure static obfuscation↔RE self-play cultivates transferable reverse-engineering methodology versus tool utilization & script synthesis, and designing a concrete upgrade path for `obf-re-rl` incorporating real Linux LLVM obfuscation toolchains (Blue) and an air-gapped, anti-cheat-hardened RE tool sandbox (Red).
> **Target Environment**: Offline Ubuntu 24.04 Docker (`clang` 18, `network_mode: none`, `read_only: true`, non-root `uid 10001`) + decoupled Cloud GPU RL (`obf-re-rl` plugin architecture).
> **Implementation Sync Note (Dec 8, 2026)**: This Dec 2026 design blueprint has been realized and extended across M1–M3: **9** thread-safe ASan/UBSan/TSan-clean LLVM-18 v0.4 passes (`mba_sub`, `const_enc` v2, `bcf` w/ entry-block `alloca`, `cff` w/ `mba_state=1`, `ind_br`, `bb_split`, `inst_sub` w/ `poly_mba`, `opaque_loop`, `stack_alias`; zero SRE-Bench §B.8 anti-agent text notices), **12** typed registries (`ALL_REGISTRIES`), wall-clock `TimeBudgetPolicy` (`240s/420s/600s/900s + 30s grace`), `DEFAULT_RED_PROBE_BUDGET=64` & `MAX_VECTORS_PER_PROBE=16`, `DEFAULT_CHECK_VISIBLE_VECTORS=10`, and the production **3-Mode Heuristic Adversarial Toolchain**. See [`docs/architecture.md`](../architecture.md) and [`docs/roadmap.md`](../roadmap.md).

---

## Executive Summary & Core Verdict

**Direct answer to the architectural question:**

> **No—pure single-turn static obfuscation↔RE self-play does NOT by itself cultivate full, transferable real-world reverse engineering methodology; it cultivates *local micro-intuition* (compiler idiom recognition, peephole simplification, register tracking) and hits an irreducible mathematical and empirical ceiling under real binary protections.**
>
> **However, replacing static single-shot self-play with *tool-augmented, multi-turn agentic self-play*—where Blue composes real compiler obfuscation passes (LLVM New Pass Manager plugins / VMs) and Red combines fast static intuition with on-demand script synthesis (`radare2`/`r2pipe`, `Capstone`, `Z3`, `Unicorn`, algebraic MBA simplifiers)—unifies BOTH capabilities.** Under step-cost and latency-shaped RL rewards, Red learns *when* to rely on zero-tool visual intuition (fast, cheap) and *when* to escalate to hypothesis-driven tool orchestration and solver/emulator script synthesis—the exact cognitive loop practiced by expert human reverse engineers and frontier 2026 RE agents.

### Key Research & Engineering Takeaways (2024–2026 Evidence)

1. **Static single-shot decompilation RL hits a proven faithfulness ceiling**: In *When LLM Decompilers Recompile More and Preserve Less* (arXiv:2609.05370, Sept 2026), fuzz-driven behavioral testing (`Decompile-Diverge`) proved that top static refinement LLMs raise Ghidra's recompilation rate from **75% → 90%** while **dropping true behavioral agreement from 74% → 62%**, with **4.9%–13%** of candidates passing fixed unit tests still diverging on fuzzed inputs. Even with multi-turn compiler/test feedback (`AutoDecompiler`, arXiv:2606.16162, Oct 2026, +14.65%–15.14% re-executability over 6.7B single-turn baselines), single-representation models without binary analysis tools fail catastrophically when protections break linear disassembly or introduce algebraic/VM obfuscation.
2. **Real-world RE is tool-orchestrated hypothesis testing, not translation**: Across 2026 evaluations—**SRE-Bench** (Spence et al., arXiv:2608.11469; 262 contamination-free real-scale binaries averaging 16.9K LoC + 44 anti-analysis primitives), **CyberBinGym** (arXiv:2611.10723), **BINREX / BinREval** (Liu et al., 2026), **NDSS BAR 2026** (Nishizaka et al., 2026), and **REcon 2026** (*Deobfuscation in the Age of Agentic Reverse Engineering*)—researchers converge on a clear consensus: strong source-code security models **do not transfer** automatically to hardened binaries (`Claude-Fable-5.1` drops from **5.33 → 0.32** under binary hardening on SRE-Bench, while frontier agents that unpack and script deobfuscators lose only **0.10 points** at 1.5× cost). The differentiating capability is orchestrating **Observe–Comprehend–Plan** loops with disassemblers, emulators, and SMT/algebraic scripts.
3. **Blue should graduate from hand-written C (Level 1) to LLVM Pass-Pipeline Composition (Level 2) before Pass Synthesis (Level 3)**: Hand-written C obfuscation suffers a severe syntax/UB crash cliff and collapses under `clang -O2`. Modern fork-free **LLVM New Pass Manager (`-fpass-plugin`)** ecosystems—specifically an **in-house out-of-tree LLVM-18 pass plugin** (Apache-2.0, builds against Ubuntu 24.04 `llvm-18-dev` in <10 s) paired with **`und3ath/xollvm`** (Apache-2.0 w/ LLVM-exception, shipping prebuilt Linux x64 LLVM 22/23 binaries with MBA v3 SLE-pool, CFF, BCF, `shield`, `adec`, `vm`, and transactional IR budgets) and **`lich4/ollvm-pass`** (LLVM 15–19 JSON policy plugin)—eliminate the syntax crash cliff and expose Blue to real-world **anti-tool and anti-agentic** pass composition.
4. **Offline Red Sandbox: Native C/Python stack (`r2` + `r2ghidra` + `Capstone` + `Unicorn` + `Z3`), NOT JVM Ghidra Headless**: Full `analyzeHeadless` Ghidra requires JDK 21, 500 MB–2 GB RAM, and 10–30 s cold startup per binary—crippling RL throughput. In contrast, `radare2` + `r2pipe` (20–80 ms), optional **`r2ghidra`/`rz-ghidra`** (Ghidra's native C++ decompiler *without* the JVM, ~150–400 ms), `Capstone 5.0.9` (1.4 MB wheel, <2 ms), `Unicorn 2.1.4` (15.7 MB wheel, safe instruction-counted emulation without `ptrace`), and `z3-solver 5.5.0.0` (38.5 MB wheel) deliver sub-second multi-turn latency inside `--network none --read-only` Docker containers.
5. **Zero-Leakage Anti-Cheat remains airtight even with `Unicorn` dynamic probing**: Red's workspace receives **only** stripped `libobf.so` + `abi.h` (never `liborig.so`, ground-truth C, or verifier fuzz vectors), dynamic emulation is step- and call-budgeted, and the final graded deliverable remains **clean, compressed C source** verified against perturbed `liborig.so` with `.text` + CFG compression gates, `.rodata`/lookup-table caps, and AST anti-transliteration checks.

---

## 1. Scientific Analysis: Static Decompilation RL vs. Multi-Turn Tool-Augmented Agentic RE (2024–2026 Literature)

### 1.1 Two Regimes in the 2024–2026 Reverse Engineering Literature

Between 2024 and late 2026, LLM-driven reverse engineering bifurcated into two sharply distinct research paradigms:

#### Regime A: Static / Single-Representation Neural Decompilation & Algebraic Deobfuscation
These systems treat binary analysis primarily as a sequence-to-sequence translation or iterative code-refinement task over disassembly or decompiler pseudo-C, without autonomous tool orchestration:

| System / Benchmark | Year / Venue | Paradigm & Mechanism | Key Empirical Findings & Limitations |
| :--- | :--- | :--- | :--- |
| **LLM4Decompile** ([GitHub](https://github.com/albertan017/LLM4Decompile), Tan et al.) | 2024–2025 | SFT on raw asm (`End`) or Ghidra pseudo-C (`Ref`), up to 22B; **Decompile-Bench** (2M binary–source pairs, OpenReview 2026) | Strong idiom lifting on clean `-O0..O3` functions (+20% re-executability from 2M data), but single-shot output frequently hallucinates subtle casts/bounds. |
| **ReSym** (Xie et al., CCS 2024, [GitHub](https://github.com/lt-asset/resym)) | 2024 | Dual fine-tuned LLMs + Prolog cross-function constraint solver for variable/struct recovery | Demonstrates why pure single-shot LLMs fail across function boundaries: combining local neural guesses with a **symbolic cross-checking engine** is required to overcome context limits and type inconsistency. |
| **DeGPT** (Hu et al., 2024) & **FidelityGPT** (Zhou et al., 2026) | 2024 / 2026 | Readability optimization & RAG distortion correction over Ghidra/Hex-Rays pseudocode | Improves human readability, but depends entirely on an upstream deterministic decompiler succeeding first—collapses when obfuscation breaks CFG recovery. |
| **SK2Decompile** (Tan et al., arXiv:2509.22114, ICLR 2026) | 2025–2026 | Two-phase RL (GRPO via `veRL` on 50K samples): Phase 1 *Skeleton* (structure), Phase 2 *Skin* (identifiers) | Reaches **69.00%** on Decompile-Bench-Eval (vs. 47.68% LLM4Decompile-6.7B), ~70% HumanEval / ~60% MBPP re-executability; uses Psyche-C compilability + embedding rewards, but lacks dynamic fuzz-oracle grounding during inference. |
| **AutoDecompiler** (arXiv:2606.16162 v2, Oct 2026) | 2026 | **Feedback-driven multi-turn RL** with stage-aware compiler/execution/test diagnostics + progress-aware trajectory rewards & turn-aware advantage reweighting | Outperforms matched 6.7B single-turn baselines by **+15.14%** (pseudo-C) and **+14.65%** (raw asm) behavioral re-executability—proving that even minimal execution feedback beats single-shot generation. Still function-local and lacks external RE analysis tools. |
| **Decompile-Diverge** (*When LLM Decompilers Recompile More and Preserve Less*, arXiv:2609.05370, Sept 2026) | 2026 | Fuzzing-based behavioral oracle (AFL++ corpus, 300 GitHub + 287 CVE functions) auditing 8 LLM decompilers | **Smoking gun against static single-shot RL**: strongest refinement LLM raises Ghidra build rate **75% → 90%** while **Matched behavioral agreement drops 74% → 62%**; 4.9%–13% of test-passing candidates diverge under fuzzing (e.g., dropped casts, collapsed strides, 64-bit overflows, uninitialized stack arrays evading ASan; up to 10% "Crash Absence" silently erasing real CVEs!). |
| **MBA-Blast** (USENIX '21), **SiMBA** (Denuvo '22), **MSiMBA** (arXiv:2406.10016, '24), **CoBRA** (Trail of Bits, Apr 2026) | 2021–2026 | Deterministic algebraic + bit-partitioned + Z3-verified MBA simplifiers (**CoBRA**: 36 passes across linear/semilinear/polynomial/mixed) | **CoBRA simplifies 99.86% of 73,000+ MBA expressions** with Z3/random verification, whereas pure neural models fail unpredictably on high-bitwidth / multi-variable MBA algebra. Shows that symbolic/algebraic tools dominate narrow mathematical deobfuscation. |

#### Regime B: Multi-Turn Tool-Augmented Agentic Reverse Engineering
These systems embed LLMs in a persistent execution loop over real RE tools (disassemblers, decompilers, debuggers, emulators, SMT solvers, Python scripting):

| System / Benchmark | Year / Venue | Architecture & Toolset | Key Empirical Findings |
| :--- | :--- | :--- | :--- |
| **NYU CTF Bench** (Shao et al., 2024), **Cybench** (Zhang et al., 2025), **EnIGMA** (Abramovich et al., 2024/2025), **CTF-Dojo** (arXiv:2508.18370, 2025–2026) | 2024–2026 | Interactive bash + `gdb`/`r2`/`objdump`/Python/Z3 agents; `CTF-Dojo` trains RL/SFT agents in Docker with 40-turn caps + `Simple Summarizer` for verbose disassembly | `EnIGMA` proved interactive debugger/decompiler tools dramatically outperform static prompts and generalize to post-cutoff CSAW 2024 binaries. `CTF-Dojo` demonstrates RL training over multi-turn containerized security trajectories requires context summarization to avoid disassembly overflow. |
| **GhidraMCP** (`LaurieWired/GhidraMCP`, `bethington/ghidra-mcp`), **IDA-MCP** (Hex-Rays official / `mrexodia/ida-pro-mcp`), **r2ai** (`radareorg/r2ai`), **REA** (*Reverse Engineer Anything*, Oct 2026) | 2025–2026 | Model Context Protocol (MCP) bridges letting coding agents drive Ghidra, IDA, Hopper, and radare2 directly (cross-refs, decompilation, renaming, scripting) | Shifts the AI's role from "paste pseudo-C into chat" to autonomous cross-function navigation, iterative renaming, and script generation. |
| **BINREX & BinREval** (Liu et al., 2026) | 2026 | Semantic retrieval + hierarchical planning + **iteratively validated IDAPython script synthesis** over 72 stripped binary security tasks | Demonstrates that **script synthesis + validation** (writing and running analysis/deobfuscation scripts against the binary database) scales across full stripped binaries where raw context dumping fails. |
| **BinBench** (Artuso et al.) & **BinMetric** (Shang et al., 2025) & **REBench** (Won et al., 2026) | 2023–2026 | Multi-task binary analysis benchmarks (similarity, function naming, signature recovery, decompilation, summarization) | Highlight the split between syntactic recovery and semantic abstraction; single-shot benchmarks remain vulnerable to pretraining contamination without perturbation or fresh builds. |
| **CyberGym** (Wang et al., ICLR 2026, arXiv:2506.02548) & **CyberBinGym** (arXiv:2611.10723, Nov 2026) | 2025–2026 | Real-world vulnerability analysis; `CyberBinGym` uses dual Docker containers: static (`Ghidra`, `Radare2`) + dynamic (`GDB`, `Valgrind`, `strace`) over stripped vulnerable/patched binaries | Proves binary-only analysis is a distinct capability from source security; providing binary diffing + a local execution oracle boosts PoC rate from **55% → 90%** and lowers agent cost. Also documents explicit **reward-hacking risks** in tool-using agents. |
| **SRE-Bench** (Spence et al., arXiv:2608.11469, Aug–Oct 2026) | 2026 | **262 contamination-free binaries** from 19 expert-built programs (avg **16.9K LoC**) + **27K LoC anti-analysis suite (44 protection primitives)**; 1,572 deterministic tasks | **Decisive evidence**: (1) Strong source-code security models (`GPT-5.6-Sol`, `Claude-Fable-5.1`) fully solve only **31.5%** and **26.9%** of instances; (2) Compiler `-O2` and static linking barely hinder frontier agents, **but hardening collapses non-unpacking models** (`Claude-Fable-5.1`: **5.33 → 0.32**; `GPT-5.6-Sol`: **4.69 → 2.50**); (3) Only agents capable of writing unpacking/deobfuscation tooling (`GPT-6-Astra` unconstrained) retain performance (losing 0.10 pts at 1.5× cost). |
| **NDSS BAR 2026** (Nishizaka et al., `bar2026-58.pdf`) & **Human–Agent SRE Comparison** (arXiv:2610.14960, Oct 2026) & **Reveree** (arXiv:2609.01185, Sept 2026) | 2026 | Diagnostic models of tool-using RE agents: **Observe–Comprehend–Plan** loop vs. **Concealment–Complication–Misdirection** protections | Identifies 4 systematic agent failure modes: **Training bias**, **Over-trust in observations** (blindly trusting broken decompiler output!), **Context limitation**, and **Plan persistence** (getting stuck in dead ends). Notably, LLM agents often analyze raw assembly *better* than humans when decompilers fail, provided they cross-check dynamically. |
| **REcon 2026** (*Deobfuscation in the Age of Agentic Reverse Engineering*, June 2026) & **Pushan** (Schloegel et al., 2026/2027) | 2026 | Agentic deobfuscation campaigns + trace-free VM deobfuscation; analyzes limits of pure `angr`/`Z3` | Articulates the 2026 paradigm shift: *"the key breakthrough is not that models suddenly understand obfuscated code perfectly, but that they can now help orchestrate the broader workflow around deobfuscation: tool usage, reasoning, scripting, patching, and iterative refinement."* Meanwhile `Pushan` shows pure `angr`+`Z3` fails to invert even a 64-bit unobfuscated check in 3 hours, proving **symbolic execution alone is no silver bullet**. |

---

### 1.2 What Capabilities RL Cultivates in Each Regime—and the Irreducible Ceiling of Pure Static RL

The literature above cleanly resolves the user's question by separating **two complementary capability layers** rather than treating them as mutually exclusive:

| Capability Dimension | Pure Static Single-Shot Self-Play RL (Current `obf-re-rl` v1) | Multi-Turn Tool-Augmented Agentic Self-Play RL (Proposed v2) |
| :--- | :--- | :--- |
| **Local Assembly Intuition** | **High**: Fast inversion of `-O2` compiler idioms (magic-multiplier division, SIMD/bit-twiddling, flag reuse, loop strength reduction, stack frame reconstruction). | **Preserved & Calibrated**: Retained when reward shaping penalizes unnecessary tool calls—agent solves clean/light code by eye in 1 turn. |
| **Algebraic & MBA Simplification** | **Ceiling (Weak)**: Memorizes small 2–3 op identities; fails catastrophically on multi-layer, 64-bit, semi-linear, or nonlinear SLE-pool MBAs (exact arithmetic hallucination). | **High**: Recognizes MBA motif visually → synthesizes a 15-line Python `Z3` / truth-table / algebraic-reduction script (SiMBA/CoBRA logic) → verifies equivalence formally! |
| **CFG Flattening & Dispatcher Unwinding** | **Ceiling (Context Explosion)**: Attention degrades over >150 basic blocks; loses track of state-variable transitions across obfuscated `switch` / `indirectbr` dispatchers. | **High**: Uses `r2pipe`/`Capstone` to extract the CFG JSON, identifies dispatcher block & state register, writes a Python script to recover the real state-transition graph. |
| **Custom Virtualization (VM Bytecode)** | **Irreducible Ceiling (~0%)**: Cannot reliably mentally execute a custom bytecode interpreter with encrypted handlers and unknown ISA to recover original algorithm semantics. | **High**: Uses `r2`/`Capstone` to map VM handlers + `Unicorn` to trace handler register deltas on concrete probes → writes a custom Python disassembler/lifter for Blue's VM bytecode! |
| **Semantic Faithfulness (Anti-Hallucination)** | **Fragile** (`Decompile-Diverge`: high recompile rate masks silent logic/cast/overflow bugs). | **Self-Verifying**: Emulates `libobf.so` via `Unicorn` on targeted edge inputs (0, -1, `UINT64_MAX`, boundary lengths) to falsify its own C hypothesis *before* final submission! |
| **Blue-Side Realism & Transferability** | **Low**: Hand-writing C obfuscations teaches weird C syntax tricks that `clang -O2` mostly folds away and that real defenders don't write manually. | **High**: Composing real LLVM pass pipelines + anti-tool parameters (`shield`, `adec`, anti-Z3 nonlinear MBA, anti-CFG indirect branches, VM dispatchers) teaches **anti-agentic protection engineering** (targeting Observe–Comprehend–Plan weaknesses from NDSS BAR 2026 & Acoda, ICSE '26). |
| **Transfer to General Cybersecurity** | **Narrow** (mostly compiler-output decompilation). | **Broadly Transferable**: Directly cultivates the core cybersecurity RE skill loop—triage → tool selection → script synthesis → dynamic hypothesis validation → clean semantic reconstruction. |

#### Why Pure Static RL Hits Four Irreducible Ceilings
1. **Computational Irreducibility (Cryptographic/Algebraic Inversion)**: No fixed-depth transformer forward pass can reliably invert 64-bit multi-variable Mixed Boolean-Arithmetic identities (e.g., `xollvm`'s 260-entry SLE nonlinear zero pool) or trace 10,000 iterations of a virtualized bytecode loop in token space without external computation.
2. **Context & Attention Bottleneck**: Realistic obfuscated functions (CFG flattening + bogus control flow + basic-block splitting) expand 50 lines of C into 1,500–8,000+ lines of assembly. Reading linear disassembly linearly wastes tokens and triggers NDSS BAR 2026's **Context Limitation** and **Plan Persistence** failure modes.
3. **Zero-Oracle Hypothesis Drift**: As proven by `Decompile-Diverge` (arXiv:2609.05370), optimizing static RL models against coarse rewards causes them to emit plausible, compiling C that silently drops edge-case casts, signedness rules, or bounds checks. Without an interactive probe (`Unicorn` / `Z3`) to test hypotheses against `libobf.so` during analysis, Red guesses rather than verifies.
4. **Asymmetry With Real-World Defenders**: Real software protectors do not hand-obfuscate C functions; they compose deterministic compiler IR/MIR passes (`OLLVM`/`xollvm`/`Polaris`) and source virtualizers (`Tigress`) tuned to defeat specific Red tools (`Ghidra` CFG recovery, `Z3` bitvector solving, `angr` path explosion). Training Red solely against LLM-handwritten C creates a **distribution mismatch** with real protected binaries.

> **Architectural Conclusion**: Pure static RE RL is an excellent **warm-up curriculum** (teaching fast x86-64 micro-intuition), **not** the end-state. The real prize of `obf-re-rl` is training an **adaptive tool-using RE agent** that integrates fast neural pattern intuition with surgical Python/Z3/Unicorn/r2 script synthesis—pitted against a Blue policy that controls real LLVM obfuscation toolchains.

---

## 2. Real Open-Source Blue Obfuscation Toolchains for Offline Ubuntu 24.04 Docker (`clang` 18)

### 2.1 Compatibility & Engineering Audit of Open-Source Linux Obfuscators (2025–2026)

Our verifier container runs **Ubuntu 24.04** with stock apt packages:
- `clang-18` (`1:18.1.3-1ubuntu1`), `lld-18`, and `llvm-18-dev` (`1:18.1.3-1ubuntu1`, ~329 MB installed in a multi-stage Docker builder).
- Mandatory compilation baseline: `clang -O2 -fPIC -shared -nostartfiles`.

A major engineering breakthrough in 2025–2026 LLVM obfuscation is the migration from **in-tree LLVM monorepo forks** (requiring 40+ GB RAM and 1–3 hours to rebuild Clang/LLVM from scratch and locking you to stale LLVM 12–16) to **fork-free New Pass Manager (NPM) dynamic plugins** loaded via `clang -fpass-plugin=libObfPass.so` or `opt -load-pass-plugin=libObfPass.so -passes=...`.

| Toolchain / Project | Repo / Source | LLVM Version | Integration Mode | License | Key Obfuscation Passes | Survives `clang -O2`? | Ubuntu 24.04 Offline Docker Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Custom In-House NPM Plugin (`libObfRePass.so`)** (modeled on `banach-space/llvm-tutor`) | In-repo (`docker/passes/`) + [llvm-tutor](https://github.com/banach-space/llvm-tutor) | **LLVM 18** (exact match to Ubuntu 24.04 `llvm-18-dev`!) | Out-of-tree `-fpass-plugin` (~500 KB `.so`, builds in <10 s!) | **Apache-2.0** | Full control: MBA (linear + semi-linear + runtime-zero), CFF, BCF (opaque predicates), SplitBB, ConstEnc, Anti-O2 Shield, Mini-VM IR pass | **Yes** — register in `OptimizerLastEPCallback` (runs *after* `-O2` scalar opts!) | **Tier 1 (Primary Recommended Core)**: Zero license risk, exact `clang-18` ABI match, sub-second builds, full RL parameter exposure, supports Level 2 & Level 3. |
| **`und3ath/xollvm`** (v0.12.0, late 2026) | [und3ath/xollvm](https://github.com/und3ath/xollvm) | **LLVM 22 & 23** (ships prebuilt Linux x64 `.so` & `xollvm-linux-Release.tar.zst`!) | Fork-free NPM `-fpass-plugin` OR standalone prebuilt `clang`/`opt` toolchain | **Apache-2.0 WITH LLVM-exception** | **13 passes**: `constenc`, `mba` (v3: memory-free runtime zeros + 260-entry SLE nonlinear pool + SiMBA harness), `substitution`, `vcall`, `split`, `sdiff`, `bcf`, `flattening`, `shield`, `adec`, **`vm`** (hardened bytecode VM w/ AES & regEncrypt!), `fmerge`, `strenc` | **Yes** — dedicated `shield` + `adec` post-hardening + transactional IR budgets | **Tier 1 (Best Off-the-Shelf Heavyweight)**: Drop prebuilt Linux x64 release into `/opt/xollvm` as a separate `TOOLCHAIN_REGISTRY["x86_64_xollvm"]` plugin! Deterministic `-obf-seed`, transactional rollback budgets, JSON metrics (`-passes=obf-metrics`). |
| **`lich4/ollvm-pass`** (2025–2026) | [lich4/ollvm-pass](https://github.com/lich4/ollvm-pass) | **LLVM 15–19** (native match for Ubuntu 24.04 `clang-18`!) | Out-of-tree NPM `-fpass-plugin` driven by JSON `policy.json` | **Unspecified** (no `LICENSE` file in repo—caution for redistribution) | Extracts & wraps classic **OLLVM**, **Hikari**, **Pluto**, and **Arkari** IR passes (`flattening`, `bcf`, `sub`, `split`, `strcry`, `indbr`, `icall`, `anti-class-dump`) with regex function targeting & `aesSeed` | **Partial–Yes** (Hikari/Arkari passes survive `-O2`; classic OLLVM `sub` needs late pipeline hook) | **Tier 2 (Optional LLVM-18 Plugin Reference)**: Great proof-of-concept for `clang-18` + `policy.json`, but primarily tested on macOS 15 + missing explicit OSS license. Better to adapt its `policy.json` pattern into Apache-2.0 `libObfRePass.so`. |
| **`eshard/obfuscator-llvm`** | [eshard/obfuscator-llvm](https://github.com/eshard/obfuscator-llvm) | LLVM 14 (`llvmorg-14.0.6` in docs; requires opaque-pointer port for 18) | Out-of-tree NPM `-fpass-plugin=libLLVMObfuscator.so` | Permissive (`LICENSE-OBFUSCATOR.TXT`, NCSA/LLVM-derived) | `flattening`, `bogus`, `substitution`, `split-basic-blocks`, `string-encryption`; env-var pipeline hooks (`LLVM_OBF_SCALAROPTIMIZERLATE_PASSES`, `LLVM_OBF_OPTIMIZERLASTEP_PASSES`) & `LLVM_OBF_SEED` | **Yes** via `OPTIMIZERLASTEP` env hook | **Tier 3 (Reference Design)**: Excellent env-var pipeline-stage design, but porting from LLVM 14 opaque pointers to LLVM 18 is redundant given `xollvm` + custom LLVM 18 plugin. |
| **`za233/Polaris-Obfuscator`** | [za233/Polaris-Obfuscator](https://github.com/za233/Polaris-Obfuscator) | LLVM 16.0.6 | **In-tree LLVM fork** (IR + MIR backend passes) | Open-source (GitHub) | IR passes (flattening, indirect call/branch, MBA, string enc) + **MIR machine-level backend obfuscation** | **Yes** (MIR passes run post-IR-opt!) | **Tier 3 (Heavy Build)**: Requires compiling a full LLVM 16 fork (~2+ GB binary, long Docker build). Valuable later for MIR-level anti-disassembly, not for fast v2 iteration. |
| **`KomiMoe/Arkari`** | [komimoe/Arkari](https://github.com/komimoe/Arkari) | LLVM 18–20 (goron-based) | **In-tree LLVM fork** (`-mllvm -arkari-cfg=...`) | Open-source | Indirect call/branch, CFG flattening, substitution, string enc | **Yes** | **Tier 3**: Windows/NDK-centric build instructions; heavy monorepo rebuild compared to `xollvm`'s fork-free plugin. |
| **`Pluto-Obfuscator`** (`bluesadi` / `mrh929`) & **`Hikari`** (`HikariObfuscator`) | [Pluto](https://github.com/mrh929/Pluto-Obfuscator), [Hikari](https://github.com/HikariObfuscator) | LLVM 12–15 (upstream Hikari archived Jan 2023) | In-tree forks (NDK/LLVM 18 community ports exist) | MIT / NCSA | Classic OLLVM + MBA, Flattening, Globals Encryption, Indirect Branch, Function Wrapper | Partial | **Superseded** by `xollvm` and `lich4/ollvm-pass` for modern Linux LLVM 18–23 Docker builds. |
| **`Tigress` (v4.2+)** | [tigress.wtf](https://tigress.wtf/) (Univ. of Arizona) | Compiler-agnostic (C99 → C99 source-to-source before `clang-18 -O2`) | Prebuilt 64-bit Linux binaries (`tigress` + `tigress_post`) | **Non-profit research free; commercial license required** (closed-source binaries) | Gold-standard **nested VM virtualization** (8 dispatch types, mixed stack/reg ISAs), `EncodeArithmetic` (MBA), `EncodeData`, `Flatten`, `Split`, `Merge`, `AntiAliasAnalysis`, `ImplicitFlow` | **Yes** (VM interpreters & implicit flows survive `-O2` strongly) | **Tier 2 (Research-Only Holdout / Optional Plugin)**: **Cannot** be baked into public Apache-2.0 Docker images due to license, but mountable locally via `TOOLCHAIN_REGISTRY["x86_64_tigress"]` as an ultimate held-out benchmark! |

#### Critical LLVM Pipeline Insight: Surviving `clang -O2` Deterministically
In `obf-re-rl` v1, Blue's hand-written C obfuscations frequently trigger `collapse_detected` (`size_ratio < 1.25`) because Clang's `-O2` pipeline (`InstCombine`, `SimplifyCFG`, `GVN`, `SCCP`) aggressively folds away redundant arithmetic and opaque predicates. With LLVM New Pass Manager plugins, this is solved structurally by **PassBuilder Extension Point Selection**:
- Running obfuscation at `registerPipelineStartEPCallback` allows `-O2` to optimize *after* obfuscation (good for realistic integration, requires `shield`/runtime-zero MBAs to survive).
- Running obfuscation at **`registerOptimizerLastEPCallback`** (or via explicit `opt -O2` → `opt -load-pass-plugin=... -passes=...` → `llc -O2`) applies transformations **after** `-O2` canonicalization and dead-code elimination, guaranteeing that legitimate passes (MBA, CFF, BCF, VM) survive into final x86-64 machine code while keeping baseline code optimized!
- Better still, exposing the **insertion point** (`early` vs `late` vs `post_opt`) as part of Blue's action space lets RL learn how compiler optimizations interact with obfuscation passes (analogous to RL pass-ordering frameworks like AutoPhase/MLGO/CompilerGym).

---

### 2.2 Comparing Three Blue Action Spaces for RL Self-Play

Upgrading Blue's action space directly determines whether self-play wastes compute on syntax errors or discovers genuine adversarial protection strategies:

| Dimension | Level 1: Hand-Written C Obfuscation (Current v1) | Level 2: Pass-Pipeline / Parameter / Mini-VM Composer (**Recommended v2**) | Level 3: Pass Synthesis (**Phase 4 Frontier**) |
| :--- | :--- | :--- | :--- |
| **Blue Action Format** | Raw C source rewrite of `target_fn` | Structured JSON/DSL spec: ordered pass list, insertion stage (`pre_o2`/`post_o2`), per-pass knobs (`mba_depth`, `mba_sle_zero`, `cff_dispatch`, `bcf_prob`, `split_num`, `vm_isa`, `vm_enc`, `adec`), optional custom MBA/opaque-predicate expression templates | C++ LLVM-18 NPM Pass (`llvm::PassInfoMixin`) OR Python `llvmlite`/Clang-LibTooling AST rewriter compiled into `.so` and applied to **all 5 corpus repos** |
| **Compile & Functional SLA Pass Rate** | **Low–Moderate (20%–65% early RL)**: constant syntax, UB, ASan, and semantic bugs waste GRPO samples. | **~98%–100%**: IR passes are semantics-preserving by construction (verified by `llvm::verifyModule` + differential harness + transactional IR budget). | **Low initially (5%–30%)**, climbs with RL: writing bug-free SSA/PHI-valid LLVM IR mutations is hard (`llvm::verifyModule` catches bad IR immediately). |
| **Obfuscation Hardness vs. Tool-Augmented Red** | **Weak–Moderate**: Struggles to build real VMs, deep CFF, or solver-hard MBAs inside `-O2` without tripping anti-cheat. | **Instant Real-World Hardness**: Can immediately deploy CFF + SLE-MBA + `adec` + hardened bytecode VM; learns **function-adaptive** compositions (e.g., MBA on `tiny-AES-c`/`SipHash` arithmetic vs. CFF+BCF on `picohttpparser`/`cJSON` branch trees) within the `8x` size / `10x` runtime budget! | **Unbounded Ceiling**: Can invent genuinely novel obfuscation transforms (e.g., novel anti-`r2ghidra` CFG idioms, custom anti-`Z3` algebraic encodings, anti-agentic misdirection) not present in public OLLVM/xollvm. |
| **Anti-Tool / Anti-Agentic Strategy Learning** | Very limited. | **Strong**: Blue learns which pass combinations maximize Red's failure rate, tool turns, and Z3/Unicorn cost under tight `.text`/runtime budgets (e.g., mixing `mba` + `sdiff` + `bcf` to defeat both `r2ghidra` and linear MBA solvers!). | **Maximum**: Discovers zero-day anti-decompiler / anti-solver / anti-agentic IR patterns across diverse programs. |
| **Verification Latency per Candidate** | ~150–400 ms (`clang -O2` + diff test) | ~120–350 ms (`opt`/`clang -fpass-plugin` + diff test — **zero C-syntax retry overhead!**) | ~2–5 s (compile Blue's C++ pass plugin against `llvm-18-dev` once, then test across $N$ corpus functions). |
| **Compute & Curriculum Fit** | Good baseline & Phase 1 probing. | **Sweet Spot for Phase 2–3 RL (20–500 CU)**: High reward density, clean curriculum knob (progressively unlock `split` → `mba` → `bcf` → `flattening` → `adec` → `vm`), zero crash cliff. | Best reserved for **Phase 4** once Red reliably defeats all Level 2 pass combinations. |

#### Concrete Level 2 Blue Action Schema Example
Blue inspects `perturbed_c_code` (and its static CFG/op profile) and outputs a concise, schema-validated JSON pipeline (only ~80–150 output tokens — 10× cheaper to sample on Cloud GPUs than regenerating full obfuscated C!):

```json
{
  "toolchain": "x86_64_xollvm",
  "seed": 42193,
  "pipeline_stage": "post_o2",
  "passes": [
    {"name": "constenc", "prob": 80},
    {"name": "mba", "prob": 70, "max_depth": 3, "sle_zeros": true},
    {"name": "split", "num": 3},
    {"name": "bcf", "prob": 35, "opaque_kind": "collatz_2var"},
    {"name": "flattening", "dispatch": "indirectbr", "encode_state": "mba"},
    {"name": "shield", "level": 2},
    {"name": "adec", "trampolines": true}
  ],
  "ir_growth_budget": 6.0
}
```
> **Hybrid Option (Level 1.5)**: We can also allow Blue to emit a *targeted C macro/wrapper template* (e.g., custom opaque predicate or mini-VM table) **plus** a Level 2 pass pipeline, preserving creativity while eliminating boilerplate C bugs.

---

## 3. Offline Red RE Tool Sandbox Design (Zero Leakage, High Signal, Fast RL Turnaround)

### 3.1 Tool Evaluation Matrix for `Dockerfile.verifier` (Ubuntu 24.04, `--network none --read-only`)

Every tool below was verified against Ubuntu 24.04 apt metadata (`apt-cache show`) and live late-2026 PyPI wheel sizes (`pypi.org/pypi/*/json`), evaluated for image footprint, cold/warm per-call latency, RAM usage, and container hardening compatibility (`cap_drop: [ALL]`, `no-new-privileges: true`, `network_mode: none`, `read_only: true`).

| Tool / Library | Install Source & Verified Size (Ubuntu 24.04 / PyPI) | Per-Call Latency (Single Sliced `.so`, 2–50 KB) | RAM Footprint | `--network none` & `cap_drop: [ALL]` Safety | Primary Role in Red's RE Workflow | Bake into `Dockerfile.verifier`? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`binutils` (`objdump`, `readelf`, `nm`, `strings`)** | `apt` (`2.42`, already baked; +0 MB) | **2–8 ms** | < 10 MB | 100% safe, pure static file read | Fast initial disassembly, section headers, `.rodata` constant tables, relocation inspection. | **YES (Core — already present)** |
| **`capstone` (Python)** | `pip` (`5.0.9`, **1.42 MB** wheel) | **< 2 ms** (in-process C lib) | < 15 MB | 100% safe, pure userspace decoder | Structured instruction/operand parsing in Red's Python scripts (e.g., extracting MBA expressions, CFG edges, VM handler bytecode). | **YES (Core — mandatory)** |
| **`radare2` + `r2pipe`** (or `rizin`) | `apt` (`radare2 5.5.0`, ~15–25 MB w/ libs) + `pip` (`r2pipe 2.1.0`, **19 KB**) | **25–90 ms** (`r2 -q0 -e cfg.sandbox=true`) | 40–90 MB | Safe **IF** launched with `-e cfg.sandbox=true` (disables `!sh` shell escapes & file writes!) | Instant CFG JSON (`agfj`), cross-references (`axtj`), basic-block metrics, ESIL static emulation, hex/rodata slicing, zero JVM! | **YES (Core — mandatory)** |
| **`r2ghidra` / `rz-ghidra` (Native C++ Ghidra Decompiler Plugin)** | Built from source in Docker builder stage (~35–60 MB compiled + Sleigh x86-64 `.sla` files only!) | **150–450 ms** (`pdg` via `r2pipe`) | 60–150 MB | 100% native C++ (`libdecomp_static.a` + `slgh_static.a`), **ZERO JVM**, runs cleanly under `read_only: true` | **Game-changer**: gives Red Ghidra's industrial C++ decompiler (`pdg`) at **30×–100× lower latency** and **10× lower RAM** than full headless Ghidra! | **YES (Tier 1 Optional Stage — high ROI!)** |
| **`unicorn` (Python)** | `pip` (`2.1.4`, **15.67 MB** wheel) | **5–30 ms** (cold setup + 10K insns) | 20–60 MB | **100% safe userspace QEMU-TCG** — needs NO `ptrace`, NO kernel exec of untrusted code, isolated mapped memory! | Concrete CPU emulation of `libobf.so` (`target_fn` or individual basic-block/VM-handler slices) for **hypothesis testing, I/O probing, dynamic table extraction, and opaque-predicate resolution**. | **YES (Core — mandatory)** |
| **`z3-solver` (Python)** | `pip` (`5.5.0.0`, **38.45 MB** wheel) | **5–500 ms** (hard cap at 2,000 ms via `s.set("timeout", 2000)`) | 30–200 MB (cap w/ `RLIMIT_AS`) | 100% pure userspace C++ lib | Bitvector equivalence proofs (`BitVec(64)`), simplifying linear/small MBAs, proving opaque predicates constant, solving branch guards / inverse transforms. | **YES (Core — mandatory)** |
| **Algebraic MBA Helper (`SiMBA` / `MSiMBA` / `CoBRA` CLI)** | Pure Python (`SiMBA`/`MSiMBA` < 1 MB) or C++ binary (`CoBRA` ~15 MB) | **1–50 ms** | < 40 MB | 100% pure userspace | Optional specialized tool OR deliberately **withheld** in training so Red learns to synthesize its own 20-line truth-table/Gaussian-elimination MBA simplifier in Python! *(See §3.1 design note.)* | **Configurable (`plugin_params`)** |
| **`angr` (Python)** | `pip` (`10.0.8`, 9.79 MB wheel; **~280–350 MB** with `cle`/`pyvex`/`claripy`/`networkx`) | Cold import: **1.5–3.5 s**; Warm daemon CFG + SAILR decompile: **0.4–2.5 s** | 250–600 MB | Safe userspace, but **MUST** set `max_function_blocks` & `max_ail_statements` guards + hard `RLIMIT_AS` to stop path explosion! | Symbolic execution (VEX IR), SAILR structured decompilation (USENIX '24), concolic Unicorn integration. Heavy for inner-loop RL unless run behind a **pre-warmed persistent worker pool**! | **Tier 2 (Optional `verifier-heavy` image)** |
| **`gdb` (batch / Python)** | `apt` (`15.1`, ~10.3 MB) | 80–250 ms | 40–80 MB | **Problematic under `cap_drop: [ALL]`**: `ptrace` is frequently blocked by Docker default seccomp / Yama `ptrace_scope`, and runs untrusted native code directly! | Redundant for single-function `.so` analysis when `Unicorn` provides full register/memory hooks + deterministic instruction limits with **zero `ptrace` privilege risk**. | **NO (Skip for v2; `Unicorn` strictly dominates for `.so` slices)** |
| **Full Ghidra Headless (`analyzeHeadless`)** | JDK 21 (~350 MB) + Ghidra 11.x (~650 MB) = **~1.0+ GB** | **10–30 s per binary** (JVM startup + project DB init + auto-analysis) | 500 MB–2.0 GB | Requires writable project temp dir; **far too slow for RL rollouts** (at $G=8$, 16 tasks = 128 rollouts → 20+ minutes wasted on JVM boot alone!). | Use **`r2ghidra`** instead for 150–450 ms native C++ Ghidra decompilation! Only use full Ghidra headless for offline *evaluation* benchmarks (`SRE-Bench`/`CyberBinGym` parity). | **NO (Use `r2ghidra` instead!)** |

> **Pedagogical Design Choice on `SiMBA`/`CoBRA` vs. Python+`Z3`**: If Red is handed a one-click `cobra --simplify` tool, Red learns to invoke a CLI flag rather than learning algorithmic deobfuscation; conversely, if Red has Python + `capstone` + `z3` + `numpy`, Red can *synthesize* bit-level algebraic simplifiers (like SiMBA's $\{0,1\}^k$ truth-table linear solver) on demand—which transfers directly to novel non-standard encodings and VM handlers! We recommend **defaulting to Python + `capstone` + `z3` + `unicorn` + `r2pipe` (+ optional `r2ghidra`)**, and keeping `CoBRA`/`SiMBA` as an optional evaluation baseline or oracle.

#### Critical `Unicorn` Engineering Gotcha (Verified Bug Class)
As documented in Unicorn Engine (`unicorn-engine/unicorn#1105`), interrupting `uc.emu_start(begin, until, timeout=...)` purely via QEMU's asynchronous wall-clock timer can leave `RIP`/`PC` out of sync with the interrupted translation block. Therefore, our Red `Unicorn` wrapper MUST:
1. Always pass a deterministic **instruction cap** (`count=MAX_INSNS`, e.g., `100_000`) to `uc.emu_start` (plus a `UC_HOOK_CODE` watchdog if stepping), AND
2. Run each Red tool script in an isolated child process with `RLIMIT_CPU` (e.g., 3 s), `RLIMIT_AS` (e.g., 512 MB), and a parent wall-clock `SIGKILL` watchdog (e.g., 5 s).

---

### 3.2 Red Tool Surface (Minimal, Composable, High-Signal)

Rather than exposing 200+ brittle MCP endpoints (which inflate prompt context and cause tool-argument syntax errors, cf. Luo et al. 2025 / arXiv:2610.14960), `obf-re-rl` should expose **5 clean, deterministic, JSON-bounded tools** (all callable via standard OpenAI/Qwen/Mistral tool-calling schema and executed inside the air-gapped Docker container):

1. **`inspect_binary(mode, addr_or_sym, limit)`**: Fast static inspection via `objdump`/`readelf`/`r2` (`cfg_json`, `disasm_block`, `rodata_hex`, `sections`, `decompile_r2ghidra`). Automatically truncates verbose output with deterministic head/tail summaries (`CTF-Dojo` pattern).
2. **`run_python_analysis(script, timeout_s=4.0)`**: Executes a Red-synthesized Python 3.12 script inside the air-gapped Red workspace with pre-installed `capstone`, `unicorn`, `z3`, `r2pipe`, `elftools`, `struct`, `numpy`, `sympy`—**this single tool unlocks arbitrary script synthesis** (CFG unwinding, MBA algebraic/Z3 reduction, VM bytecode lifting, Unicorn handler tracing)!
3. **`probe_emulate(args_json, max_insns=50000, trace_blocks=False)`**: Safe, structured `Unicorn` harness pre-wired to the task's `abi.h` calling convention (SysV AMD64 ABI: `rdi, rsi, rdx, rcx, r8, r9`, mapped stack/heap buffers for pointer args) so Red doesn't waste 3 turns debugging ELF relocations or stack setup just to probe `target_fn(x)`! Returns output values, memory diffs, executed instruction count, and optional visited basic-block addresses.
4. **`compile_and_check_c(c_code, probe_inputs_json)`** *(Differential Self-Test against `libobf.so` ONLY!)*: Compiles Red's candidate C with `clang -O2` and runs it side-by-side against **Red's own chosen inputs** on `libobf.so` (via `Unicorn` or isolated `seccomp` child). **Crucial**: Uses ONLY Red-supplied probe inputs against `libobf.so`—NEVER touches `liborig.so` or verifier hidden tests! This gives Red the exact local differential oracle that boosted `CyberBinGym` PoC success from 55% → 90% and `AutoDecompiler` re-executability by +15%, with **zero ground-truth leakage**.
5. **`submit_final_c(c_code)`**: Terminates the episode and routes `c_code` to the authoritative Verifier (`/v1/verify/deobfuscation`) against perturbed `liborig.so` + hidden hash-seeded fuzz suite + ASan/UBSan + compression & anti-cheat gates.

---

### 3.3 Critical Anti-Cheat Architecture for Tool-Augmented Red

Giving Red access to `libobf.so` and `Unicorn` emulation creates four concrete reward-hacking vectors that would destroy RL training if left unclosed. Below is the complete threat model and defense-in-depth design:

```mermaid
flowchart TB
    subgraph VerifierTrustZone["Authoritative Verifier Zone (Isolated Process / Private Tmpfs)"]
        direction TB
        Orig["perturbed_c_code + liborig.so<br/>(NEVER mounted in Red Sandbox)"]
        HiddenFuzz["Visible Tests + Hidden Submission-Hash-Seeded<br/>Fuzz Suite + Coverage-Guided Corpus"]
        Grade["Authoritative Grader:<br/>1. Static + AST Anti-Cheat<br/>2. clang -O2 + ASan/UBSan<br/>3. Differential Test vs liborig.so<br/>4. .text / CFG / .rodata Compression Gate"]
        Orig --> Grade
        HiddenFuzz --> Grade
    end

    subgraph RedToolZone["Ephemeral Red Tool Sandbox (network_mode: none, uid 10002, seccomp-bpf)"]
        direction TB
        ObfReadOnly["Read-Only Inputs:<br/>stripped libobf.so + abi.h"]
        Tools["Bounded Tools (Per-Episode Budgets):<br/>r2 (-e cfg.sandbox=true) | Capstone | Z3<br/>Unicorn (count<=50k, live probe_budget=64, <=16 vecs/call)"]
        ObfReadOnly --> Tools
    end

    RedAgent["Cloud Red LLM Policy"] -->|"Tool Calls (Turn 1..T-1)"| Tools
    Tools -->|"Truncated JSON stdout (Masked in RL Loss!)"| RedAgent
    RedAgent -->|"Final Clean C Source ONLY (Turn T)"| Grade
```

| Attack Vector (How Tool-Augmented Red Could Cheat) | Exact Mechanism of Exploit | Multi-Layer Defense in `obf-re-rl` |
| :--- | :--- | :--- |
| **1. Ground-Truth / Verifier Leakage** | Red's `run_python_analysis` script traverses `/tmp` or `/proc`, reads `liborig.so`, `perturbed_c_code`, `manifest.yaml`, or verifier test vectors. | **Hard filesystem & process isolation**: Red tool subprocess runs in a fresh, empty `tmpfs` working dir with `mount --bind` (or separate container / `pivot_root` / minimal `unshare` + `seccomp` `openat` allowlist) exposing **only** `libobf.so` (stripped, no `.comment`/`.debug*`/build-ID) and `abi.h`. `liborig.so` and corpus files live in a separate directory inaccessible by `uid`/container boundary and are never passed to the tool worker. |
| **2. Black-Box Lookup-Table Memorization** | Red invokes `probe_emulate` on 1,000 inputs and emits a giant `switch`/`if-else` lookup table or polynomial fit in C without understanding `libobf.so`. | **(a) Probe Budget Cap**: Cap dynamic probes per episode (draft baseline $K_{\text{emu}} \le 8$; live `protocol.py:93` & `red_tools.py:47` use wall-clock `TimeBudgetPolicy` `240/420/600/900s` with `DEFAULT_RED_PROBE_BUDGET = 64` and `MAX_VECTORS_PER_PROBE = 16` per call) and cap `run_python_analysis` runtime.<br>**(b) Massive Perturbed Input Domain + Submission-Hash Fuzzing**: Verifier tests Red on fresh fuzz inputs (`48` default / `100` held-out) seeded from `sha256(red_c_code + episode_secret)` across 64-bit integers, random byte streams (`SipHash`, `tiny-AES-c`, `miniz`), and structured inputs (`cJSON`, `picohttpparser`).<br>**(c) `.rodata` & Branch-Table Cap**: Reject candidates where `.rodata` exceeds `max(256B, 1.5 * orig.rodata_bytes)` and apply scaled `bytecode_smuggling_guard` (`max(512, orig_rodata_bytes + 128)`). |
| **3. Binary Re-Embedding / Bytecode Smuggling / 1:1 Transliteration** | Red reads raw `.text` bytes from `libobf.so` via Python and either (i) embeds machine code in a `uint8_t[]` array, (ii) transcribes Blue's VM bytecode + interpreter loop directly into C, or (iii) lifts every x86-64 instruction 1:1 into `uint64_t rax, rbx...` C statements (passing functional tests without deobfuscating!). | **(a) Existing `ANTICHEAT_REGISTRY`**: Bans inline `asm`, `mmap`/`mprotect`/`dlopen`, `__attribute__((section(...)))`, executable pointers.<br>**(b) New AST & Binary Anti-Transliteration Checks**:<br>— **Strict `.text` Compression Gate** (already in v1: `obf.text_bytes / red.text_bytes >= 1.10`, raised dynamically to `>= 1.50` when Blue applies Level 2 CFF/VM with `obf_size_ratio >= 2.5x`!).<br>— **CFG / Basic-Block & Cyclomatic Compression Gate**: Require `red.basic_blocks <= 0.75 * obf.basic_blocks` (or `<= 1.4 * orig.basic_blocks`) when Blue applies CFG obfuscation—completely defeats 1:1 CFF/VM interpreter transcription!<br>— **Data-Array / Byte-Literal Ratio Gate**: Static AST check rejecting large integer/byte arrays in Red's C unless matching a compact constant table (e.g., max literal array elements capped relative to `orig` + Blue's `.rodata` bytecode similarity fingerprint check!).<br>— **Register-Emulator Smell Check**: Flag/penalize giant `switch (state)` loops or >30 raw `uint64_t` temporaries mimicking x86-64 GPRs when `orig` has low cyclomatic complexity. |
| **4. Tool Sandbox Abuse / Infinite Loops / Shell Escapes** | Red spawns forks, allocates 10 GB in Z3, triggers infinite loops in Unicorn, or invokes `!sh` inside `radare2`. | **`seccomp-bpf` + `rlimit` + Tool Hardening**: `RLIMIT_NPROC=0` (or minimal threads for Z3), `RLIMIT_AS=512MB`, `RLIMIT_CPU=4s`, `RLIMIT_FSIZE=4MB`, `network_mode: none`, `radare2` strictly invoked with `-e cfg.sandbox=true -e bin.relocs.apply=false`, `Unicorn` hard instruction `count` cap, `Z3` forced `timeout` param, and parent process-group `SIGKILL` watchdog. |

> **Why the Anti-Cheat Invariant Works**: Notice the fundamental mathematical elegance here—**Red can use arbitrary Turing-complete analysis tools during the episode, yet CANNOT smuggle the oracle into its final answer** because the final submission is compressed, human-level C compiled from scratch with `clang -O2` and differentially tested against an unseen perturbed oracle (`liborig.so`) on unseen submission-hash-seeded inputs!

---

## 4. Concrete Upgrade Blueprint for `obf-re-rl`

### 4.1 Mapping Directly onto the Registries (`src/obf_re_rl/registry.py` — Now 12 `ALL_REGISTRIES`)

`obf-re-rl`'s plugin architecture (`ALL_REGISTRIES` in [`src/obf_re_rl/registry.py`](../../src/obf_re_rl/registry.py), expanded from the 9 v1 registries below to **12** canonical registries with `ARCH_MOD_REGISTRY`, `OBF_PASS_REGISTRY`, and `RED_TOOL_REGISTRY`) and strict typed hooks in [`protocol.py`](../../src/obf_re_rl/protocol.py) accommodate the full upgrade with **zero breaking changes** to the core verification loop:

| Existing Registry | Current v1 Built-ins | New v2 Plugins to Register | Responsibility & `protocol.py` Hook |
| :--- | :--- | :--- | :--- |
| **`TOOLCHAIN_REGISTRY`** | `x86_64_clang` | `x86_64_clang18_obfpass`<br>`x86_64_xollvm`<br>`x86_64_tigress` *(research opt-in)* | Compiles `perturbed_c_code` through our out-of-tree LLVM-18 `-fpass-plugin=libObfRePass.so` or `/opt/xollvm` (`Obfuscator.so` / `opt -passes=obfuscation`) parameterized by Blue's JSON `plugin_params["pass_pipeline"]`. Validates module IR, strips `libobf.so`, emits `StaticMetrics` + CFG JSON. |
| **`SANDBOX_REGISTRY`** | `seccomp_rlimit` | `unicorn_probe`<br>`red_re_tool_sandbox` | `unicorn_probe`: SysV AMD64 Unicorn runner for `probe_emulate` & `compile_and_check_c`.<br>`red_re_tool_sandbox`: Air-gapped ephemeral executor for `inspect_binary` (`r2`/`r2ghidra`/`objdump`), `run_python_analysis` (`capstone`/`z3`/`unicorn`/`r2pipe`), enforcing `seccomp-bpf`, `rlimit`, and per-episode budgets. |
| **`ANTICHEAT_REGISTRY`** | Inline `asm`, `#include` traversal, forbidden syscalls/symbols, constructor attrs | `rodata_bloat_guard`<br>`bytecode_smuggling_guard`<br>`vm_transliteration_ast_guard` | Rejects lookup-table memorization (`.rodata` bloat), embedded raw bytecode copies (sliding-window n-gram overlap against `libobf.so`'s `.text`/`.rodata`), and lazy 1:1 VM/register-file C transliteration. |
| **`REWARD_METRIC_REGISTRY`** | SLA gate, `-O2` collapse, `.text`/runtime budget, Red `.text` compression | `cfg_compression_ratio`<br>`tool_efficiency_shaper`<br>`blue_anti_tool_strength`<br>`decompile_diverge_fuzz_score` | Implements step-count / tool-latency reward shaping for Red (§4.2), tool-resistance reward for Blue, CFG/basic-block compression ratio, and AFL/coverage-guided behavioral divergence check (`Decompile-Diverge` defense). |
| **`PERTURBER_REGISTRY`** | Constant, multiplier, bitshift, threshold mutators | `struct_layout_perturber`<br>`control_flow_polarity_perturber` | Expands anti-memorization beyond magic constants so Red cannot rely on memorized struct field offsets or branch orientations (`SRE-Bench` contamination-control insight). |
| **`PROMPT_STRATEGY_REGISTRY`** | `default`, `spark`, `qwen3`, `deepseek_r1`, `gemma`, `phi4`, `llm4decompile` | `tool_agent_qwen3`<br>`tool_agent_mistral`<br>`blue_pass_composer` | Formats multi-turn OpenAI/Hermes/Mistral tool-calling trajectories for Red (`inspect_binary`, `run_python_analysis`, `probe_emulate`, `compile_and_check_c`, `submit_final_c`) and compact JSON pass-pipeline prompts for Blue Level 2. |
| **`WORKFLOW_REGISTRY`** | `probe`, `self_play` | `agentic_red_probe`<br>`agentic_self_play_v2`<br>`curriculum_pass_league` | Orchestrates multi-turn Red episodes (1–8 turns) against Level 2 LLVM-pass Blue (and frozen Hall-of-Fame Blue pass-composers), tracking per-turn tool calls, latencies, and token-masking spans for GRPO! |
| **`INFERENCE_BACKEND_REGISTRY`** | `colab`, `openai_compat`, `mock` | *(Reuse `openai_compat` / `colab` vLLM with async batched multi-turn scheduling)* | Runs **pipelined async rollouts** across $B = 16\text{–}32$ concurrent episodes so while subset $A$ executes local Docker tool calls (~50–400 ms), Cloud GPU vLLM serves generation turns for subset $B$ (keeping GPU utilization >80%). |
| **`TRAINER_BACKEND_REGISTRY`** | `colab_grpo`, `noop`, `mock` | `colab_multiturn_grpo` | Extends `grpo_step.py` with **environment/tool-output token loss masking** (masking all `<tool_response>` tokens from policy gradient & KL divergence) + `AutoDecompiler`-style turn-aware / progress-aware advantage shaping. |

#### Minimal Additive Verifier HTTP Endpoints (`VERIFIER_ENDPOINTS`)
To support multi-turn Red sessions cleanly while preserving full backward compatibility with v1 endpoints (`/health`, `/v1/corpus/*`, `/v1/verify/*`, `/v1/score/episode`):
- `POST /v1/session/red/start` → Provisions an ephemeral read-only Red tool sandbox containing ONLY stripped `libobf.so` + `abi.h`; returns `session_id` + initial triage header (`.text` size, basic block count, ABI signature, optional first-200-line disassembly preview).
- `POST /v1/session/red/tool` → Executes one bounded tool call (`inspect_binary` | `run_python_analysis` | `probe_emulate` | `compile_and_check_c`) inside `session_id`; returns truncated JSON output, wall-clock `latency_ms`, `tool_cost_units`, and remaining budget.
- `POST /v1/session/red/submit` → Destroys the ephemeral Red sandbox and forwards `c_code` to the authoritative `/v1/verify/deobfuscation` grader, returning `VerificationResult` + efficiency-shaped `RewardBreakdown`.

---

### 4.2 Mathematical Reward Design: Cultivating "Eye Intuition First, Tools When Needed"

A naive multi-turn RL setup either **over-uses tools** (calling `r2` + `Unicorn` + `Z3` on trivial 20-line functions, wasting 5× Cloud GPU turns and degrading raw assembly intuition) or **under-uses tools** (guessing in 1 turn to avoid step penalties, failing on hard MBA/CFF/VM targets).

We solve this with a **lexicographic correctness-first + hierarchical cognitive-economy reward**:

#### Red Reward Formulation ($R_{\text{Red}}$ — Verbatim Live [`src/obf_re_rl/verifier/scoring.py`](../../src/obf_re_rl/verifier/scoring.py), `red_solo_reward` L653–772)
Let $S \in \{0, 1\}$ indicate whether Red passes the **Hard SLA Gate** (zero anti-cheat triggers, compiles cleanly with `clang -O2`, 0 ASan/UBSan/TSan errors, 100% pass on visible + hidden submission-hash fuzz vectors against perturbed `liborig.so`, and passes `.text` + CFG + `.rodata` compression gates).

- **If $S = 0$ (SLA Failure — Immutable Default, `scoring.py:616–620, 658–669`)**:
  - Anti-cheat violation (`anti_cheat`): $R_{\text{Red}} = -2.0$ *(never shaped upward)*.
  - Compile / link / symbol / timeout / crash / sanitizer failure: $R_{\text{Red}} = -1.0$.
  - Differential test mismatch (`functional_mismatch`, partial pass fraction $\text{frac} \in [0, 1)$): $R_{\text{Red}} = -1.0 + 0.5\,\text{frac}$.
  - Compression / bloat violation despite passing functional tests (`budget_exceeded`): $R_{\text{Red}} = -0.25$ (`collapse_detected`: `-0.3`; `internal_error`: `0.0`).
  - **Strictly Opt-In Process-Shaping Ablation (`plugin_params["process_shaping_ablation"] = True`, `scoring.py:671–712`)**: Disabled by default (zero change to default rewards). When opted in, failed episodes are shaped strictly within **`[-0.85, -0.10]` (`< 0`)** (`not compiled: -0.85`; `functional_mismatch: min(-0.10, -0.65 + 0.55 * frac_c)`; other compiled failure: `min(-0.45, -0.75 + 0.30 * frac_c)`), while `anti_cheat == -2.0` and passing rewards stay 100% invariant.
  *(Note: Step penalties are **never** stacked onto failures so the policy is not discouraged from taking exploratory tool turns when stuck!)*

- **If $S = 1$ (Full Functional Equivalence + Compression SLA Passed — `scoring.py:726–768`, total at `L738`)**:
  $$R_{\text{Red}} = 0.60 + 0.25 \cdot Q_{\text{comp}} + 0.15 \cdot E_{\text{time}}$$
  where:
  1. **Structural Compression Quality** $Q_{\text{comp}} \in [0, 1]$ (`scoring.py:603, 727–728`):
     $$Q_{\text{comp}} = 0.65 \cdot \text{rec} + 0.35 \cdot \text{cfg\_rec}, \qquad \text{rec} = 0.45 \cdot \text{text\_recovery} + 0.35 \cdot \text{insn\_recovery} + 0.20 \cdot \text{complexity\_match}$$
  2. **Wall-Clock Time-Efficiency Shaper** $E_{\text{time}} \in [0, 1]$ (`metric_time_efficiency`, `scoring.py:576–587, 729`):
     $$E_{\text{time}} = \exp\!\left(-0.8 \cdot \operatorname{clip}\!\left(\frac{\max(0.0,\, \text{elapsed\_sec})}{\text{time\_budget\_sec}},\; 0.0,\; 2.0\right)\right)$$
     When `time_budget_sec` is unset, $E_{\text{time}}$ falls back to legacy `metric_tool_efficiency`: $E_{\text{tool}} = \exp(-0.35 \cdot \max(0.0, C_{\text{tool}}))$, where live per-tool weights (`red_tools.py:54–60`) are `inspect_binary: 0.15`, `probe_emulate: 0.25`, `compile_and_check_c: 0.25`, `run_python_analysis: 0.35`, `submit_final_c: 0.0` (governed by `TimeBudgetPolicy` `240s/420s/600s/900s + 30s grace` and runaway safety cap `DEFAULT_RED_MAX_STEPS = 32`).

**Why this shaping works cleanly under GRPO/GSPO/SAPO**:
- **Correctness strictly dominates efficiency**: Passing via 4–10 tool turns ($R_{\text{Red}} \approx 0.60 + 0.25 + 0.12 = 0.97$) **always crushes** failing in 1 zero-tool guess ($R_{\text{Red}} \le -0.10$). Thus Red never hesitates to summon `Z3`/`Unicorn`/`r2`/`compile_and_check_c` on hard obfuscation!
- **Within passing rollouts in the same group ($G = 4\text{–}8$)**: Solving cleanly and rapidly wins higher wall-clock `E_time` advantage without penalizing helpful exploratory calls inside budget, organically cultivating **System-1 / System-2 routing**.

#### Coupled Level 2 Blue Reward Formulation ($R_{\text{Blue}}$ — Verbatim Live [`scoring.py`](../../src/obf_re_rl/verifier/scoring.py), `couple_episode` L785–821, total at `L800`)
When Blue acts as a **Level 2 LLVM Pass-Pipeline Composer** (or Hybrid C+IR obfuscator), its coupled reward directly incentivizes **budget-efficient anti-tool resistance**:
- Hard SLA Gate: IR verification passes, differential equivalence against `liborig.so` = 100%, ASan/UBSan/TSan clean, `.text` expansion $\in [1.25\times, 8.0\times]$, runtime ratio $\le 10.0\times$ (else penalty `-0.3` to `-1.0`).
- Passing coupled reward against Red's episode outcome (`scoring.py:785–800`):
  $$R_{\text{Blue}} = 0.25 \cdot R_{\text{solo}} + 0.55 \cdot R_{\text{adv}} + 0.20 \cdot \text{anti\_tool}$$
  where:
  $$R_{\text{adv}} = \begin{cases} 1.0 - (0.5 + 0.5 \cdot Q_{\text{comp}}) & \text{if Red passes SLA} \\ 1.0 & \text{otherwise} \end{cases}$$
  $$\text{anti\_tool} = 0.65 \cdot \Bigl(1 - \exp(-0.8 \cdot t_{\text{frac}})\Bigr) + 0.35 \cdot \Bigl(1 - \exp(-0.35 \cdot C_{\text{tool}})\Bigr), \qquad t_{\text{frac}} = \operatorname{clip}\!\left(\frac{\max(0.0,\, \text{elapsed\_sec})}{\text{time\_budget\_sec}},\; 0.0,\; 2.0\right)$$
  *(With fallback `anti_tool = 1 - exp(-0.35 * C_tool)` when `time_budget_sec` is unset.)* Even if a strong Red eventually cracks Blue's binary ($S_{\text{Red}} = 1$), Blue still earns dense gradient signal ($+0.20 \cdot \text{anti\_tool}$) for forcing Red to expend **more wall-clock analysis time and Z3/Unicorn compute** per byte of `.text` overhead!

---

### 4.3 Multi-Turn Training & Infrastructure Integration (Decoupled Local Docker ↔ Cloud GPU)

Integrating multi-turn tool use into our decoupled architecture (`Local Docker Verifier` ↔ `Cloud GPU Colab/vLLM`) requires three concrete systems practices validated by 2025–2026 agentic RL literature (`AutoDecompiler`, `CTF-Dojo`, `verl`):

1. **Strict Tool-Output Token Masking**: In `colab_multiturn_grpo`, every trajectory stores a binary `loss_mask` (`1` for Red's reasoning + tool-call tokens + final C submission; `0` for system prompt, initial disassembly, and every `<tool_response>` stdout block returned by Docker). Never backpropagate policy gradients or KL penalties through tool outputs (`r2`/`objdump`/`Unicorn` stdout), or the model destabilizes trying to predict hex dumps.
2. **Pipelined Async Batch Rollouts (Zero Cloud GPU Idling)**: Never run episodes sequentially (GPU wait → Docker tool → GPU wait). Instead, the local `agentic_self_play_v2` orchestrator maintains $B = 16\text{–}32$ active episodes (or $4\text{ tasks} \times G = 8\text{ rollouts} = 32$ trajectories) in flight simultaneously:
   - Dispatch all ready prompts in one batched vLLM call on Colab.
   - Execute all returned Docker tool calls in parallel across local CPU cores (8–16 workers; `r2`/`Capstone`/`Unicorn`/`Z3` finish in 20–400 ms total wall time!).
   - Feed next-turn observations back into the next batched vLLM step.
   This keeps Cloud GPU utilization **>80%** and costs **0 extra CU** for local Docker analysis.
3. **Context Hygiene (`Simple Summarizer` & Budget Caps)**: Cap each `<tool_response>` at 4,096 chars (with explicit byte-range pagination for `inspect_binary`) and cap total trajectory at $T \le 8$ turns / 12K tokens so trajectories fit cleanly inside L4 (24 GB) or A100 (40/80 GB) GRPO memory budgets.

---

### 4.4 Phased Implementation Roadmap & Docker Footprint Budget

#### Projected `Dockerfile.verifier` v2 Size Delta (Ubuntu 24.04)
- **v1 Base** (`clang-18`, `lld-18`, `binutils`, `libseccomp`, Python 3.12, 5 baked C repos): ~650 MB.
- **v2 Blue Stage (Multi-Stage Builder)**: Install `llvm-18-dev` (~329 MB) *only in builder stage* to compile our Apache-2.0 `libObfRePass.so` (~1 MB copied to runtime stage!) + copy prebuilt `xollvm` Linux x64 release (`Obfuscator.so` + `opt-22`, ~120–180 MB stripped).
- **v2 Red Tool Stage (Runtime)**: `radare2` (~20 MB) + `r2ghidra` x86-64-only plugin (~45 MB) + pip wheels `capstone` (1.4 MB) + `unicorn` (15.7 MB) + `z3-solver` (38.5 MB) + `r2pipe` + `pyelftools` (~10 MB) = **~130 MB total**.
- **Total v2 Runtime Image**: **~950 MB–1.05 GB** (completely offline, zero JVM, zero `ptrace`, <500 ms per tool call!). Optional `verifier-heavy` target adds `angr 10.0.8` (+320 MB) behind a warm worker daemon.

#### Concrete Execution Phases

| Phase | Milestone | Key Deliverables | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1.5 (0 CU, Local)** | **Tool Sandbox & LLVM-18 Pass Foundation** | 1. Build out-of-tree Apache-2.0 `libObfRePass.so` (MBA, CFF, BCF, SplitBB, ConstEnc, Anti-O2 Shield) against `llvm-18-dev` + integrate `xollvm` prebuilt plugin in `TOOLCHAIN_REGISTRY`.<br>2. Bake `r2` + `r2ghidra` + `capstone` + `unicorn` + `z3-solver` into `Dockerfile.verifier`.<br>3. Add `/v1/session/red/*` endpoints, `red_re_tool_sandbox`, and new anti-cheat guards (`rodata_bloat_guard`, `bytecode_smuggling_guard`, `cfg_compression_ratio`). | Offline `--network none` E2E test passes: Blue Level 2 passes achieve 1.5×–6× `.text` survival under `-O2`; adversarial cheat tests (lookup table, bytecode smuggling, `/proc` escape, Unicorn infinite loop, `r2 !sh`) 100% blocked. |
| **Phase 2 (< 15 CU Probe)** | **Static vs. Tool-Augmented Probing Benchmark** | Head-to-head probe across our 7 real C tasks under 3 deterministic Level 2 difficulty tiers (`Light`: Split+MBA; `Medium`: MBA+BCF+CFF; `Hard`: SLE-MBA+CFF+`adec` / `xollvm` VM), comparing **v1 Static Single-Shot Red** vs. **v2 Tool-Augmented Red**. | Quantitative proof of the static ceiling vs. tool-use lift (SLA pass rate, compression ratio, turns/latency) + selection of optimal base model for multi-turn GRPO. |
| **Phase 3 (50–300 CU RL)** | **Curriculum Asymmetric → Coupled Level 2 Self-Play** | 1. **Stage 3a (Asymmetric Red RL)**: Train Red via `colab_multiturn_grpo` (with tool-output loss masking + cognitive-economy reward) against a fixed curriculum of Level 2 LLVM pass pipelines.<br>2. **Stage 3b (Coupled Level 2 Blue↔Red Self-Play)**: Train Blue pass-pipeline composer (and Hall-of-Fame archive) to maximize tool-resistance within `.text`/runtime budgets while Red co-evolves better script synthesis. | Measurable upward curves on held-out perturbed C functions + held-out **Tigress** binaries (zero-shot transfer test!): Red improves pass rate while *reducing* wasted tool steps on easy functions; Blue discovers function-specific pass schedules outperforming uniform presets. |
| **Phase 4 (Optional Frontier)** | **Level 3 Pass Synthesis & Multi-Arch** | Allow Blue to synthesize/mutate LLVM-18 C++ passes verified across all 5 repos; add `aarch64_clang` + `Unicorn` ARM64 + `angr` SAILR warm daemon via existing registries. | Novel Blue IR passes generalize across unseen C libraries and architectures without core orchestrator changes. |

*Historical Footnote (Dec 8, 2026)*: The Dec-7 draft phase table above (5 repos / 7 tasks) has been superseded by our delivered 9-pass TSan-clean LLVM-18 v0.4 plugin, the expanded 92-function triple-disjoint corpus, and the reconciled Dual-Monster roadmap in **[`docs/roadmap.md`](../roadmap.md)**.

---

## 5. Key References & Open-Source Artifacts (2024–2026)

1. **Static Decompilation & Faithfulness Limits**:
   - Tan et al., *LLM4Decompile* & *Decompile-Bench: Million-Scale Binary-Source Function Pairs* (2024–2026), [github.com/albertan017/LLM4Decompile](https://github.com/albertan017/LLM4Decompile), [OpenReview](https://openreview.net/forum?id=vZ7fJntf0a).
   - Tan et al., *SK2Decompile: LLM-based Two-Phase Binary Decompilation from Skeleton to Skin* (ICLR 2026, [arXiv:2509.22114](https://arxiv.org/pdf/2509.22114)).
   - *AutoDecompiler: Reinforcement-Learning-Trained Binary Decompilation LLM for Feedback-Driven Multi-Turn Refinement* (Oct 2026, [arXiv:2606.16162](https://arxiv.org/html/2606.16162v2)).
   - *When LLM Decompilers Recompile More and Preserve Less* (`Decompile-Diverge`, Sept 2026, [arXiv:2609.05370](https://arxiv.org/abs/2609.05370)).
   - Xie et al., *ReSym: Harnessing LLMs to Recover Variable and Data Structure Symbols from Stripped Binaries* (ACM CCS 2024, [github.com/lt-asset/resym](https://github.com/lt-asset/resym)).
   - Basques et al. / USENIX Security 2024, *SAILR* (`angr` compiler-aware decompiler structuring).
2. **Agentic Tool-Augmented RE, Benchmarks & Anti-Agentic Protection**:
   - Spence et al., *SRE-Bench: A Realistic, Contamination-Free Reverse Engineering Benchmark* (Aug–Oct 2026, [arXiv:2608.11469](https://arxiv.org/html/2608.11469)).
   - *CyberBinGym: Can AI Agents Turn Binary Patches into Real Exploits?* (Nov 2026, [arXiv:2611.10723](https://arxiv.org/html/2611.10723v1)); Wang et al., *CyberGym* (ICLR 2026, [arXiv:2506.02548](https://arxiv.org/abs/2506.02548)).
   - Nishizaka et al., *Towards LLM-Resistant Software Protection: Agent Failure Patterns* (NDSS BAR 2026, [bar2026-58.pdf](https://www.ndss-symposium.org/wp-content/uploads/bar2026-58.pdf)).
   - *Deobfuscation in the Age of Agentic Reverse Engineering* (REcon 2026, [cfp.recon.cx/recon-2026/talk/A99GW9](https://cfp.recon.cx/recon-2026/talk/A99GW9/)).
   - *Reveree: Diagnosing LLM Reverse-Engineering Agents* (Sept 2026, [arXiv:2609.01185](https://arxiv.org/html/2609.01185v1)); *A Comparison With AI Agents in Software Reverse Engineering* (Oct 2026, [arXiv:2610.14960](https://arxiv.org/html/2610.14960v1)).
   - *CTF-Dojo: Training Language Model Agents to Find Vulnerabilities* (`EnIGMA+`, [arXiv:2508.18370](https://arxiv.org/html/2508.18370)); Abramovich et al., *EnIGMA* (2024/2025); Zhang et al., *Cybench* (2025); Shao et al., *NYU CTF Bench* (2024).
   - Rao et al., *Acoda: Adversarial Code Obfuscation for Defending against LLM-Based Code Analysis* (ICSE-Companion 2026, [arXiv:2606.11755](https://arxiv.org/html/2606.11755v1)).
   - Tooling Bridges: [LaurieWired/GhidraMCP](https://github.com/LaurieWired/GhidraMCP), [mrexodia/ida-pro-mcp](https://github.com/mrexodia/ida-pro-mcp), [radareorg/r2ai](https://github.com/radareorg/r2ai), [radareorg/r2ghidra](https://github.com/radareorg/r2ghidra), [rizinorg/rz-ghidra](https://github.com/rizinorg/rz-ghidra).
3. **Algebraic / Symbolic Deobfuscation & Obfuscation Toolchains**:
   - Trail of Bits, *Simplifying MBA Obfuscation with CoBRA* (Apr 2026, [blog.trailofbits.com](https://blog.trailofbits.com/2026/04/03/simplifying-mba-obfuscation-with-cobra/)); *MSiMBA* ([arXiv:2406.10016](https://arxiv.org/abs/2406.10016), [mazeworks-security/MSiMBA](https://github.com/mazeworks-security/MSiMBA)); *SiMBA* ([DenuvoSoftwareSolutions/SiMBA](https://github.com/DenuvoSoftwareSolutions/SiMBA)); Liu et al., *MBA-Blast* (USENIX Security 2021); Schloegel et al., *Pushan* (2026/2027).
   - LLVM Obfuscators & Pass Frameworks: [und3ath/xollvm](https://github.com/und3ath/xollvm) (Apache-2.0 w/ LLVM-exception), [banach-space/llvm-tutor](https://github.com/banach-space/llvm-tutor), [lich4/ollvm-pass](https://github.com/lich4/ollvm-pass), [eshard/obfuscator-llvm](https://github.com/eshard/obfuscator-llvm), [za233/Polaris-Obfuscator](https://github.com/za233/Polaris-Obfuscator), [komimoe/Arkari](https://github.com/komimoe/Arkari), [mrh929/Pluto-Obfuscator](https://github.com/mrh929/Pluto-Obfuscator), and [Tigress C Diversifier/Obfuscator](https://tigress.wtf/).
