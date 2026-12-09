"""Shared Pydantic v2 protocol schemas and HTTP API contracts for obf-re-rl.

Architectural invariant:
    Only model inference and optional GPU LoRA/GRPO updates run in the cloud.
    Corpus management, AST perturbation, clang compilation, symbol stripping,
    objdump disassembly, seccomp/rlimit differential .so verification, and
    reward scoring run inside the portable local Docker verifier service.

Extensibility:
    All schemas preserve strict validation (``extra="forbid"``) while providing
    explicit typed extension hooks (``target_arch``, ``representation``,
    ``task_mode``, ``toolchain``, ``sandbox_backend``, ``prompt_strategy``,
    ``trainer_backend``, ``workflow``, ``plugin_params``, and ``metadata``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Common type aliases
# ---------------------------------------------------------------------------

Role = Literal["blue", "red"]
VerificationStage = Literal["obfuscation", "deobfuscation"]
BackendKind = Literal["colab", "openai_compat", "mock"]
GPUTier = Literal[
    "T4",
    "L4",
    "G4",
    "A100",
    "A100_80GB",
    "H100",
    "LOCAL_CPU",
    "LOCAL_GPU",
    "EXTERNAL_API",
]
PrecisionDType = Literal["float16", "bfloat16", "float32", "auto"]
QuantizationMode = Literal[
    "none", "fp16", "bf16", "fp8", "int8", "nf4", "fp4", "mxfp4", "awq", "gptq"
]
RLAlgorithm = Literal[
    "grpo",
    "gspo",
    "dapo",
    "dr_grpo",
    "sapo",
    "seq_cispo",
    "sft",
    "dpo",
]
SUPPORTED_RL_ALGORITHMS: tuple[str, ...] = (
    "grpo",
    "gspo",
    "dapo",
    "dr_grpo",
    "sapo",
    "seq_cispo",
    "sft",
    "dpo",
)
ImportanceSamplingLevel = Literal["token", "sequence"]
CorpusSplit = Literal["train", "val", "final_held_out"]
ObfPassRegion = Literal["all", "non_loop", "loops_only", "entry_only"]
ObfPassStage = Literal["pre_o2", "optimizer_last"]
PipelineStage = Literal["pre_o2", "post_o2", "optimizer_last", "dual_stage"]
MAX_PIPELINE_STEPS: int = 12
SUPPORTED_OBF_PASSES: tuple[str, ...] = (
    "mba_sub",
    "const_enc",
    "bcf",
    "cff",
    "ind_br",
    "bb_split",
    "inst_sub",
    "opaque_loop",
    "stack_alias",
)
ARCH_MOD_REPORT_DETAIL_KEYS: tuple[str, ...] = (
    "logits_identity_verified",
    "prob_distribution_identity_verified",
    "max_logit_diff",
    "max_prob_diff",
    "new_token_prob_mass",
    "weights_sha256",
)
DifficultyTier = Literal["easy", "medium", "hard", "extreme"]
DEFAULT_RED_SESSION_TTL_SEC: float = 1800.0
DEFAULT_RED_MAX_STEPS: int = 32
DEFAULT_RED_PROBE_BUDGET: int = 64
DEFAULT_RED_SUBMIT_GRACE_SEC: float = 30.0
FailureCategory = Literal[
    "none",
    "anti_cheat",
    "compile_error",
    "link_error",
    "symbol_missing",
    "sandbox_timeout",
    "sandbox_crash",
    "sanitizer_error",
    "functional_mismatch",
    "budget_exceeded",
    "collapse_detected",
    "internal_error",
]


class ProtocolModel(BaseModel):
    """Base Pydantic v2 model with strict schema enforcement."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        validate_assignment=False,
    )


class TimeBudgetPolicy(ProtocolModel):
    """Difficulty-aware wall-clock time-budget policy for agentic Red RE sessions."""

    easy_sec: float = Field(default=240.0, gt=0.0)
    medium_sec: float = Field(default=420.0, gt=0.0)
    hard_sec: float = Field(default=600.0, gt=0.0)
    extreme_sec: float = Field(default=900.0, gt=0.0)
    submit_grace_sec: float = Field(default=DEFAULT_RED_SUBMIT_GRACE_SEC, ge=0.0, le=300.0)
    easy_max_disasm_lines: int = Field(default=150, ge=1)
    medium_max_disasm_lines: int = Field(default=650, ge=1)
    hard_max_disasm_lines: int = Field(default=1800, ge=1)
    easy_max_text_bytes: int = Field(default=768, ge=1)
    medium_max_text_bytes: int = Field(default=3072, ge=1)
    hard_max_text_bytes: int = Field(default=10240, ge=1)
    easy_max_cfg_blocks: int = Field(default=24, ge=1)
    medium_max_cfg_blocks: int = Field(default=80, ge=1)
    hard_max_cfg_blocks: int = Field(default=220, ge=1)
    hard_min_size_ratio: float = Field(default=3.5, gt=0.0)
    extreme_min_size_ratio: float = Field(default=6.0, gt=0.0)

    def budget_for_tier(self, tier: DifficultyTier) -> float:
        """Return wall-clock time budget in seconds for a difficulty tier."""
        mapping: dict[DifficultyTier, float] = {
            "easy": self.easy_sec,
            "medium": self.medium_sec,
            "hard": self.hard_sec,
            "extreme": self.extreme_sec,
        }
        return mapping[tier]


DEFAULT_TIME_BUDGET_POLICY = TimeBudgetPolicy()


def estimate_task_time_budget(
    metrics: StaticMetrics | None = None,
    *,
    text_bytes: int | None = None,
    disasm_lines: int | None = None,
    cfg_blocks: int | None = None,
    size_ratio: float | None = None,
    explicit_time_budget_sec: float | None = None,
    explicit_difficulty: DifficultyTier | None = None,
    policy: TimeBudgetPolicy | None = None,
) -> tuple[DifficultyTier, float]:
    """Classify binary complexity into a :data:`DifficultyTier` and wall-clock budget.

    Tiers map obfuscated binary size/CFG/disassembly complexity to real-world
    wall-clock deadlines:
      - ``easy`` (<150 asm lines): 240s (4 min)
      - ``medium`` (150-650 asm lines): 420s (7 min)
      - ``hard`` (>650 asm lines / heavy 4-pass CFF+MBA): 600s (10 min)
      - ``extreme`` (>1800 asm lines / massive obfuscated CFG): 900s (15 min)

    Explicit overrides (``explicit_difficulty``, ``explicit_time_budget_sec``) are
    always honored.
    """
    pol = policy or DEFAULT_TIME_BUDGET_POLICY
    tiers: tuple[DifficultyTier, ...] = ("easy", "medium", "hard", "extreme")

    if explicit_difficulty is not None:
        tier: DifficultyTier = explicit_difficulty
    else:
        lines = (
            max(0, int(disasm_lines))
            if disasm_lines is not None
            else (metrics.instruction_count if metrics is not None else 0)
        )
        t_bytes = (
            max(0, int(text_bytes))
            if text_bytes is not None
            else (metrics.text_bytes if metrics is not None else 0)
        )
        blocks = (
            max(0, int(cfg_blocks))
            if cfg_blocks is not None
            else (metrics.basic_block_count if metrics is not None else 0)
        )
        ratio = float(size_ratio) if size_ratio is not None else None

        rank = 0
        if (
            lines > pol.hard_max_disasm_lines
            or t_bytes > pol.hard_max_text_bytes
            or blocks > pol.hard_max_cfg_blocks
        ):
            rank = 3
        elif (
            lines > pol.medium_max_disasm_lines
            or t_bytes > pol.medium_max_text_bytes
            or blocks > pol.medium_max_cfg_blocks
        ):
            rank = 2
        elif (
            lines >= pol.easy_max_disasm_lines
            or t_bytes > pol.easy_max_text_bytes
            or blocks > pol.easy_max_cfg_blocks
        ):
            rank = 1

        if ratio is not None:
            if ratio >= pol.extreme_min_size_ratio and (
                lines >= pol.medium_max_disasm_lines
                or (lines == 0 and t_bytes == 0 and blocks == 0)
            ):
                rank = max(rank, 3)
            elif ratio >= pol.hard_min_size_ratio and (
                lines >= pol.easy_max_disasm_lines
                or blocks > pol.easy_max_cfg_blocks
                or (lines == 0 and t_bytes == 0 and blocks == 0)
            ):
                rank = max(rank, 2)
            elif ratio >= 1.8 and lines == 0 and t_bytes == 0 and blocks == 0:
                rank = max(rank, 1)

        tier = tiers[rank]

    budget = (
        float(explicit_time_budget_sec)
        if explicit_time_budget_sec is not None
        else pol.budget_for_tier(tier)
    )
    return tier, budget


# ---------------------------------------------------------------------------
# Corpus, AST perturbation, and static analysis contracts
# ---------------------------------------------------------------------------


class TestVector(ProtocolModel):
    """Structured unit, edge, or deterministic fuzz input for ABI testing."""

    name: str
    kind: Literal["unit", "edge", "fuzz"] = "unit"
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_output: Any = None
    seed: int | None = None


class StaticMetrics(ProtocolModel):
    """Compiled binary (.text / disassembly) and C source complexity metrics."""

    text_bytes: int = Field(default=0, ge=0)
    rodata_bytes: int = Field(default=0, ge=0)
    instruction_count: int = Field(default=0, ge=0)
    basic_block_count: int = Field(default=0, ge=0)
    source_lines: int = Field(default=0, ge=0)
    source_tokens: int = Field(default=0, ge=0)
    cyclomatic_complexity: int = Field(default=1, ge=1)
    sha256: str = ""
    extra_metrics: dict[str, float] = Field(default_factory=dict)


class AntiCheatReport(ProtocolModel):
    """Result of static source and artifact anti-cheat screening."""

    passed: bool = True
    violations: list[str] = Field(default_factory=list)
    checked_rules: list[str] = Field(default_factory=list)


class PerturbationEdit(ProtocolModel):
    """Single semantic AST/token perturbation applied to defeat memorization."""

    kind: Literal[
        "constant",
        "multiplier",
        "bitshift",
        "threshold",
        "operator",
        "struct_param",
        "other",
    ]
    location: str = ""
    original: str
    perturbed: str
    pass_name: str = ""


class PerturbationSpec(ProtocolModel):
    """Configuration and audit log for anti-memorization semantic perturbation."""

    enabled: bool = True
    seed: int = 42
    profile: Literal["none", "light", "medium", "heavy"] = "medium"
    max_edits: int = Field(default=6, ge=0)
    passes: list[str] = Field(default_factory=list)
    applied_edits: list[PerturbationEdit] = Field(default_factory=list)
    perturbed_source_sha256: str | None = None
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class TargetFunctionSpec(ProtocolModel):
    """Self-contained target sliced from a real open-source C project."""

    task_id: str
    project: str
    license: str = "BSD-2-Clause"
    source_file: str
    source_commit: str = ""
    function_name: str
    exported_symbol: str = "target_fn"
    abi_header: str
    harness_kind: str = "generic_c"
    target_arch: str = "x86_64"
    representation: str = "x86_64_intel_asm"
    task_mode: str = "c_func_deobf"
    toolchain: str = "x86_64_clang"
    sandbox_backend: str = "seccomp_rlimit"
    driver_c_code: str | None = None
    original_c_code: str
    perturbed_c_code: str | None = None
    perturbation: PerturbationSpec | None = None
    split: CorpusSplit = "train"
    repo_group: str = ""
    author_group: str = ""
    algorithm_family: str = ""
    base_function: str = ""
    tags: list[str] = Field(default_factory=list)
    cfg_profile: dict[str, Any] = Field(default_factory=dict)
    test_vectors: list[TestVector] = Field(default_factory=list)
    fuzz_count: int = Field(default=48, ge=0)
    fuzz_seed: int = 1337
    orig_metrics: StaticMetrics | None = None
    orig_disassembly: str | None = None
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def ground_truth_c_code(self) -> str:
        """Return the perturbed ground-truth C code when present, else original."""
        return self.perturbed_c_code if self.perturbed_c_code is not None else self.original_c_code


# ---------------------------------------------------------------------------
# Blue (Obfuscator) & Red (Deobfuscator) submissions, verification & rewards
# ---------------------------------------------------------------------------


class ObfPassStep(ProtocolModel):
    """Single LLVM/IR obfuscation pass invocation in a Level-2 Blue pass pipeline."""

    name: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    region: ObfPassRegion = "all"
    stage: ObfPassStage | None = None


class PassPipelineSpec(ProtocolModel):
    """Structured Level-2 Blue obfuscation pass-pipeline specification."""

    passes: list[ObfPassStep] = Field(default_factory=list)
    seed: int = 0
    max_text_ratio: float = Field(default=8.0, gt=0.0)
    pipeline_stage: PipelineStage = "optimizer_last"
    toolchain: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_max_enabled_steps(self) -> PassPipelineSpec:
        enabled_count = sum(1 for step in self.passes if step.enabled)
        if enabled_count > MAX_PIPELINE_STEPS:
            raise ValueError(
                f"PassPipelineSpec has {enabled_count} enabled passes; "
                f"maximum allowed is {MAX_PIPELINE_STEPS}."
            )
        return self


class ObfuscationSubmission(ProtocolModel):
    """Candidate obfuscated C source (Level 1) or LLVM pass pipeline (Level 2) from Blue."""

    task_id: str
    episode_id: str = ""
    model_id: str = ""
    c_code: str = ""
    pass_pipeline: PassPipelineSpec | None = None
    abi_header: str | None = None
    toolchain: str = "x86_64_clang"
    compiler_flags: list[str] = Field(default_factory=list)
    raw_response: str | None = None
    reasoning_trace: str | None = None
    max_size_ratio: float = Field(default=8.0, gt=0.0)
    max_runtime_ratio: float = Field(default=10.0, gt=0.0)
    min_obf_expansion_ratio: float = Field(default=1.25, gt=0.0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeobfuscationSubmission(ProtocolModel):
    """Candidate recovered C implementation submitted by the Red agent."""

    task_id: str
    episode_id: str = ""
    model_id: str = ""
    c_code: str
    representation: str = "x86_64_intel_asm"
    obfuscated_disassembly_sha256: str = ""
    obfuscated_metrics: StaticMetrics | None = None
    raw_response: str | None = None
    reasoning_trace: str | None = None
    tool_steps: int = Field(default=0, ge=0)
    tool_cost: float = Field(default=0.0, ge=0.0)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    difficulty_tier: DifficultyTier | None = None
    time_budget_sec: float | None = Field(default=None, gt=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    compaction_count: int = Field(default=0, ge=0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(ProtocolModel):
    """Output of local Docker compilation, sandboxing, and differential testing."""

    task_id: str
    stage: VerificationStage
    passed: bool
    failure_category: FailureCategory = "none"
    failure_detail: str = ""
    target_arch: str = "x86_64"
    representation: str = "x86_64_intel_asm"
    toolchain: str = "x86_64_clang"
    anti_cheat: AntiCheatReport = Field(default_factory=AntiCheatReport)
    compiled: bool = False
    compiler_stderr: str = ""
    sanitizer_passed: bool = False
    sanitizer_stderr: str = ""
    tests_passed: int = Field(default=0, ge=0)
    tests_total: int = Field(default=0, ge=0)
    functional_equivalence: bool = False
    first_mismatch: str | None = None
    orig_metrics: StaticMetrics | None = None
    candidate_metrics: StaticMetrics | None = None
    obf_baseline_metrics: StaticMetrics | None = None
    disassembly: str | None = None
    size_ratio: float | None = None
    insn_ratio: float | None = None
    compression_ratio: float | None = None
    runtime_ms_orig: float | None = None
    runtime_ms_candidate: float | None = None
    runtime_ratio: float | None = None
    wall_time_ms: float = Field(default=0.0, ge=0.0)
    sandbox_mode: str = "seccomp_rlimit"
    tool_steps: int = Field(default=0, ge=0)
    tool_cost: float = Field(default=0.0, ge=0.0)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    difficulty_tier: DifficultyTier | None = None
    time_budget_sec: float | None = Field(default=None, gt=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    remaining_sec: float | None = Field(default=None, ge=0.0)
    compaction_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RewardBreakdown(ProtocolModel):
    """Decomposed scalar reward computed strictly by the local verifier."""

    role: Role
    total_reward: float
    sla_passed: bool
    functional_score: float = 0.0
    adversarial_score: float = 0.0
    complexity_score: float = 0.0
    efficiency_bonus: float = 0.0
    budget_penalty: float = 0.0
    anti_cheat_penalty: float = 0.0
    format_penalty: float = 0.0
    notes: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hardware, architecture customization, cloud inference, and RL rollout contracts
# ---------------------------------------------------------------------------


class HardwareProfile(ProtocolModel):
    """GPU tier, precision capability, and Compute Unit budget guardrails."""

    name: str
    gpu_tier: GPUTier
    backend_kind: str = "colab"
    vram_gb: float = Field(gt=0.0)
    supports_bf16: bool
    supports_fp8: bool = False
    preferred_dtype: PrecisionDType = "bfloat16"
    default_quantization: QuantizationMode = "none"
    high_mem: bool = False
    fallback_gpu_tier: GPUTier | None = None
    estimated_cu_per_hour: float = Field(default=0.0, ge=0.0)
    max_cu_budget: float = Field(default=50.0, ge=0.0)
    max_batch_size: int = Field(default=8, ge=1)
    max_context_tokens: int = Field(default=8192, ge=512)
    instances_per_gpu: int = Field(default=1, ge=1, le=8)
    recommended_param_range_b: tuple[float, float] = (1.5, 4.0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_t4_bf16(self) -> HardwareProfile:
        if self.gpu_tier == "T4" and (self.supports_bf16 or self.preferred_dtype == "bfloat16"):
            raise ValueError(
                "NVIDIA T4 (Turing sm_75) does not support native bfloat16; "
                "set supports_bf16=False and preferred_dtype='float16'."
            )
        if self.gpu_tier == "T4" and self.supports_fp8:
            raise ValueError(
                "NVIDIA T4 (Turing sm_75) does not support native FP8; set supports_fp8=False."
            )
        return self


class ArchModSpec(ProtocolModel):
    """Declarative architecture modification applied during post-training / RL."""

    name: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class ArchModReport(ProtocolModel):
    """Audit report returned after applying an ``ARCH_MOD_REGISTRY`` plugin.

    Standardized ``details`` keys are listed in :data:`ARCH_MOD_REPORT_DETAIL_KEYS`:
    ``logits_identity_verified``, ``prob_distribution_identity_verified``,
    ``max_logit_diff``, ``max_prob_diff``, ``new_token_prob_mass``, and
    ``weights_sha256``.
    """

    name: str
    applied: bool
    added_params: int = Field(default=0, ge=0)
    trainable_params: int = Field(default=0, ge=0)
    identity_verified: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ModelSpec(ProtocolModel):
    """Model-agnostic specification for any 1.5B-35B+ dense, hybrid, or MoE model."""

    model_id: str
    display_name: str = ""
    family: str = ""
    params_b: float = Field(default=4.0, gt=0.0)
    architecture: Literal["dense", "moe", "hybrid"] = "dense"
    active_params_b: float | None = Field(default=None, gt=0.0)
    dtype: PrecisionDType = "auto"
    quantization: QuantizationMode = "none"
    max_model_len: int = Field(default=8192, ge=512)
    supports_thinking: bool = False
    thinking_mode: Literal["none", "low", "medium", "high", "auto"] | None = None
    thinking_budget_tokens: int | None = Field(default=None, ge=0)
    budget_forcing_tokens: int | None = Field(default=None, ge=0)
    prompt_strategy: str = "default"
    lora_adapter_path: str | None = None
    served_model_name: str | None = None
    lora_module_name: str | None = None
    arch_mods: list[ArchModSpec] = Field(default_factory=list)
    chat_template: str | None = None
    trust_remote_code: bool = False
    extra_engine_args: dict[str, Any] = Field(default_factory=dict)
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class InferenceRequest(ProtocolModel):
    """Single prompt/chat inference request sent to a cloud or local backend."""

    request_id: str
    task_id: str = ""
    role: Role = "blue"
    model: ModelSpec
    prompt_strategy: str | None = None
    messages: list[dict[str, str]] = Field(default_factory=list)
    prompt: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=1)
    n: int = Field(default=1, ge=1)
    seed: int | None = None
    stop: list[str] = Field(default_factory=list)
    thinking_budget_tokens: int | None = Field(default=None, ge=0)
    budget_forcing_tokens: int | None = Field(default=None, ge=0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_input_present(self) -> InferenceRequest:
        if not self.messages and not self.prompt:
            raise ValueError("InferenceRequest requires either non-empty 'messages' or 'prompt'.")
        return self


class InferenceResponse(ProtocolModel):
    """Inference completions and hardware telemetry returned by a backend."""

    request_id: str
    task_id: str = ""
    model_id: str
    completions: list[str] = Field(default_factory=list)
    reasoning_traces: list[str | None] = Field(default_factory=list)
    finish_reasons: list[str] = Field(default_factory=list)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    peak_vram_gb: float | None = Field(default=None, ge=0.0)
    backend: str = "mock"
    gpu_tier: GPUTier | None = None
    estimated_cu_used: float = Field(default=0.0, ge=0.0)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RolloutSample(ProtocolModel):
    """Single locally-scored trajectory item shipped to cloud GPU for GRPO/GSPO."""

    sample_id: str
    episode_id: str
    task_id: str
    role: Role
    group_id: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    completion: str = ""
    turns: list[dict[str, Any]] = Field(default_factory=list)
    assistant_token_mask: list[int] | None = None
    action_token_spans: list[tuple[int, int]] = Field(default_factory=list)
    tool_steps: int = Field(default=0, ge=0)
    tool_cost: float = Field(default=0.0, ge=0.0)
    difficulty_tier: DifficultyTier | None = None
    time_budget_sec: float | None = Field(default=None, gt=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    compaction_count: int = Field(default=0, ge=0)
    reward: float
    reward_breakdown: RewardBreakdown | None = None
    advantage: float | None = None
    old_logprob_mean: float | None = None
    split: CorpusSplit | None = None
    privileged_reference_c: str | None = None
    suffice_windows: list[dict[str, Any]] = Field(default_factory=list)
    segment_weighting: Literal["token_proportional", "uniform"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_privileged_reference_split(self) -> RolloutSample:
        if self.privileged_reference_c is not None and self.split != "train":
            raise ValueError(
                "privileged_reference_c is strictly forbidden unless split == 'train' "
                f"(got split={self.split!r})."
            )
        return self


class RolloutBatch(ProtocolModel):
    """Batch of locally-scored rollouts for a decoupled cloud RL update step."""

    batch_id: str
    step: int = Field(ge=0)
    role: Role
    model: ModelSpec
    hardware: HardwareProfile | None = None
    trainer_backend: str = "colab_grpo"
    algorithm: str = "grpo"
    importance_sampling_level: ImportanceSamplingLevel = "token"
    eps_low: float | None = Field(default=None, gt=0.0)
    eps_high: float | None = Field(default=None, gt=0.0)
    freeze_routers: bool = False
    aux_loss_coef: float = Field(default=0.0, ge=0.0)
    filter_zero_variance_groups: bool = False
    length_norm_mode: Literal["token", "dr_grpo", "sequence"] = "token"
    chunk_size_tokens: int = Field(default=512, ge=1)
    mask_tool_tokens: bool = True
    split: CorpusSplit | None = None
    segment_weighting: Literal["token_proportional", "uniform"] = "token_proportional"
    samples: list[RolloutSample] = Field(default_factory=list)
    kl_coef: float = Field(default=0.04, ge=0.0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    output_checkpoint_dir: str = ""
    hall_of_fame_snapshot: bool = False
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("algorithm")
    @classmethod
    def _validate_algorithm(cls, value: str) -> str:
        if value not in SUPPORTED_RL_ALGORITHMS:
            allowed = ", ".join(SUPPORTED_RL_ALGORITHMS)
            raise ValueError(f"Unsupported RL algorithm {value!r}. Expected one of: {allowed}.")
        return value

    @model_validator(mode="after")
    def _resolve_algorithm_defaults(self) -> RolloutBatch:
        seq_algos = {"gspo", "seq_cispo"}
        if self.algorithm in seq_algos and "importance_sampling_level" not in self.model_fields_set:
            self.importance_sampling_level = "sequence"
        is_seq = self.algorithm in seq_algos or self.importance_sampling_level == "sequence"
        if self.eps_low is None:
            self.eps_low = 3e-4 if is_seq else 0.2
        if self.eps_high is None:
            self.eps_high = 4e-4 if is_seq else 0.2
        return self

    @model_validator(mode="after")
    def _validate_split_and_privileged_leakage(self) -> RolloutBatch:
        if self.split == "final_held_out":
            raise ValueError(
                "RolloutBatch cannot use split='final_held_out' for RL training."
            )
        for idx, sample in enumerate(self.samples):
            if sample.split == "final_held_out":
                raise ValueError(
                    f"RolloutBatch sample[{idx}] ({sample.sample_id!r}) has forbidden "
                    "split='final_held_out'."
                )
            if sample.privileged_reference_c is not None and sample.split != "train":
                raise ValueError(
                    f"RolloutBatch sample[{idx}] ({sample.sample_id!r}) carries "
                    f"privileged_reference_c with non-train split={sample.split!r}."
                )
            if self.split in {"val", "final_held_out"} and sample.privileged_reference_c is not None:
                raise ValueError(
                    f"RolloutBatch with split={self.split!r} forbids privileged_reference_c "
                    f"on sample[{idx}] ({sample.sample_id!r})."
                )
        return self


class TrainStepResult(ProtocolModel):
    """Telemetry and checkpoint metadata returned by a cloud RL update step."""

    batch_id: str
    step: int = Field(ge=0)
    role: Role
    trainer_backend: str = "colab_grpo"
    algorithm: str = "grpo"
    importance_sampling_level: ImportanceSamplingLevel = "token"
    eps_low: float | None = Field(default=None, gt=0.0)
    eps_high: float | None = Field(default=None, gt=0.0)
    freeze_routers: bool = False
    aux_loss_coef: float = Field(default=0.0, ge=0.0)
    loss: float = 0.0
    kl_divergence: float = 0.0
    mean_reward: float = 0.0
    checkpoint_path: str = ""
    peak_vram_gb: float | None = Field(default=0.0, ge=0.0)
    wall_time_sec: float = Field(default=0.0, ge=0.0)
    estimated_cu_used: float = Field(default=0.0, ge=0.0)
    arch_mod_reports: list[ArchModReport] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("algorithm")
    @classmethod
    def _validate_algorithm(cls, value: str) -> str:
        if value not in SUPPORTED_RL_ALGORITHMS:
            allowed = ", ".join(SUPPORTED_RL_ALGORITHMS)
            raise ValueError(f"Unsupported RL algorithm {value!r}. Expected one of: {allowed}.")
        return value


class EpisodeRecord(ProtocolModel):
    """End-to-end audit record of a probe or Blue<->Red self-play episode."""

    episode_id: str
    mode: Literal[
        "probe_blue",
        "probe_red",
        "self_play",
        "agentic_probe_red",
        "agentic_self_play",
    ] = "self_play"
    workflow: str = "self_play"
    task_mode: str = "c_func_deobf"
    step: int = Field(default=0, ge=0)
    task: TargetFunctionSpec
    blue_model: ModelSpec | None = None
    red_model: ModelSpec | None = None
    blue_submission: ObfuscationSubmission | None = None
    blue_verification: VerificationResult | None = None
    blue_reward: RewardBreakdown | None = None
    red_submission: DeobfuscationSubmission | None = None
    red_verification: VerificationResult | None = None
    red_reward: RewardBreakdown | None = None
    tool_steps: int = Field(default=0, ge=0)
    tool_cost: float = Field(default=0.0, ge=0.0)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    difficulty_tier: DifficultyTier | None = None
    time_budget_sec: float | None = Field(default=None, gt=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    remaining_sec: float | None = Field(default=None, ge=0.0)
    compaction_count: int = Field(default=0, ge=0)
    compaction_events: list[dict[str, Any]] = Field(default_factory=list)
    auto_submitted: bool = False
    inference_telemetry: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Local Docker Verifier HTTP API payloads and endpoint constants
# ---------------------------------------------------------------------------

VERIFIER_ENDPOINTS: dict[str, str] = {
    "health": "/health",
    "list_tasks": "/v1/corpus/tasks",
    "sample_task": "/v1/corpus/sample",
    "verify_obfuscation": "/v1/verify/obfuscation",
    "verify_deobfuscation": "/v1/verify/deobfuscation",
    "score_episode": "/v1/score/episode",
    "red_session_start": "/v1/session/red/start",
    "red_session_tool": "/v1/session/red/tool",
    "red_session_submit": "/v1/session/red/submit",
}


class HealthResponse(ProtocolModel):
    """GET /health response from the local Docker verifier service."""

    status: Literal["ok", "degraded"] = "ok"
    version: str = "0.1.0"
    offline_mode: bool = True
    sandbox_mode: str = "seccomp_rlimit"
    clang_version: str = ""
    objdump_version: str = ""
    corpus_projects: list[str] = Field(default_factory=list)
    tasks_available: int = Field(default=0, ge=0)
    registered_plugins: dict[str, list[str]] = Field(default_factory=dict)
    available_tools: dict[str, Any] = Field(default_factory=dict)


class TaskSummary(ProtocolModel):
    """Lightweight corpus entry returned by GET /v1/corpus/tasks."""

    task_id: str
    project: str
    license: str
    source_file: str
    function_name: str
    exported_symbol: str = "target_fn"
    harness_kind: str = "generic_c"
    target_arch: str = "x86_64"
    representation: str = "x86_64_intel_asm"
    task_mode: str = "c_func_deobf"
    source_lines: int = 0
    split: CorpusSplit = "train"
    repo_group: str = ""
    author_group: str = ""
    algorithm_family: str = ""
    base_function: str = ""
    tags: list[str] = Field(default_factory=list)
    cfg_profile: dict[str, Any] = Field(default_factory=dict)


class ListTasksResponse(ProtocolModel):
    """GET /v1/corpus/tasks response listing available sliced C targets."""

    tasks: list[TaskSummary] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)


class SampleTaskRequest(ProtocolModel):
    """POST /v1/corpus/sample request to draw and optionally perturb a target."""

    project: str | None = None
    task_id: str | None = None
    split: CorpusSplit | None = None
    exclude_splits: list[CorpusSplit] = Field(default_factory=list)
    tag: str | None = None
    target_arch: str = "x86_64"
    representation: str = "x86_64_intel_asm"
    task_mode: str = "c_func_deobf"
    toolchain: str | None = None
    perturbation: PerturbationSpec | None = None
    include_orig_disassembly: bool = True
    fuzz_count: int = Field(default=48, ge=0)
    fuzz_seed: int = 1337
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class SampleTaskResponse(ProtocolModel):
    """POST /v1/corpus/sample response returning a ready TargetFunctionSpec."""

    task: TargetFunctionSpec


class VerifyObfuscationRequest(ProtocolModel):
    """POST /v1/verify/obfuscation request for Blue submission verification."""

    task: TargetFunctionSpec
    submission: ObfuscationSubmission
    toolchain: str | None = None
    sandbox_backend: str | None = None
    enable_sanitizers: bool = True
    timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class VerifyObfuscationResponse(ProtocolModel):
    """POST /v1/verify/obfuscation response with verification & solo reward."""

    verification: VerificationResult
    reward: RewardBreakdown


class VerifyDeobfuscationRequest(ProtocolModel):
    """POST /v1/verify/deobfuscation request for Red submission verification."""

    task: TargetFunctionSpec
    submission: DeobfuscationSubmission
    blue_verification: VerificationResult | None = None
    toolchain: str | None = None
    sandbox_backend: str | None = None
    enable_sanitizers: bool = True
    timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class VerifyDeobfuscationResponse(ProtocolModel):
    """POST /v1/verify/deobfuscation response with Red and coupled Blue rewards."""

    verification: VerificationResult
    red_reward: RewardBreakdown
    blue_reward: RewardBreakdown | None = None


class ScoreEpisodeRequest(ProtocolModel):
    """POST /v1/score/episode request to compute coupled Blue<->Red rewards."""

    task_id: str
    blue_verification: VerificationResult
    red_verification: VerificationResult | None = None
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class ScoreEpisodeResponse(ProtocolModel):
    """POST /v1/score/episode response with final coupled reward breakdowns."""

    blue_reward: RewardBreakdown
    red_reward: RewardBreakdown | None = None


class StartRedSessionRequest(ProtocolModel):
    """POST /v1/session/red/start request creating an isolated offline Red tool sandbox."""

    task: TargetFunctionSpec
    blue_submission: ObfuscationSubmission | None = None
    blue_verification: VerificationResult | None = None
    pass_pipeline: PassPipelineSpec | None = None
    episode_id: str = ""
    model_id: str = ""
    max_steps: int = Field(default=DEFAULT_RED_MAX_STEPS, ge=1, le=256)
    probe_budget: int = Field(default=DEFAULT_RED_PROBE_BUDGET, ge=0, le=256)
    time_budget_sec: float | None = Field(default=None, gt=0.0, le=7200.0)
    difficulty_tier: DifficultyTier | None = None
    time_budget_policy: TimeBudgetPolicy | None = None
    submit_grace_sec: float = Field(default=DEFAULT_RED_SUBMIT_GRACE_SEC, ge=0.0, le=300.0)
    tool_timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    session_ttl_sec: float = Field(default=DEFAULT_RED_SESSION_TTL_SEC, gt=0.0, le=7200.0)
    allowed_tools: list[str] | None = None
    toolchain: str | None = None
    sandbox_backend: str | None = None
    enable_sanitizers: bool = True
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StartRedSessionResponse(ProtocolModel):
    """POST /v1/session/red/start response returning session handle and initial triage info."""

    session_id: str
    task_id: str
    abi_header: str
    available_tools: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=DEFAULT_RED_MAX_STEPS, ge=1)
    probe_budget: int = Field(default=DEFAULT_RED_PROBE_BUDGET, ge=0)
    difficulty_tier: DifficultyTier = "medium"
    time_budget_sec: float = Field(default=420.0, gt=0.0)
    submit_grace_sec: float = Field(default=DEFAULT_RED_SUBMIT_GRACE_SEC, ge=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    remaining_sec: float = Field(default=420.0, ge=0.0)
    started_at_unix: float = Field(default=0.0, ge=0.0)
    deadline_at_unix: float = Field(default=0.0, ge=0.0)
    workspace_files: list[str] = Field(default_factory=lambda: ["abi.h", "libobf.so"])
    initial_summary: str = ""
    obfuscated_metrics: StaticMetrics | None = None
    obfuscated_disassembly_preview: str | None = None
    obfuscated_disassembly_sha256: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_initial_remaining(self) -> StartRedSessionResponse:
        if "remaining_sec" not in self.model_fields_set:
            self.remaining_sec = max(0.0, self.time_budget_sec - self.elapsed_sec)
        return self


class RedToolCallRequest(ProtocolModel):
    """POST /v1/session/red/tool request executing one bounded RE tool call."""

    session_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float | None = Field(default=None, gt=0.0, le=60.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RedToolCallResponse(ProtocolModel):
    """POST /v1/session/red/tool response with bounded output and budget telemetry."""

    session_id: str = ""
    tool_name: str = ""
    ok: bool
    output: str = ""
    error: str | None = None
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    step_index: int = Field(default=0, ge=0)
    remaining_steps: int = Field(default=0, ge=0)
    remaining_probes: int = Field(default=0, ge=0)
    difficulty_tier: DifficultyTier = "medium"
    time_budget_sec: float = Field(default=0.0, ge=0.0)
    elapsed_sec: float = Field(default=0.0, ge=0.0)
    remaining_sec: float = Field(default=0.0, ge=0.0)
    submit_grace_sec: float = Field(default=DEFAULT_RED_SUBMIT_GRACE_SEC, ge=0.0)
    in_grace_window: bool = False
    time_expired: bool = False
    workspace_files: list[str] = Field(default_factory=list)
    best_draft_status: str = ""
    tool_cost: float = Field(default=0.0, ge=0.0)
    truncated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubmitRedSessionRequest(ProtocolModel):
    """POST /v1/session/red/submit request ending a Red tool session and grading recovered C."""

    session_id: str
    recovered_c_code: str
    episode_id: str = ""
    model_id: str = ""
    raw_response: str | None = None
    reasoning_trace: str | None = None
    compaction_count: int = Field(default=0, ge=0)
    auto_submitted: bool = False
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
