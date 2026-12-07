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

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Common type aliases
# ---------------------------------------------------------------------------

Role = Literal["blue", "red"]
VerificationStage = Literal["obfuscation", "deobfuscation"]
BackendKind = Literal["colab", "openai_compat", "mock"]
GPUTier = Literal[
    "T4",
    "L4",
    "A100",
    "A100_80GB",
    "H100",
    "LOCAL_CPU",
    "LOCAL_GPU",
    "EXTERNAL_API",
]
PrecisionDType = Literal["float16", "bfloat16", "float32", "auto"]
QuantizationMode = Literal["none", "fp16", "bf16", "int8", "nf4", "fp4", "awq", "gptq"]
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
    test_vectors: list[TestVector] = Field(default_factory=list)
    fuzz_count: int = Field(default=32, ge=0)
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


class ObfuscationSubmission(ProtocolModel):
    """Candidate obfuscated C implementation submitted by the Blue agent."""

    task_id: str
    episode_id: str = ""
    model_id: str = ""
    c_code: str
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
    metadata: dict[str, Any] = Field(default_factory=dict)


class RewardBreakdown(ProtocolModel):
    """Decomposed scalar reward computed strictly by the local verifier."""

    role: Role
    total_reward: float
    sla_passed: bool
    functional_score: float = 0.0
    adversarial_score: float = 0.0
    complexity_score: float = 0.0
    budget_penalty: float = 0.0
    anti_cheat_penalty: float = 0.0
    format_penalty: float = 0.0
    notes: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Hardware, model, cloud inference, and RL rollout contracts
# ---------------------------------------------------------------------------


class HardwareProfile(ProtocolModel):
    """GPU tier, precision capability, and Compute Unit budget guardrails."""

    name: str
    gpu_tier: GPUTier
    backend_kind: str = "colab"
    vram_gb: float = Field(gt=0.0)
    supports_bf16: bool
    preferred_dtype: PrecisionDType = "bfloat16"
    default_quantization: QuantizationMode = "none"
    high_mem: bool = False
    estimated_cu_per_hour: float = Field(default=0.0, ge=0.0)
    max_cu_budget: float = Field(default=50.0, ge=0.0)
    max_batch_size: int = Field(default=8, ge=1)
    max_context_tokens: int = Field(default=8192, ge=512)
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
        return self


class ModelSpec(ProtocolModel):
    """Model-agnostic specification for any 1.5B-9B+ open-weight or API model."""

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
    prompt_strategy: str = "default"
    lora_adapter_path: str | None = None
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
    """Single locally-scored trajectory item shipped to cloud GPU for GRPO."""

    sample_id: str
    episode_id: str
    task_id: str
    role: Role
    group_id: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    completion: str
    reward: float
    reward_breakdown: RewardBreakdown | None = None
    advantage: float | None = None
    old_logprob_mean: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RolloutBatch(ProtocolModel):
    """Batch of locally-scored rollouts for a decoupled cloud RL update step."""

    batch_id: str
    step: int = Field(ge=0)
    role: Role
    model: ModelSpec
    hardware: HardwareProfile | None = None
    trainer_backend: str = "colab_grpo"
    algorithm: str = "grpo"
    samples: list[RolloutSample] = Field(default_factory=list)
    kl_coef: float = Field(default=0.04, ge=0.0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    output_checkpoint_dir: str = ""
    hall_of_fame_snapshot: bool = False
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TrainStepResult(ProtocolModel):
    """Telemetry and checkpoint metadata returned by a cloud RL update step."""

    batch_id: str
    step: int = Field(ge=0)
    role: Role
    trainer_backend: str = "colab_grpo"
    loss: float = 0.0
    kl_divergence: float = 0.0
    mean_reward: float = 0.0
    checkpoint_path: str = ""
    peak_vram_gb: float | None = Field(default=None, ge=0.0)
    wall_time_sec: float = Field(default=0.0, ge=0.0)
    estimated_cu_used: float = Field(default=0.0, ge=0.0)
    metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EpisodeRecord(ProtocolModel):
    """End-to-end audit record of a probe or Blue<->Red self-play episode."""

    episode_id: str
    mode: Literal["probe_blue", "probe_red", "self_play"] = "self_play"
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
    inference_telemetry: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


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


class ListTasksResponse(ProtocolModel):
    """GET /v1/corpus/tasks response listing available sliced C targets."""

    tasks: list[TaskSummary] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)


class SampleTaskRequest(ProtocolModel):
    """POST /v1/corpus/sample request to draw and optionally perturb a target."""

    project: str | None = None
    task_id: str | None = None
    target_arch: str = "x86_64"
    representation: str = "x86_64_intel_asm"
    task_mode: str = "c_func_deobf"
    toolchain: str | None = None
    perturbation: PerturbationSpec | None = None
    include_orig_disassembly: bool = True
    fuzz_count: int = Field(default=32, ge=0)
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
