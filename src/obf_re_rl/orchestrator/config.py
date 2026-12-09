"""YAML + CLI-override configuration loader and backend factories for ``obf-re-rl``.

Enables swapping any 1.5B-36B+ dense or MoE Hugging Face model, prompt strategy,
post-training architecture modification (``ARCH_MOD_REGISTRY``), Colab GPU tier
(T4/L4/G4/A100/H100), or inference/trainer backend purely via YAML or CLI flags.
"""

from __future__ import annotations

import copy
import inspect
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

from obf_re_rl.cloud import (
    DEFAULT_COLAB_BIN,
    InferenceBackend,
    RLTrainerBackend,
    create_inference_backend,
    create_trainer_backend,
)
from obf_re_rl.protocol import (
    DEFAULT_RED_MAX_STEPS,
    DEFAULT_RED_PROBE_BUDGET,
    DEFAULT_RED_SESSION_TTL_SEC,
    DEFAULT_RED_SUBMIT_GRACE_SEC,
    CorpusSplit,
    DifficultyTier,
    GPUTier,
    HardwareProfile,
    ImportanceSamplingLevel,
    ModelSpec,
    PassPipelineSpec,
    PerturbationSpec,
    Role,
    TimeBudgetPolicy,
)
from obf_re_rl.registry import (
    INFERENCE_BACKEND_REGISTRY,
    TRAINER_BACKEND_REGISTRY,
    PluginRegistry,
)

logger = logging.getLogger(__name__)


def _default_probe_roles() -> list[Role]:
    return ["blue", "red"]


class ConfigModel(BaseModel):
    """Strict Pydantic v2 base model for YAML orchestrator configurations."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class VerifierConfig(ConfigModel):
    """Connection and verification settings for the local Docker verifier."""

    base_url: str = "http://127.0.0.1:8787"
    uds_path: str | None = None
    token: str | None = None
    token_env: str = "OBF_RE_RL_TOKEN"
    timeout_sec: float = Field(default=120.0, gt=0.0)
    enable_sanitizers: bool = True
    verify_timeout_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    toolchain: str | None = None
    sandbox_backend: str | None = None
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class ColabBackendConfig(ConfigModel):
    """Settings for the Google Colab CLI cloud inference & GRPO/GSPO trainer backend."""

    colab_bin: str = DEFAULT_COLAB_BIN
    config_path: str | None = None
    worker_id: str | None = None
    fallback_gpu_tier: GPUTier | None = None
    execution_mode: Literal["managed", "ephemeral"] = "managed"
    keep_session_alive: bool = False
    engine: Literal["auto", "vllm", "transformers"] = "auto"
    trainer_engine: Literal["auto", "unsloth", "peft"] = "auto"
    min_balance_cu: float = Field(default=5.0, ge=0.0)
    max_active_assignments: int | None = Field(default=None, ge=1)
    timeout_sec: float = Field(default=900.0, gt=0.0)
    gpu_memory_utilization: float = Field(default=0.90, gt=0.1, le=0.98)
    instances_per_gpu: int = Field(default=1, ge=1, le=4)
    vllm_base_port: int = Field(default=8000, ge=1024, le=65000)
    use_persistent_vllm_server: bool = False
    max_num_seqs: int | None = Field(default=None, ge=1)
    enable_prefix_caching: bool = True
    install_packages: list[str] = Field(default_factory=list)
    session_prefix: str = "obf-re-rl"
    remote_work_dir: str = "/content/obf_re_rl"
    reuse_session_for_training: bool = True
    vram_release_threshold_mib: int = Field(default=500, ge=64)
    use_vllm_sleep_mode: bool = False
    max_503_retries: int = Field(default=2, ge=0)


class OpenAICompatConfig(ConfigModel):
    """Settings for OpenAI-compatible HTTP inference servers (vLLM/SGLang/Ollama)."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_sec: float = Field(default=300.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0)
    retry_backoff_sec: float = Field(default=1.0, ge=0.0)
    max_concurrency: int = Field(default=32, ge=1)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    default_extra_body: dict[str, Any] = Field(default_factory=dict)


class GenerationConfig(ConfigModel):
    """Default decoding hyperparameters for Blue and Red rollouts (open context, no 4K cap)."""

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=16384, ge=1)
    budget_forcing_tokens: int | None = Field(default=None, ge=0)
    stop: list[str] = Field(default_factory=list)
    seed: int | None = 42


class GRPOConfig(ConfigModel):
    """Decoupled cloud LoRA GRPO/GSPO/DAPO/Dr.GRPO update settings."""

    enabled: bool = False
    trainer_backend: str = "colab_grpo"
    algorithm: str = "grpo"
    importance_sampling_level: ImportanceSamplingLevel | None = None
    eps_low: float | None = Field(default=None, gt=0.0)
    eps_high: float | None = Field(default=None, gt=0.0)
    freeze_routers: bool = False
    aux_loss_coef: float = Field(default=0.0, ge=0.0)
    filter_zero_variance_groups: bool = False
    length_norm_mode: Literal["token", "dr_grpo", "sequence"] = "token"
    chunk_size_tokens: int = Field(default=512, ge=1)
    mask_tool_tokens: bool = True
    group_size: int = Field(default=4, ge=1)
    kl_coef: float = Field(default=0.04, ge=0.0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    checkpoint_dir: str = "artifacts/checkpoints"
    hall_of_fame_dir: str = "artifacts/hall_of_fame"
    hall_of_fame_every_steps: int = Field(default=5, ge=1)
    plugin_params: dict[str, Any] = Field(default_factory=dict)


class ProbeConfig(ConfigModel):
    """Settings for CU-efficient model probing workflow (``probe`` / ``agentic_re_probe``)."""

    roles: list[Role] = Field(default_factory=_default_probe_roles)
    num_tasks: int = Field(default=7, ge=1)
    project: str | None = None
    split: CorpusSplit | None = None
    exclude_splits: list[CorpusSplit] = Field(default_factory=list)
    tag: str | None = None
    task_ids: list[str] = Field(default_factory=list)
    candidates: list[ModelSpec] = Field(default_factory=list)
    samples_per_task: int = Field(default=1, ge=1)
    fuzz_count: int = Field(default=48, ge=0)
    output_dir: str = "artifacts/probe"


def _default_self_play_allowed_splits() -> list[CorpusSplit]:
    return ["train", "val"]


class SelfPlayConfig(ConfigModel):
    """Settings for adversarial Blue<->Red self-play workflow (``self_play``)."""

    num_steps: int = Field(default=2, ge=1)
    tasks_per_step: int = Field(default=2, ge=1)
    group_size: int = Field(default=2, ge=1)
    project: str | None = None
    train_split: CorpusSplit = "train"
    val_split: CorpusSplit = "val"
    allowed_splits: list[CorpusSplit] = Field(default_factory=_default_self_play_allowed_splits)
    fuzz_count: int = Field(default=48, ge=0)
    max_size_ratio: float = Field(default=8.0, gt=0.0)
    max_runtime_ratio: float = Field(default=10.0, gt=0.0)
    min_obf_expansion_ratio: float = Field(default=1.25, gt=0.0)
    train_red_on_orig_if_blue_fails: bool = True
    output_dir: str = "artifacts/self_play"

    @model_validator(mode="after")
    def _forbid_final_held_out_splits(self) -> SelfPlayConfig:
        if self.train_split == "final_held_out":
            raise ValueError(
                "SelfPlayConfig.train_split must never be 'final_held_out' "
                "(held-out benchmark contamination is forbidden)."
            )
        if self.val_split == "final_held_out":
            raise ValueError(
                "SelfPlayConfig.val_split must never be 'final_held_out' "
                "(held-out benchmark contamination is forbidden)."
            )
        if "final_held_out" in self.allowed_splits:
            raise ValueError(
                "SelfPlayConfig.allowed_splits must never include 'final_held_out' "
                "(held-out benchmark contamination is forbidden)."
            )
        return self


CurriculumStage = Literal["S0", "S1", "S2"]


class CurriculumStageConfig(ConfigModel):
    """Single difficulty stage inside the S0 -> S1 -> S2 training curriculum."""

    stage: CurriculumStage
    perturbation_enabled: bool = True
    perturbation_profile: Literal["none", "light", "medium", "heavy"] = "medium"
    perturbation_max_edits: int = Field(default=6, ge=0)
    pass_pipeline_preset: str | None = None
    promote_pass_at_1: float = Field(default=0.35, ge=0.0, le=1.0)


def _default_curriculum_stages() -> list[CurriculumStageConfig]:
    return [
        CurriculumStageConfig(
            stage="S0",
            perturbation_enabled=False,
            perturbation_profile="none",
            perturbation_max_edits=0,
            pass_pipeline_preset=None,
            promote_pass_at_1=0.35,
        ),
        CurriculumStageConfig(
            stage="S1",
            perturbation_enabled=True,
            perturbation_profile="light",
            perturbation_max_edits=2,
            pass_pipeline_preset="s1_light_2pass",
            promote_pass_at_1=0.35,
        ),
        CurriculumStageConfig(
            stage="S2",
            perturbation_enabled=True,
            perturbation_profile="heavy",
            perturbation_max_edits=8,
            pass_pipeline_preset="s2_4pass_combo",
            promote_pass_at_1=1.0,
        ),
    ]


class CurriculumConfig(ConfigModel):
    """Declarative S0 -> S1 -> S2 cliff-breaking curriculum schedule."""

    enabled: bool = False
    initial_stage: CurriculumStage = "S0"
    stages: list[CurriculumStageConfig] = Field(default_factory=_default_curriculum_stages)


class AgenticConfig(ConfigModel):
    """Settings for wall-clock time-budgeted, context-compacting async RE agent episodes."""

    max_steps: int = Field(default=DEFAULT_RED_MAX_STEPS, ge=1, le=256)
    probe_budget: int = Field(default=DEFAULT_RED_PROBE_BUDGET, ge=0, le=256)
    tool_timeout_sec: float = Field(default=10.0, gt=0.0, le=60.0)
    session_ttl_sec: float = Field(default=DEFAULT_RED_SESSION_TTL_SEC, gt=0.0, le=7200.0)
    time_budget_sec: float | None = Field(default=None, gt=0.0, le=7200.0)
    difficulty_tier: DifficultyTier | None = None
    time_budget_policy: TimeBudgetPolicy = Field(default_factory=TimeBudgetPolicy)
    submit_grace_sec: float = Field(default=DEFAULT_RED_SUBMIT_GRACE_SEC, ge=0.0, le=300.0)
    grace_period_finalize_sec: float = Field(default=45.0, ge=0.0, le=300.0)
    urgent_warning_sec: float = Field(default=60.0, ge=0.0, le=600.0)
    urgent_warning_pct: float = Field(default=0.25, gt=0.0, lt=1.0)
    enable_context_compaction: bool = True
    compact_trigger_ratio: float = Field(default=0.75, gt=0.2, lt=1.0)
    compact_stage_b_ratio: float = Field(default=0.65, gt=0.1, lt=1.0)
    compact_keep_recent_turns: int = Field(default=2, ge=1, le=16)
    max_concurrent_episodes: int = Field(default=28, ge=1, le=128)
    context_safety_margin_tokens: int = Field(default=1024, ge=64)
    min_turn_max_tokens: int = Field(default=512, ge=64)
    blue_mode: Literal["c_source", "pass_pipeline", "hybrid"] = "pass_pipeline"
    default_pass_pipeline: PassPipelineSpec | None = None
    prune_prior_thoughts: bool = False
    max_tool_output_chars: int = Field(default=16384, ge=256)
    allowed_tools: list[str] | None = None
    output_dir: str = "artifacts/agentic"


class ConcurrentProbeWorkerConfig(ConfigModel):
    """Single isolated worker specification inside a concurrent Colab probe sweep."""

    worker_id: str
    hardware: HardwareProfile
    config_path: str | None = None
    fallback_gpu_tier: GPUTier | None = None
    estimated_minutes: float = Field(default=30.0, gt=0.0)
    models: list[ModelSpec] = Field(default_factory=list)
    run_rl_smoke: bool = False
    rl_smoke_algorithm: str = "grpo"
    notes: str = ""


class ConcurrentProbeSweepConfig(ConfigModel):
    """Multi-GPU concurrent probe matrix configuration with strict global CU cap."""

    max_total_cu: float = Field(default=15.0, gt=0.0)
    min_balance_cu: float = Field(default=10.0, ge=0.0)
    max_workers: int = Field(default=4, ge=1)
    config_dir: str = "/tmp"
    serialize_on_limit: bool = True
    static_tasks: int = Field(default=8, ge=0)
    agentic_tasks: int = Field(default=6, ge=0)
    samples_per_task: int = Field(default=2, ge=1)
    workers: list[ConcurrentProbeWorkerConfig] = Field(default_factory=list)


class OrchestratorConfig(ConfigModel):
    """Top-level YAML configuration for ``obf-re-rl`` probing and self-play."""

    profile_name: str = "default"
    workflow: str = "self_play"
    backend: str = "colab"
    hardware: HardwareProfile
    blue_model: ModelSpec
    red_model: ModelSpec | None = None
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    colab: ColabBackendConfig = Field(default_factory=ColabBackendConfig)
    openai_compat: OpenAICompatConfig = Field(default_factory=OpenAICompatConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    perturbation: PerturbationSpec = Field(default_factory=PerturbationSpec)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    probe: ProbeConfig = Field(default_factory=ProbeConfig)
    self_play: SelfPlayConfig = Field(default_factory=SelfPlayConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    agentic: AgenticConfig = Field(default_factory=AgenticConfig)
    concurrent_probe: ConcurrentProbeSweepConfig | None = None
    plugin_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def effective_red_model(self) -> ModelSpec:
        return self.red_model if self.red_model is not None else self.blue_model


# Preset catalog of live-verified open-weight models (see docs/model_survey.md &
# docs/research/large_models_2026.md) so users can pass a preset alias OR any HF repo ID.
MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen3-4b-thinking": ModelSpec(
        model_id="Qwen/Qwen3-4B-Thinking-2507",
        display_name="Qwen3-4B-Thinking-2507",
        family="qwen3",
        params_b=4.02,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "qwen3-4b": ModelSpec(
        model_id="Qwen/Qwen3-4B",
        display_name="Qwen3-4B",
        family="qwen3",
        params_b=4.02,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "spark-x2.6-4b": ModelSpec(
        model_id="XHToken/Spark-X2.6-4B",
        display_name="Spark-X2.6-4B",
        family="spark",
        params_b=4.11,
        architecture="hybrid",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="low",
        prompt_strategy="spark",
        trust_remote_code=True,
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "phi4-mini-reasoning": ModelSpec(
        model_id="microsoft/Phi-4-mini-reasoning",
        display_name="Phi-4-mini-reasoning",
        family="phi4",
        params_b=3.84,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="phi4",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "qwen3.5-4b": ModelSpec(
        model_id="Qwen/Qwen3.5-4B",
        display_name="Qwen3.5-4B",
        family="qwen3",
        params_b=4.66,
        architecture="hybrid",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3",
        extra_engine_args={"language_model_only": True, "enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "qwen3.5-9b": ModelSpec(
        model_id="Qwen/Qwen3.5-9B",
        display_name="Qwen3.5-9B",
        family="qwen3",
        params_b=9.65,
        architecture="hybrid",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3",
        extra_engine_args={"language_model_only": True, "enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "qwen3-14b": ModelSpec(
        model_id="Qwen/Qwen3-14B",
        display_name="Qwen3-14B",
        family="qwen3",
        params_b=14.77,
        architecture="dense",
        dtype="auto",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "qwen3.8-27b": ModelSpec(
        model_id="Qwen/Qwen3.8-27B",
        display_name="Qwen3.8-27B",
        family="qwen3_8",
        params_b=27.78,
        architecture="hybrid",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3_coder",
        extra_engine_args={"language_model_only": True, "enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "qwen3.6-35b-a3b": ModelSpec(
        model_id="Qwen/Qwen3.6-35B-A3B",
        display_name="Qwen3.6-35B-A3B",
        family="qwen3_6_moe",
        params_b=35.95,
        active_params_b=3.0,
        architecture="moe",
        dtype="bfloat16",
        max_model_len=131072,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="qwen3_coder",
        extra_engine_args={"language_model_only": True, "enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "qwen3-coder-30b-a3b": ModelSpec(
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        display_name="Qwen3-Coder-30B-A3B-Instruct",
        family="qwen3_coder_moe",
        params_b=30.53,
        active_params_b=3.3,
        architecture="moe",
        dtype="bfloat16",
        max_model_len=131072,
        supports_thinking=False,
        prompt_strategy="qwen3_coder",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "autodecompiler-30b-e2e": ModelSpec(
        model_id="AutoDecompiler/AutoDecompiler-30B-e2e",
        display_name="AutoDecompiler-30B-e2e",
        family="autodecompiler_moe",
        params_b=30.53,
        active_params_b=3.3,
        architecture="moe",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=False,
        prompt_strategy="qwen3_coder",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "gemma4-26b-a4b": ModelSpec(
        model_id="google/gemma-4-26B-A4B-it",
        display_name="Gemma-4-26B-A4B-it",
        family="gemma4_moe",
        params_b=25.81,
        active_params_b=3.8,
        architecture="moe",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="high",
        prompt_strategy="gemma4",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "gemma4-31b": ModelSpec(
        model_id="google/gemma-4-31B-it",
        display_name="Gemma-4-31B-it",
        family="gemma4",
        params_b=31.27,
        architecture="dense",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="high",
        prompt_strategy="gemma4",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "gpt-oss-20b": ModelSpec(
        model_id="openai/gpt-oss-20b",
        display_name="gpt-oss-20b",
        family="gpt_oss_moe",
        params_b=20.91,
        active_params_b=3.6,
        architecture="moe",
        dtype="auto",
        quantization="mxfp4",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="gpt_oss",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "devstral-small-2507": ModelSpec(
        model_id="mistralai/Devstral-Small-2507",
        display_name="Devstral-Small-2507",
        family="mistral",
        params_b=23.57,
        architecture="dense",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=False,
        prompt_strategy="default",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "glm-4.7-flash": ModelSpec(
        model_id="zai-org/GLM-4.7-Flash",
        display_name="GLM-4.7-Flash",
        family="glm4_moe",
        params_b=31.22,
        active_params_b=3.6,
        architecture="moe",
        dtype="bfloat16",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="high",
        prompt_strategy="qwen3_coder",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "qwen2.5-coder-7b": ModelSpec(
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        display_name="Qwen2.5-Coder-7B-Instruct",
        family="qwen2.5-coder",
        params_b=7.62,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=False,
        prompt_strategy="default",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "deepseek-r1-qwen3-8b": ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        display_name="DeepSeek-R1-0528-Qwen3-8B",
        family="deepseek_r1",
        params_b=8.19,
        architecture="dense",
        dtype="auto",
        max_model_len=131072,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="deepseek_r1",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 64},
    ),
    "deepseek-r1-7b": ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        display_name="DeepSeek-R1-Distill-Qwen-7B",
        family="deepseek_r1",
        params_b=7.62,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="deepseek_r1",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "seed-coder-8b-reasoning": ModelSpec(
        model_id="ByteDance-Seed/Seed-Coder-8B-Reasoning-bf16",
        display_name="Seed-Coder-8B-Reasoning-bf16",
        family="seed_coder",
        params_b=8.25,
        architecture="dense",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="deepseek_r1",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "gemma4-e4b": ModelSpec(
        model_id="google/gemma-4-E4B-it",
        display_name="Gemma-4-E4B-it",
        family="gemma",
        params_b=8.0,
        active_params_b=4.5,
        architecture="hybrid",
        dtype="auto",
        max_model_len=32768,
        supports_thinking=True,
        thinking_mode="low",
        prompt_strategy="gemma4",
        extra_engine_args={"enable_prefix_caching": True, "max_num_seqs": 32},
    ),
    "gemma4-12b": ModelSpec(
        model_id="google/gemma-4-12B-it",
        display_name="Gemma-4-12B-it",
        family="gemma4",
        params_b=11.96,
        architecture="dense",
        dtype="auto",
        max_model_len=65536,
        supports_thinking=True,
        thinking_mode="medium",
        prompt_strategy="gemma4",
        extra_engine_args={"enable_prefix_caching": True},
    ),
    "llm4decompile-6.7b": ModelSpec(
        model_id="LLM4Binary/llm4decompile-6.7b-v1.6",
        display_name="LLM4Decompile-6.7B-v1.6",
        family="llm4decompile",
        params_b=6.74,
        architecture="dense",
        dtype="auto",
        max_model_len=4096,
        supports_thinking=False,
        prompt_strategy="llm4decompile",
    ),
    "autodecompiler-6.7b": ModelSpec(
        model_id="AutoDecompiler/AutoDecompiler-6.7B-e2e",
        display_name="AutoDecompiler-6.7B-e2e",
        family="llm4decompile",
        params_b=6.74,
        architecture="dense",
        dtype="auto",
        max_model_len=4096,
        supports_thinking=False,
        prompt_strategy="llm4decompile",
    ),
}


def resolve_model_spec(model_or_id: str | ModelSpec) -> ModelSpec:
    """Resolve a preset alias, arbitrary HF repo ID, or existing :class:`ModelSpec`."""
    if isinstance(model_or_id, ModelSpec):
        return model_or_id
    key = model_or_id.strip()
    if key.lower() in MODEL_PRESETS:
        return MODEL_PRESETS[key.lower()].model_copy(deep=True)
    for preset in MODEL_PRESETS.values():
        if preset.model_id.lower() == key.lower():
            return preset.model_copy(deep=True)
    lower = key.lower()
    strategy = "default"
    supports_thinking = False
    trust_remote_code = False
    if "spark" in lower:
        strategy = "spark"
        supports_thinking = True
        trust_remote_code = True
    elif "gpt-oss" in lower:
        strategy = "gpt_oss"
        supports_thinking = True
    elif "qwen3-coder" in lower or "qwen3.6" in lower or "qwen3.8" in lower or "autodecompiler-30b" in lower:
        strategy = "qwen3_coder"
        supports_thinking = "coder" not in lower and "autodecompiler" not in lower
    elif "qwen3" in lower:
        strategy = "qwen3"
        supports_thinking = True
    elif "deepseek-r1" in lower or "r1-0528" in lower or "seed-coder" in lower:
        strategy = "deepseek_r1"
        supports_thinking = True
    elif "gemma-4" in lower:
        strategy = "gemma4"
        supports_thinking = True
    elif "gemma" in lower:
        strategy = "gemma"
    elif "phi-4" in lower and "reasoning" in lower:
        strategy = "phi4"
        supports_thinking = True
    elif "llm4decompile" in lower or "autodecompiler" in lower:
        strategy = "llm4decompile"
    return ModelSpec(
        model_id=key,
        display_name=key.split("/")[-1],
        prompt_strategy=strategy,
        supports_thinking=supports_thinking,
        trust_remote_code=trust_remote_code,
    )


def resolve_model_for_hardware(model: ModelSpec, hardware: HardwareProfile) -> ModelSpec:
    """Return a hardware-compatible copy of ``model`` enforcing T4/L4/G4/A100 safety."""
    explicit_quant = "quantization" in model.model_fields_set
    updated = model.model_copy(deep=True)
    coerced_for_non_bf16 = False

    # T4 (Turing sm_75) cannot run native bfloat16.
    if hardware.gpu_tier == "T4" or not hardware.supports_bf16:
        if updated.dtype in {"auto", "bfloat16"}:
            if updated.dtype == "bfloat16":
                logger.warning(
                    "Model %s requested bfloat16 on %s (no native BF16); switching to float16.",
                    updated.model_id,
                    hardware.gpu_tier,
                )
            updated.dtype = "float16"
            coerced_for_non_bf16 = True
    elif updated.dtype == "auto":
        updated.dtype = hardware.preferred_dtype

    # Preserve an explicitly configured `quantization: none` on BF16-capable hardware
    # (e.g. L4/G4 BF16 vLLM probes), while still defaulting to `hardware.default_quantization`
    # when quantization was left unset or when BF16/auto was coerced onto T4 (16GB).
    if (
        updated.quantization == "none"
        and hardware.default_quantization != "none"
        and (not explicit_quant or coerced_for_non_bf16)
    ):
        updated.quantization = hardware.default_quantization

    if updated.max_model_len > hardware.max_context_tokens:
        updated.max_model_len = hardware.max_context_tokens

    min_p, max_p = hardware.recommended_param_range_b
    if updated.params_b > max_p:
        logger.warning(
            "Model %s (%.1fB) exceeds recommended range [%.1fB, %.1fB] for %s (%.0fGB VRAM); "
            "ensure 4-bit quantization is enabled or move to a larger GPU tier.",
            updated.model_id,
            updated.params_b,
            min_p,
            max_p,
            hardware.gpu_tier,
            hardware.vram_gb,
        )
    return updated


def parse_override_value(raw: str) -> Any:
    """Parse a CLI ``--set key=value`` scalar/list/dict using safe YAML parsing."""
    return yaml.safe_load(raw)


def apply_dotted_overrides(
    data: dict[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply dotted-path overrides (e.g. ``blue_model.model_id``) onto a config dict."""
    merged = copy.deepcopy(data)
    for dotted_key, value in overrides.items():
        parts = [p for p in dotted_key.split(".") if p]
        if not parts:
            continue
        cursor: Any = merged
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return merged


def load_config(
    path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> OrchestratorConfig:
    """Load, override, and validate an :class:`OrchestratorConfig` from YAML."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}.")
    if overrides:
        raw = apply_dotted_overrides(raw, overrides)
    return OrchestratorConfig.model_validate(raw)


def _filter_optional_backend_kwargs(
    registry: PluginRegistry[Any],
    plugin_name: str,
    optional_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the subset of ``optional_kwargs`` accepted by the registered plugin callable.

    Inspects the live registered plugin in ``registry`` via ``inspect.signature(target)``
    so newly-added :class:`ColabBackendConfig` fields are omitted when the backend does not
    yet accept them, and automatically forwarded once the backend (or a mock/subclass)
    declares them explicitly or accepts ``**kwargs``.
    """
    if not optional_kwargs or plugin_name not in registry:
        return {}
    target = registry.get(plugin_name)
    if not callable(target):
        return {}
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return {}
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(optional_kwargs)
    return {
        key: value
        for key, value in optional_kwargs.items()
        if key in params
        and params[key].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def build_inference_backend_from_config(
    config: OrchestratorConfig,
    **extra_kwargs: Any,
) -> InferenceBackend:
    """Instantiate the configured inference backend plugin via ``INFERENCE_BACKEND_REGISTRY``."""
    kind = config.backend
    if kind == "colab":
        kwargs: dict[str, Any] = {
            "hardware": config.hardware,
            "colab_bin": config.colab.colab_bin,
            "config_path": config.colab.config_path,
            "worker_id": config.colab.worker_id,
            "fallback_gpu_tier": (
                config.colab.fallback_gpu_tier or config.hardware.fallback_gpu_tier
            ),
            "execution_mode": config.colab.execution_mode,
            "keep_session_alive": config.colab.keep_session_alive,
            "engine": config.colab.engine,
            "min_balance_cu": config.colab.min_balance_cu,
            "max_cu_budget": config.hardware.max_cu_budget,
            "max_active_assignments": config.colab.max_active_assignments,
            "timeout_sec": config.colab.timeout_sec,
            "gpu_memory_utilization": config.colab.gpu_memory_utilization,
            "instances_per_gpu": max(
                config.colab.instances_per_gpu, config.hardware.instances_per_gpu
            ),
            "vllm_base_port": config.colab.vllm_base_port,
            "use_persistent_vllm_server": config.colab.use_persistent_vllm_server,
            "max_num_seqs": config.colab.max_num_seqs,
            "enable_prefix_caching": config.colab.enable_prefix_caching,
            "install_packages": config.colab.install_packages,
            "session_prefix": config.colab.session_prefix,
            "remote_work_dir": config.colab.remote_work_dir,
        }
        optional_colab_kwargs: dict[str, Any] = {
            "reuse_session_for_training": config.colab.reuse_session_for_training,
            "vram_release_threshold_mib": config.colab.vram_release_threshold_mib,
            "use_vllm_sleep_mode": config.colab.use_vllm_sleep_mode,
            "max_503_retries": config.colab.max_503_retries,
        }
        kwargs.update(
            _filter_optional_backend_kwargs(
                INFERENCE_BACKEND_REGISTRY, "colab", optional_colab_kwargs
            )
        )
        kwargs.update(config.plugin_params)
        kwargs.update(extra_kwargs)
        return create_inference_backend("colab", **kwargs)

    if kind == "openai_compat":
        kwargs = {
            "base_url": config.openai_compat.base_url,
            "api_key": config.openai_compat.api_key,
            "api_key_env": config.openai_compat.api_key_env,
            "timeout_sec": config.openai_compat.timeout_sec,
            "max_retries": config.openai_compat.max_retries,
            "retry_backoff_sec": config.openai_compat.retry_backoff_sec,
            "max_concurrency": config.openai_compat.max_concurrency,
            "gpu_tier": config.hardware.gpu_tier,
            "extra_headers": config.openai_compat.extra_headers,
            "default_extra_body": config.openai_compat.default_extra_body,
        }
        kwargs.update(config.plugin_params)
        kwargs.update(extra_kwargs)
        return create_inference_backend("openai_compat", **kwargs)

    if kind == "mock":
        kwargs = dict(config.plugin_params)
        kwargs.update(extra_kwargs)
        return create_inference_backend("mock", **kwargs)

    # Custom user-registered inference backend plugin.
    kwargs = {"hardware": config.hardware, **config.plugin_params, **extra_kwargs}
    return create_inference_backend(kind, **kwargs)


def build_trainer_backend_from_config(
    config: OrchestratorConfig,
    **extra_kwargs: Any,
) -> RLTrainerBackend:
    """Instantiate the configured RL trainer backend via ``TRAINER_BACKEND_REGISTRY``."""
    kind = config.grpo.trainer_backend
    if not config.grpo.enabled:
        return create_trainer_backend("noop")

    if kind == "colab_grpo":
        kwargs: dict[str, Any] = {
            "hardware": config.hardware,
            "colab_bin": config.colab.colab_bin,
            "config_path": config.colab.config_path,
            "worker_id": config.colab.worker_id,
            "fallback_gpu_tier": (
                config.colab.fallback_gpu_tier or config.hardware.fallback_gpu_tier
            ),
            "trainer_engine": config.colab.trainer_engine,
            "min_balance_cu": config.colab.min_balance_cu,
            "max_cu_budget": config.hardware.max_cu_budget,
            "max_active_assignments": config.colab.max_active_assignments,
            "timeout_sec": max(config.colab.timeout_sec, 1800.0),
            "install_packages": config.colab.install_packages,
            "session_prefix": config.colab.session_prefix,
            "remote_work_dir": f"{config.colab.remote_work_dir.rstrip('/')}_train",
            "hall_of_fame_root": config.grpo.hall_of_fame_dir,
        }
        optional_colab_kwargs: dict[str, Any] = {
            "reuse_session_for_training": config.colab.reuse_session_for_training,
            "vram_release_threshold_mib": config.colab.vram_release_threshold_mib,
            "use_vllm_sleep_mode": config.colab.use_vllm_sleep_mode,
            "max_503_retries": config.colab.max_503_retries,
        }
        kwargs.update(
            _filter_optional_backend_kwargs(
                TRAINER_BACKEND_REGISTRY, "colab_grpo", optional_colab_kwargs
            )
        )
        kwargs.update(config.grpo.plugin_params)
        kwargs.update(extra_kwargs)
        return create_trainer_backend("colab_grpo", **kwargs)

    if kind in {"mock", "noop"}:
        kwargs = dict(config.grpo.plugin_params)
        if kind == "mock":
            kwargs.setdefault("checkpoint_root", config.grpo.checkpoint_dir)
        kwargs.update(extra_kwargs)
        return create_trainer_backend(kind, **kwargs)

    kwargs = {"hardware": config.hardware, **config.grpo.plugin_params, **extra_kwargs}
    return create_trainer_backend(kind, **kwargs)
