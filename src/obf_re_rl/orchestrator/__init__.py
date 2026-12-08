"""Orchestration package for YAML config, prompt strategies, and probe/self-play loops.

Importing this package registers:
    - Prompt strategies (``PROMPT_STRATEGY_REGISTRY``): ``default``, ``spark``,
      ``qwen3``, ``qwen3_coder``, ``deepseek_r1``, ``gemma``, ``gemma4``,
      ``phi4``, ``gpt_oss``, ``llm4decompile``
    - Episode workflows (``WORKFLOW_REGISTRY``): ``probe``, ``self_play``,
      ``agentic_re_probe``, ``agentic_self_play``
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from obf_re_rl.orchestrator.agent_harness import (
    AgentContextManager,
    AgentEpisodeSpec,
    AsyncInferenceDispatcher,
    AsyncREAgentRunner,
    AsyncVerifierClient,
    BestDraftTracker,
)
from obf_re_rl.orchestrator.config import (
    MODEL_PRESETS,
    AgenticConfig,
    ColabBackendConfig,
    ConcurrentProbeSweepConfig,
    ConcurrentProbeWorkerConfig,
    GenerationConfig,
    GRPOConfig,
    OpenAICompatConfig,
    OrchestratorConfig,
    ProbeConfig,
    SelfPlayConfig,
    VerifierConfig,
    apply_dotted_overrides,
    build_inference_backend_from_config,
    build_trainer_backend_from_config,
    load_config,
    parse_override_value,
    resolve_model_for_hardware,
    resolve_model_spec,
)
from obf_re_rl.orchestrator.prompts import (
    AGENTIC_RED_SYSTEM_PROMPT,
    AGENTIC_RED_TOOLS,
    BLUE_PASS_PIPELINE_SYSTEM_PROMPT,
    BLUE_SYSTEM_PROMPT,
    COMPACT_CONTEXT_TOOL_NAME,
    CONTEXT_PRESSURE_RATIO,
    RED_SYSTEM_PROMPT,
    URGENT_TIME_FRACTION_THRESHOLD,
    URGENT_TIME_SEC_THRESHOLD,
    DeepSeekR1PromptStrategy,
    DefaultPromptStrategy,
    Gemma4PromptStrategy,
    GemmaPromptStrategy,
    GptOssPromptStrategy,
    LLM4DecompilePromptStrategy,
    ParsedToolCall,
    Phi4PromptStrategy,
    PromptStrategy,
    Qwen3CoderPromptStrategy,
    Qwen3PromptStrategy,
    SparkPromptStrategy,
    build_agentic_red_messages,
    build_blue_messages,
    build_blue_pass_pipeline_messages,
    build_compaction_summarizer_messages,
    build_red_messages,
    estimate_messages_tokens,
    estimate_tokens,
    extract_c_code,
    format_agent_status_header,
    format_compact_context_response,
    format_compacted_working_memory,
    format_tool_response,
    get_prompt_strategy,
    parse_pass_pipeline,
    parse_tool_call,
)
from obf_re_rl.registry import WORKFLOW_REGISTRY

if TYPE_CHECKING:
    from obf_re_rl.orchestrator.loop import EpisodeOrchestrator, VerifierClient, main


def _lazy_workflow_probe(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_probe(**kwargs))


def _lazy_workflow_self_play(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_self_play(**kwargs))


def _lazy_workflow_agentic_re_probe(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_agentic_re_probe(**kwargs))


def _lazy_workflow_agentic_self_play(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_agentic_self_play(**kwargs))


if "probe" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("probe", _lazy_workflow_probe)
if "self_play" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("self_play", _lazy_workflow_self_play)
if "agentic_re_probe" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("agentic_re_probe", _lazy_workflow_agentic_re_probe)
if "agentic_self_play" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("agentic_self_play", _lazy_workflow_agentic_self_play)


def __getattr__(name: str) -> Any:
    # Lazily expose loop symbols so `python -m obf_re_rl.orchestrator.loop` avoids
    # runpy's pre-import RuntimeWarning.
    if name in {"EpisodeOrchestrator", "VerifierClient", "main"}:
        from obf_re_rl.orchestrator import loop as _loop

        return getattr(_loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AGENTIC_RED_SYSTEM_PROMPT",
    "AGENTIC_RED_TOOLS",
    "BLUE_PASS_PIPELINE_SYSTEM_PROMPT",
    "BLUE_SYSTEM_PROMPT",
    "COMPACT_CONTEXT_TOOL_NAME",
    "CONTEXT_PRESSURE_RATIO",
    "MODEL_PRESETS",
    "RED_SYSTEM_PROMPT",
    "URGENT_TIME_FRACTION_THRESHOLD",
    "URGENT_TIME_SEC_THRESHOLD",
    "AgentContextManager",
    "AgentEpisodeSpec",
    "AgenticConfig",
    "AsyncInferenceDispatcher",
    "AsyncREAgentRunner",
    "AsyncVerifierClient",
    "BestDraftTracker",
    "ColabBackendConfig",
    "ConcurrentProbeSweepConfig",
    "ConcurrentProbeWorkerConfig",
    "DeepSeekR1PromptStrategy",
    "DefaultPromptStrategy",
    "EpisodeOrchestrator",
    "GRPOConfig",
    "Gemma4PromptStrategy",
    "GemmaPromptStrategy",
    "GenerationConfig",
    "GptOssPromptStrategy",
    "LLM4DecompilePromptStrategy",
    "OpenAICompatConfig",
    "OrchestratorConfig",
    "ParsedToolCall",
    "Phi4PromptStrategy",
    "ProbeConfig",
    "PromptStrategy",
    "Qwen3CoderPromptStrategy",
    "Qwen3PromptStrategy",
    "SelfPlayConfig",
    "SparkPromptStrategy",
    "VerifierClient",
    "VerifierConfig",
    "apply_dotted_overrides",
    "build_agentic_red_messages",
    "build_blue_messages",
    "build_blue_pass_pipeline_messages",
    "build_compaction_summarizer_messages",
    "build_inference_backend_from_config",
    "build_red_messages",
    "build_trainer_backend_from_config",
    "estimate_messages_tokens",
    "estimate_tokens",
    "extract_c_code",
    "format_agent_status_header",
    "format_compact_context_response",
    "format_compacted_working_memory",
    "format_tool_response",
    "get_prompt_strategy",
    "load_config",
    "main",
    "parse_override_value",
    "parse_pass_pipeline",
    "parse_tool_call",
    "resolve_model_for_hardware",
    "resolve_model_spec",
]
