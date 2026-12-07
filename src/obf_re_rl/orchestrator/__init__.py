"""Orchestration package for YAML config, prompt strategies, and probe/self-play loops.

Importing this package registers:
    - Prompt strategies (``PROMPT_STRATEGY_REGISTRY``): ``default``, ``spark``,
      ``qwen3``, ``deepseek_r1``, ``gemma``, ``phi4``, ``llm4decompile``
    - Episode workflows (``WORKFLOW_REGISTRY``): ``probe``, ``self_play``
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from obf_re_rl.orchestrator.config import (
    MODEL_PRESETS,
    ColabBackendConfig,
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
    BLUE_SYSTEM_PROMPT,
    RED_SYSTEM_PROMPT,
    DeepSeekR1PromptStrategy,
    DefaultPromptStrategy,
    GemmaPromptStrategy,
    LLM4DecompilePromptStrategy,
    Phi4PromptStrategy,
    PromptStrategy,
    Qwen3PromptStrategy,
    SparkPromptStrategy,
    build_blue_messages,
    build_red_messages,
    extract_c_code,
    get_prompt_strategy,
)
from obf_re_rl.registry import WORKFLOW_REGISTRY

if TYPE_CHECKING:
    from obf_re_rl.orchestrator.loop import EpisodeOrchestrator, VerifierClient, main


def _lazy_workflow_probe(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_probe(**kwargs))


def _lazy_workflow_self_play(orchestrator: Any, **kwargs: Any) -> dict[str, Any]:
    return dict(orchestrator.run_self_play(**kwargs))


if "probe" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("probe", _lazy_workflow_probe)
if "self_play" not in WORKFLOW_REGISTRY:
    WORKFLOW_REGISTRY.register_plugin("self_play", _lazy_workflow_self_play)


def __getattr__(name: str) -> Any:
    # Lazily expose loop symbols so `python -m obf_re_rl.orchestrator.loop` avoids
    # runpy's pre-import RuntimeWarning.
    if name in {"EpisodeOrchestrator", "VerifierClient", "main"}:
        from obf_re_rl.orchestrator import loop as _loop

        return getattr(_loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BLUE_SYSTEM_PROMPT",
    "MODEL_PRESETS",
    "RED_SYSTEM_PROMPT",
    "ColabBackendConfig",
    "DeepSeekR1PromptStrategy",
    "DefaultPromptStrategy",
    "EpisodeOrchestrator",
    "GRPOConfig",
    "GemmaPromptStrategy",
    "GenerationConfig",
    "LLM4DecompilePromptStrategy",
    "OpenAICompatConfig",
    "OrchestratorConfig",
    "Phi4PromptStrategy",
    "ProbeConfig",
    "PromptStrategy",
    "Qwen3PromptStrategy",
    "SelfPlayConfig",
    "SparkPromptStrategy",
    "VerifierClient",
    "VerifierConfig",
    "apply_dotted_overrides",
    "build_blue_messages",
    "build_inference_backend_from_config",
    "build_red_messages",
    "build_trainer_backend_from_config",
    "extract_c_code",
    "get_prompt_strategy",
    "load_config",
    "main",
    "parse_override_value",
    "resolve_model_for_hardware",
    "resolve_model_spec",
]
