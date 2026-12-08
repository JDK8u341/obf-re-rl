"""Lightweight typed plugin registry for first-class framework extensibility.

Every extensible subsystem in ``obf_re_rl`` (perturbation passes, compiler
toolchains, sandboxes, anti-cheat checks, reward metrics, inference backends,
RL trainer backends, prompt strategies, episode workflows, post-training
architecture modifications, Blue obfuscation passes, and offline Red RE tools)
registers implementations into a named :class:`PluginRegistry`. New backends,
passes, tools, or architecture mods can be plugged in via decorators or YAML
configuration without editing core verification or orchestration loops.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any


class PluginRegistry[T]:
    """Generic named registry supporting decorator registration and instantiation."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._entries: dict[str, T] = {}

    def register(
        self,
        name: str,
        *,
        overwrite: bool = False,
    ) -> Callable[[T], T]:
        """Decorator that registers a plugin class or callable under ``name``."""
        normalized = self._normalize_name(name)

        def _decorator(plugin: T) -> T:
            self.register_plugin(normalized, plugin, overwrite=overwrite)
            return plugin

        return _decorator

    def register_plugin(self, name: str, plugin: T, *, overwrite: bool = False) -> T:
        """Programmatically register ``plugin`` under ``name``."""
        normalized = self._normalize_name(name)
        if not overwrite and normalized in self._entries:
            existing = self._entries[normalized]
            if existing is plugin:
                return plugin
            raise ValueError(
                f"Plugin '{normalized}' is already registered in '{self.namespace}' "
                f"({existing!r}). Pass overwrite=True to replace it."
            )
        self._entries[normalized] = plugin
        return plugin

    def unregister(self, name: str) -> T | None:
        """Remove and return a plugin by name if present."""
        return self._entries.pop(self._normalize_name(name), None)

    def get(self, name: str) -> T:
        """Look up a registered plugin by name, raising a clear KeyError if missing."""
        normalized = self._normalize_name(name)
        if normalized not in self._entries:
            available = ", ".join(sorted(self._entries)) or "<none>"
            raise KeyError(
                f"Unknown plugin '{normalized}' in registry '{self.namespace}'. "
                f"Available: {available}"
            )
        return self._entries[normalized]

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Instantiate or invoke a registered plugin factory by name."""
        plugin = self.get(name)
        if not callable(plugin):
            raise TypeError(
                f"Registered plugin '{name}' in '{self.namespace}' is not callable: {plugin!r}"
            )
        return plugin(*args, **kwargs)

    def list_names(self) -> list[str]:
        """Return sorted registered plugin names."""
        return sorted(self._entries)

    def items(self) -> list[tuple[str, T]]:
        """Return sorted ``(name, plugin)`` pairs."""
        return [(k, self._entries[k]) for k in sorted(self._entries)]

    def snapshot(self) -> dict[str, T]:
        """Return a shallow copy of the current registry mapping."""
        return dict(self._entries)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return self._normalize_name(name) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self.list_names())

    def __repr__(self) -> str:
        return f"PluginRegistry(namespace={self.namespace!r}, plugins={self.list_names()!r})"

    @staticmethod
    def _normalize_name(name: str) -> str:
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("Plugin name must be a non-empty string.")
        return cleaned


# ---------------------------------------------------------------------------
# Standard framework extension registries
# ---------------------------------------------------------------------------

PERTURBER_REGISTRY: PluginRegistry[Any] = PluginRegistry("perturbers")
TOOLCHAIN_REGISTRY: PluginRegistry[Any] = PluginRegistry("toolchains")
SANDBOX_REGISTRY: PluginRegistry[Any] = PluginRegistry("sandboxes")
ANTICHEAT_REGISTRY: PluginRegistry[Any] = PluginRegistry("anticheat_checks")
REWARD_METRIC_REGISTRY: PluginRegistry[Any] = PluginRegistry("reward_metrics")
INFERENCE_BACKEND_REGISTRY: PluginRegistry[Any] = PluginRegistry("inference_backends")
TRAINER_BACKEND_REGISTRY: PluginRegistry[Any] = PluginRegistry("trainer_backends")
PROMPT_STRATEGY_REGISTRY: PluginRegistry[Any] = PluginRegistry("prompt_strategies")
WORKFLOW_REGISTRY: PluginRegistry[Any] = PluginRegistry("workflows")
ARCH_MOD_REGISTRY: PluginRegistry[Any] = PluginRegistry("arch_mods")
OBF_PASS_REGISTRY: PluginRegistry[Any] = PluginRegistry("obf_passes")
RED_TOOL_REGISTRY: PluginRegistry[Any] = PluginRegistry("red_tools")

ALL_REGISTRIES: dict[str, PluginRegistry[Any]] = {
    "perturbers": PERTURBER_REGISTRY,
    "toolchains": TOOLCHAIN_REGISTRY,
    "sandboxes": SANDBOX_REGISTRY,
    "anticheat_checks": ANTICHEAT_REGISTRY,
    "reward_metrics": REWARD_METRIC_REGISTRY,
    "inference_backends": INFERENCE_BACKEND_REGISTRY,
    "trainer_backends": TRAINER_BACKEND_REGISTRY,
    "prompt_strategies": PROMPT_STRATEGY_REGISTRY,
    "workflows": WORKFLOW_REGISTRY,
    "arch_mods": ARCH_MOD_REGISTRY,
    "obf_passes": OBF_PASS_REGISTRY,
    "red_tools": RED_TOOL_REGISTRY,
}


def describe_registries() -> dict[str, list[str]]:
    """Return a JSON-serializable map of all namespaces to registered plugin names."""
    return {ns: reg.list_names() for ns, reg in ALL_REGISTRIES.items()}
