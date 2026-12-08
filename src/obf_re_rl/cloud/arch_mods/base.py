"""Base abstractions, Step-0 identity verification, and portable manifests for arch mods.

Implements the first-class architecture-customizable post-training framework
(``ARCH_MOD_REGISTRY``) so RL / SFT post-training can cleanly modify model
architecture (domain special tokens, LLaMA-Pro zero-init residual block
expansion, gated shared domain expert adapters, RoPE YaRN scaling) while
preserving Step-0 output distributions and checkpoint portability.
"""

from __future__ import annotations

import contextlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from obf_re_rl.protocol import ArchModReport, ArchModSpec, ProtocolModel
from obf_re_rl.registry import ARCH_MOD_REGISTRY

MANIFEST_FILENAME = "arch_mods_manifest.json"


class ArchModManifest(ProtocolModel):
    """Portable, reproducible manifest persisted alongside modified checkpoints."""

    schema_version: int = 1
    specs: list[ArchModSpec] = Field(default_factory=list)
    reports: list[ArchModReport] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def count_parameters(module: Any) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a PyTorch ``nn.Module``."""
    total = 0
    trainable = 0
    for param in module.parameters():
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
    return total, trainable


def _get_model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def _move_inputs_to_device(sample_inputs: Any, device: Any) -> Any:
    if device is None:
        return sample_inputs
    import torch  # type: ignore[import-not-found]

    if isinstance(sample_inputs, torch.Tensor):
        return sample_inputs.to(device)
    if isinstance(sample_inputs, Mapping):
        return {k: _move_inputs_to_device(v, device) for k, v in sample_inputs.items()}
    if isinstance(sample_inputs, tuple):
        return tuple(_move_inputs_to_device(v, device) for v in sample_inputs)
    if isinstance(sample_inputs, list):
        return [_move_inputs_to_device(v, device) for v in sample_inputs]
    return sample_inputs


def extract_output_tensor(outputs: Any) -> Any:
    """Extract primary logit/hidden tensor from HF ModelOutput, dict, tuple, or Tensor."""
    import torch  # type: ignore[import-not-found]

    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits") and outputs.logits is not None:
        return outputs.logits
    if isinstance(outputs, Mapping):
        if "logits" in outputs and outputs["logits"] is not None:
            return outputs["logits"]
        for val in outputs.values():
            if isinstance(val, torch.Tensor):
                return val
    if isinstance(outputs, (tuple, list)) and outputs:
        return extract_output_tensor(outputs[0])
    raise TypeError(f"Unable to extract output tensor from model output of type {type(outputs).__name__}.")


def run_model_forward(model: Any, sample_inputs: Any) -> Any:
    """Run ``model`` forward in ``eval()`` + ``torch.no_grad()`` and restore training mode."""
    import torch  # type: ignore[import-not-found]

    was_training = bool(getattr(model, "training", False))
    device = _get_model_device(model)
    moved = _move_inputs_to_device(sample_inputs, device)

    try:
        model.eval()
        with torch.no_grad():
            if isinstance(moved, Mapping):
                return model(**moved)
            if isinstance(moved, tuple):
                return model(*moved)
            return model(moved)
    finally:
        if was_training:
            model.train()


def compare_outputs_close(
    reference_outputs: Any,
    new_outputs: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    vocab_slice: int | None = None,
) -> tuple[bool, float]:
    """Compare two model outputs in float32, returning ``(is_close, max_abs_diff)``."""
    import torch  # type: ignore[import-not-found]

    ref_t = extract_output_tensor(reference_outputs).detach().float().cpu()
    new_t = extract_output_tensor(new_outputs).detach().float().cpu()
    if vocab_slice is not None:
        ref_t = ref_t[..., :vocab_slice]
        new_t = new_t[..., :vocab_slice]
    if ref_t.shape != new_t.shape:
        return False, float("inf")
    max_diff = float((ref_t - new_t).abs().max().item()) if ref_t.numel() > 0 else 0.0
    is_close = bool(torch.allclose(ref_t, new_t, atol=atol, rtol=rtol))
    return is_close, max_diff


class ArchModPlugin(ABC):
    """Abstract base class for registered post-training architecture modifications."""

    name: str = "custom"

    @abstractmethod
    def apply(
        self,
        model: Any,
        tokenizer: Any | None,
        params: dict[str, Any],
    ) -> ArchModReport:
        """Apply this architecture modification in-place to ``model`` (and ``tokenizer``)."""

    def verify_step0_identity(
        self,
        model: Any,
        sample_inputs: Any,
        reference_outputs: Any,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-4,
    ) -> bool:
        """Verify that ``model(sample_inputs)`` matches ``reference_outputs`` at Step 0."""
        new_outputs = run_model_forward(model, sample_inputs)
        is_close, _max_diff = compare_outputs_close(
            reference_outputs,
            new_outputs,
            atol=atol,
            rtol=rtol,
        )
        return is_close


def _normalize_specs(specs: Sequence[ArchModSpec | Mapping[str, Any]]) -> list[ArchModSpec]:
    normalized: list[ArchModSpec] = []
    for item in specs:
        if isinstance(item, ArchModSpec):
            normalized.append(item)
        else:
            normalized.append(ArchModSpec.model_validate(dict(item)))
    return normalized


def apply_arch_mods(
    model: Any,
    tokenizer: Any | None,
    specs: Sequence[ArchModSpec | Mapping[str, Any]],
    *,
    sample_inputs: Any = None,
    verify_identity: bool = True,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> list[ArchModReport]:
    """Apply an ordered list of :class:`ArchModSpec` plugins from ``ARCH_MOD_REGISTRY``.

    If ``sample_inputs`` is provided and ``verify_identity`` is True, captures
    the model's forward output before each plugin and invokes
    ``plugin.verify_step0_identity(...)`` afterward, recording the result in
    ``report.identity_verified`` and ``report.details``.
    """
    normalized_specs = _normalize_specs(specs)
    reports: list[ArchModReport] = []

    for spec in normalized_specs:
        if not spec.enabled:
            reports.append(
                ArchModReport(
                    name=spec.name,
                    applied=False,
                    added_params=0,
                    trainable_params=0,
                    identity_verified=False,
                    details={"skipped": True, "reason": "disabled"},
                )
            )
            continue

        plugin = ARCH_MOD_REGISTRY.create(spec.name)
        if not isinstance(plugin, ArchModPlugin):
            raise TypeError(
                f"Registered arch_mod plugin {spec.name!r} did not return an ArchModPlugin instance."
            )

        ref_outputs: Any = None
        if sample_inputs is not None and verify_identity:
            ref_outputs = run_model_forward(model, sample_inputs)

        report = plugin.apply(model, tokenizer, dict(spec.params))

        if sample_inputs is not None and verify_identity and report.applied:
            ok = plugin.verify_step0_identity(
                model,
                sample_inputs,
                ref_outputs,
                atol=atol,
                rtol=rtol,
            )
            report.identity_verified = bool(ok)
            report.details["step0_identity_checked"] = True
            report.details["step0_identity_atol"] = atol

        reports.append(report)

    # Attach audit trail onto model so downstream checkpoint savers remain self-describing.
    with contextlib.suppress(Exception):
        model._obf_re_rl_arch_mods = {
            "specs": [s.model_dump(mode="json") for s in normalized_specs],
            "reports": [r.model_dump(mode="json") for r in reports],
        }

    return reports


def _resolve_manifest_path(path_or_dir: str | Path) -> Path:
    p = Path(path_or_dir)
    if p.suffix == ".json":
        return p
    return p / MANIFEST_FILENAME


def save_arch_mod_manifest(
    path_or_dir: str | Path,
    specs: Sequence[ArchModSpec | Mapping[str, Any]],
    reports: Sequence[ArchModReport | Mapping[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist ``arch_mods_manifest.json`` so customized checkpoints stay portable."""
    manifest_path = _resolve_manifest_path(path_or_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = ArchModManifest(
        schema_version=1,
        specs=_normalize_specs(specs),
        reports=[
            r if isinstance(r, ArchModReport) else ArchModReport.model_validate(dict(r))
            for r in reports
        ],
        metadata=dict(metadata or {}),
    )
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def load_arch_mod_manifest(path_or_dir: str | Path) -> ArchModManifest:
    """Load and validate an :class:`ArchModManifest` from a file or checkpoint directory."""
    manifest_path = _resolve_manifest_path(path_or_dir)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ArchModManifest.model_validate(raw)
