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
import math
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from obf_re_rl.protocol import (
    ARCH_MOD_REPORT_DETAIL_KEYS,
    ArchModReport,
    ArchModSpec,
    ProtocolModel,
)
from obf_re_rl.registry import ARCH_MOD_REGISTRY

MANIFEST_FILENAME = "arch_mods_manifest.json"
_VERIFY_DETAIL_KEYS: tuple[str, ...] = tuple(
    k for k in ARCH_MOD_REPORT_DETAIL_KEYS if k != "weights_sha256"
)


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
        if isinstance(vocab_slice, bool):
            return False, float("inf")
        v_slice = int(vocab_slice)
        if (
            ref_t.ndim == 0
            or new_t.ndim == 0
            or v_slice <= 0
            or int(ref_t.shape[-1]) < v_slice
            or int(new_t.shape[-1]) < v_slice
        ):
            return False, float("inf")
        ref_t = ref_t[..., :v_slice]
        new_t = new_t[..., :v_slice]
    if ref_t.shape != new_t.shape:
        return False, float("inf")
    max_diff = float((ref_t - new_t).abs().max().item()) if ref_t.numel() > 0 else 0.0
    is_close = bool(torch.allclose(ref_t, new_t, atol=atol, rtol=rtol))
    return is_close, max_diff


def compare_prob_distributions_close(
    reference_outputs: Any,
    new_outputs: Any,
    *,
    vocab_slice: int | None = None,
    prob_atol: float = 1e-5,
    mass_atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare FP32 softmax probability distributions and new-token probability mass.

    When vocabulary size expands from ``V_old`` to ``V_new``, logits on ``[:V_old]``
    can remain bit-identical while softmax probabilities shift due to added denominator
    mass ``sum(probs[..., V_old:])``. This check measures both ``max_prob_diff`` over
    the original vocabulary and ``new_token_prob_mass`` over the newly added slice.
    """
    import torch  # type: ignore[import-not-found]

    invalid: dict[str, Any] = {
        "prob_distribution_identity_verified": False,
        "max_prob_diff": float("inf"),
        "new_token_prob_mass": float("inf"),
    }
    ref_t = extract_output_tensor(reference_outputs).detach().float().cpu()
    new_t = extract_output_tensor(new_outputs).detach().float().cpu()

    if ref_t.ndim == 0 or new_t.ndim == 0:
        return invalid
    if ref_t.shape[:-1] != new_t.shape[:-1]:
        return invalid

    if vocab_slice is not None and isinstance(vocab_slice, bool):
        return invalid
    old_v = int(vocab_slice) if vocab_slice is not None else int(ref_t.shape[-1])
    if old_v <= 0 or int(ref_t.shape[-1]) < old_v or int(new_t.shape[-1]) < old_v:
        return invalid

    ref_slice = ref_t[..., :old_v]
    if ref_slice.numel() == 0 or new_t.numel() == 0:
        return {
            "prob_distribution_identity_verified": True,
            "max_prob_diff": 0.0,
            "new_token_prob_mass": 0.0,
        }

    ref_probs = torch.softmax(ref_slice, dim=-1)
    new_probs_full = torch.softmax(new_t, dim=-1)
    new_probs_old = new_probs_full[..., :old_v]

    max_prob_diff = float((ref_probs - new_probs_old).abs().max().item())
    if int(new_t.shape[-1]) > old_v:
        new_token_prob_mass = float(new_probs_full[..., old_v:].sum(dim=-1).max().item())
    else:
        new_token_prob_mass = 0.0

    prob_ok = bool(
        math.isfinite(max_prob_diff)
        and math.isfinite(new_token_prob_mass)
        and max_prob_diff <= prob_atol
        and new_token_prob_mass <= mass_atol
    )
    return {
        "prob_distribution_identity_verified": prob_ok,
        "max_prob_diff": max_prob_diff,
        "new_token_prob_mass": new_token_prob_mass,
    }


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
        is_close, max_diff = compare_outputs_close(
            reference_outputs,
            new_outputs,
            atol=atol,
            rtol=rtol,
        )
        prob_info = compare_prob_distributions_close(
            reference_outputs,
            new_outputs,
            prob_atol=atol,
            mass_atol=atol,
        )
        self._last_verify_details: dict[str, Any] = {
            "logits_identity_verified": bool(is_close),
            "prob_distribution_identity_verified": bool(
                prob_info["prob_distribution_identity_verified"]
            ),
            "max_logit_diff": float(max_diff),
            "max_prob_diff": float(prob_info["max_prob_diff"]),
            "new_token_prob_mass": float(prob_info["new_token_prob_mass"]),
        }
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
        report.name = spec.name

        if sample_inputs is not None and verify_identity and report.applied:
            with contextlib.suppress(Exception):
                plugin._last_verify_details = None  # type: ignore[attr-defined]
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
            verify_details = getattr(plugin, "_last_verify_details", None)
            if isinstance(verify_details, Mapping):
                for key in _VERIFY_DETAIL_KEYS:
                    if key in verify_details:
                        report.details[key] = verify_details[key]
                for key, val in verify_details.items():
                    if key not in report.details:
                        report.details[key] = val

        reports.append(report)

    # Attach/accumulate audit trail onto model (and unwrapped PEFT base model if wrapped)
    # so downstream checkpoint savers always recover the complete applied arch_mod history.
    new_specs_dump = [s.model_dump(mode="json") for s in normalized_specs]
    new_reports_dump = [r.model_dump(mode="json") for r in reports]
    audit_targets: list[Any] = [model]
    base_candidate: Any = None
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        with contextlib.suppress(Exception):
            base_candidate = model.get_base_model()
    if base_candidate is None and hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        base_candidate = model.base_model.model
    if base_candidate is not None and base_candidate is not model:
        audit_targets.append(base_candidate)

    prev_audit: Mapping[str, Any] | None = None
    best_len: tuple[int, int] = (-1, -1)
    # Check unwrapped base_candidate first (always updated by both base and PEFT calls),
    # and pick the audit mapping carrying the longest accumulated history.
    for target in reversed(audit_targets):
        existing = getattr(target, "_obf_re_rl_arch_mods", None)
        if not isinstance(existing, Mapping):
            continue
        raw_specs = existing.get("specs", [])
        raw_reports = existing.get("reports", [])
        n_specs = (
            len(raw_specs)
            if isinstance(raw_specs, Sequence) and not isinstance(raw_specs, (str, bytes))
            else 0
        )
        n_reports = (
            len(raw_reports)
            if isinstance(raw_reports, Sequence) and not isinstance(raw_reports, (str, bytes))
            else 0
        )
        cand_len = (n_specs, n_reports)
        if cand_len > best_len:
            best_len = cand_len
            prev_audit = existing

    prev_specs_raw = prev_audit.get("specs", []) if prev_audit else []
    prev_reports_raw = prev_audit.get("reports", []) if prev_audit else []
    prev_specs = (
        list(prev_specs_raw)
        if isinstance(prev_specs_raw, Sequence) and not isinstance(prev_specs_raw, (str, bytes))
        else []
    )
    prev_reports = (
        list(prev_reports_raw)
        if isinstance(prev_reports_raw, Sequence) and not isinstance(prev_reports_raw, (str, bytes))
        else []
    )
    merged_audit = {
        "specs": [*prev_specs, *new_specs_dump],
        "reports": [*prev_reports, *new_reports_dump],
    }
    for target in audit_targets:
        with contextlib.suppress(Exception):
            target._obf_re_rl_arch_mods = {
                "specs": list(merged_audit["specs"]),
                "reports": list(merged_audit["reports"]),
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
    """Persist ``arch_mods_manifest.json`` atomically so customized checkpoints stay portable."""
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
    payload = json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return manifest_path


def load_arch_mod_manifest(path_or_dir: str | Path) -> ArchModManifest:
    """Load and validate an :class:`ArchModManifest` from a file or checkpoint directory."""
    manifest_path = _resolve_manifest_path(path_or_dir)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ArchModManifest.model_validate(raw)
