"""Fail-closed persistence, KL-isolation, Fair Cast BF16, and vLLM export for ``ARCH_MOD``.

Strictly pure-PyTorch CPU-safe and Colab-tarball isolated: imports ONLY Python
stdlib, ``obf_re_rl.protocol``, sibling ``obf_re_rl.cloud.arch_mods.{base,plugins}``,
and lazy ``torch`` inside function bodies (zero ``numpy``, ``httpx``, ``transformers``,
``peft``, ``safetensors``, ``verifier``, or ``corpus`` dependencies).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from obf_re_rl.cloud.arch_mods.base import (
    MANIFEST_FILENAME,
    load_arch_mod_manifest,
    save_arch_mod_manifest,
)
from obf_re_rl.cloud.arch_mods.plugins import (
    _PLE_VISION_TOKENS,
    _ROUTER_PARAM_TOKENS,
    _ColSliceGradMaskHook,
    _get_nested_attr,
    _RowSliceGradMaskHook,
    _unwrap_peft_model,
)
from obf_re_rl.protocol import ArchModReport, ArchModSpec

WEIGHTS_FILENAME = "arch_mods_weights.pt"

_PEFT_ADAPTER_PARAM_TOKENS: tuple[str, ...] = (
    ".lora_A.",
    ".lora_B.",
    ".lora_magnitude_vector.",
    ".lora_embedding_",
)

_AUTO_MAP_FILENAME = "modeling_qwen3_moe_shared.py"


# ---------------------------------------------------------------------------
# Atomic I/O & deterministic hashing helpers (pure PyTorch — zero numpy!)
# ---------------------------------------------------------------------------


def _atomic_write_text(target_path: Path, text: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _atomic_torch_save(payload: Any, target_path: Path) -> None:
    import torch  # type: ignore[import-not-found]

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _clone_plain_cpu_tensor(tensor: Any) -> Any:
    """Return a plain contiguous CPU ``torch.Tensor`` with ``storage_offset == 0``."""
    import torch  # type: ignore[import-not-found]

    cloned = tensor.detach().cpu().clone(memory_format=torch.contiguous_format)
    if type(cloned) is not torch.Tensor:
        plain = torch.empty(cloned.shape, dtype=cloned.dtype, device="cpu")
        plain.copy_(cloned)
        return plain
    return cloned


def _tensor_sha256(tensor: Any) -> str:
    """Compute exact raw-byte SHA-256 of a tensor without ``numpy``.

    Always clones into a fresh contiguous CPU tensor so contiguous slice views
    (which retain the full parent storage buffer) hash ONLY their own elements.
    """
    t = _clone_plain_cpu_tensor(tensor)
    return hashlib.sha256(bytes(t.untyped_storage())).hexdigest()


def _aggregate_state_sha256(tensor_records: Mapping[str, Mapping[str, Any]]) -> str:
    """Deterministic aggregate SHA-256 over sorted ``(name, shape, dtype, sha256)`` records."""
    hasher = hashlib.sha256()
    for name in sorted(tensor_records.keys()):
        rec = tensor_records[name]
        line = json.dumps(
            {
                "name": str(name),
                "shape": [int(d) for d in rec["shape"]],
                "dtype": str(rec["dtype"]),
                "sha256": str(rec["sha256"]),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _effective_stride(tensor: Any) -> tuple[int, ...]:
    """Return canonical stride normalizing size-1 dimensions to ``0``.

    For any materialized tensor with ``numel() > 0``, indices on dimensions with
    ``dim == 1`` are always ``0`` so their raw stride does not affect element
    addressing (e.g., ``x.reshape(4, 1)`` with stride ``(1, 1)`` vs
    ``x.reshape(1, 4).t()`` with stride ``(1, 4)`` map every index identically).
    """
    return tuple(
        0 if int(d) <= 1 else int(s)
        for d, s in zip(tensor.shape, tensor.stride(), strict=True)
    )


def _tensor_exact_view_key(tensor: Any) -> tuple[Any, ...] | None:
    """Return exact logical-memory view signature for materialized non-empty tensors.

    Returns ``None`` when ``numel() == 0`` or ``data_ptr() == 0`` (e.g., ``meta``
    or 0-element tensors) so unmaterialized/empty tensors never spuriously collide.
    Two tensors with equal non-``None`` keys address the exact same memory bytes
    in the exact same logical order with identical dtype, device, and conj/neg bits.
    """
    if int(tensor.numel()) <= 0 or int(tensor.data_ptr()) == 0:
        return None
    return (
        int(tensor.data_ptr()),
        tuple(int(d) for d in tensor.shape),
        _effective_stride(tensor),
        str(tensor.dtype),
        str(tensor.device),
        bool(tensor.is_conj()),
        bool(tensor.is_neg()),
    )


def _has_internal_memory_overlap(tensor: Any) -> bool:
    """Return ``True`` if writing element-wise to ``tensor`` can alias two distinct indices.

    Catches both 0-stride expanded/broadcast views (which crash mid-loop in
    ``Tensor.copy_()``) and overlapping positive-stride views such as
    ``as_strided((3, 3), (1, 1))`` or sliding ``unfold`` (which ``copy_()``
    would otherwise silently corrupt). Runs in O(ndim log ndim) independent of
    ``numel()`` and allows all standard non-overlapping views (contiguous,
    transposed, permuted, strided slices, diagonals, disjoint unfold).
    """
    if int(tensor.numel()) <= 1:
        return False
    dims = [
        (int(d), int(s))
        for d, s in zip(tensor.shape, tensor.stride(), strict=True)
        if int(d) > 1
    ]
    if any(s <= 0 for _d, s in dims):
        return True
    dims.sort(key=lambda ds: ds[1])
    max_offset = 0
    for d, s in dims:
        if s <= max_offset:
            return True
        max_offset += (d - 1) * s
    return False


def _tensor_storage_byte_span(tensor: Any) -> tuple[str, int, int] | None:
    """Return ``(device_str, start_addr, end_addr)`` half-open bounding byte span.

    Returns ``None`` for 0-element or ``data_ptr() == 0`` (``meta``) tensors.
    Handles 0-D scalars (``shape=(), stride=()`` -> ``[ptr, ptr + element_size)``),
    strided slices, transposed views, and dtype-reinterpreted views.
    """
    if int(tensor.numel()) <= 0 or int(tensor.data_ptr()) == 0:
        return None
    start_addr = int(tensor.data_ptr())
    elem_size = int(tensor.element_size())
    min_offset = 0
    max_offset = 0
    for d, s in zip(tensor.shape, tensor.stride(), strict=True):
        dim = int(d)
        stride = int(s)
        if dim > 1:
            delta = (dim - 1) * stride
            if delta >= 0:
                max_offset += delta
            else:
                min_offset += delta
    return (
        str(tensor.device),
        start_addr + min_offset * elem_size,
        start_addr + (max_offset + 1) * elem_size,
    )


# ---------------------------------------------------------------------------
# PEFT-aware parameter naming & arch-mod ownership discovery
# ---------------------------------------------------------------------------


def _is_peft_adapter_param(name: str) -> bool:
    dotted = f".{name}"
    return any(tok in dotted for tok in _PEFT_ADAPTER_PARAM_TOKENS)


def _canonicalize_param_name(name: str) -> str:
    """Normalize PEFT ``.base_layer.`` path segments to canonical base-model keys."""
    parts = [part for part in name.split(".") if part != "base_layer"]
    return ".".join(parts)


def _is_router_param_name(name: str) -> bool:
    dotted = f".{name}"
    if (
        "gate_proj" in name
        or "shared_domain_expert" in name
        or "shared_expert_gate" in name
        or "shared_expert." in name
        or ".shared_expert." in dotted
        or "aux_verifier_head" in name
    ):
        return False
    return bool(
        any(tok in dotted for tok in _ROUTER_PARAM_TOKENS)
        or ".base_module.gate." in dotted
        or (
            (name.endswith(".gate.weight") or name.endswith(".gate.bias"))
            and "shared_expert_gate" not in name
            and "adapter" not in name
        )
    )


def _is_ple_or_vision_param_name(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in _PLE_VISION_TOKENS)


def _join_attr_path(prefix: str, suffix: str) -> str:
    if not prefix:
        return suffix
    if not suffix:
        return prefix
    return f"{prefix}.{suffix}"


def collect_arch_mod_parameters(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect ALL arch-mod-owned parameters on ``model`` (including tied & MTP weights).

    Operates on ``_unwrap_peft_model(model)``, skips PEFT LoRA adapter tensors,
    normalizes ``.base_layer.`` segments to canonical keys, and records any
    tied parameter pairs (``data_ptr()`` identity) in auxiliary metadata.

    Returns ``(canonical_params, {"tied_pairs": [[src, dst], ...]})``.
    """
    root = _unwrap_peft_model(model)
    collected: dict[str, Any] = {}

    def _record_module_params(mod_prefix: str, mod: Any) -> None:
        for local_name, param in mod.named_parameters(remove_duplicate=False):
            full_name = _join_attr_path(mod_prefix, local_name)
            if _is_peft_adapter_param(full_name):
                continue
            canon = _canonicalize_param_name(full_name)
            if canon not in collected:
                collected[canon] = param

    for mod_name, mod in root.named_modules(remove_duplicate=False):
        if getattr(mod, "_obf_re_rl_expanded_shared_expert", False):
            _record_module_params(mod_name, mod)
        if getattr(mod, "_obf_re_rl_expanded_shared_expert_gate", False):
            _record_module_params(mod_name, mod)
        # If an MLP holds an expanded shared_expert, also persist its sibling shared_expert_gate
        # so non-PEFT checkpoints remain bit-exact even if the gate updated during training.
        child_se = getattr(mod, "shared_expert", None)
        child_gate = getattr(mod, "shared_expert_gate", None)
        if (
            child_se is not None
            and getattr(child_se, "_obf_re_rl_expanded_shared_expert", False)
            and child_gate is not None
        ):
            _record_module_params(_join_attr_path(mod_name, "shared_expert_gate"), child_gate)
        if getattr(mod, "_obf_re_rl_native_shared_expert", False):
            if child_se is not None:
                _record_module_params(_join_attr_path(mod_name, "shared_expert"), child_se)
            if child_gate is not None:
                _record_module_params(_join_attr_path(mod_name, "shared_expert_gate"), child_gate)
        if getattr(mod, "_obf_re_rl_expanded_block", False):
            _record_module_params(mod_name, mod)
        if getattr(mod, "_obf_re_rl_aux_verifier_head", False):
            _record_module_params(mod_name, mod)
        if getattr(mod, "_obf_re_rl_resized_embedding", False) or getattr(
            mod, "_obf_re_rl_resized_lm_head", False
        ):
            _record_module_params(mod_name, mod)

    # Also capture name-tagged legacy/expanded/aux parameters across the root module.
    for pname, param in root.named_parameters(remove_duplicate=False):
        if _is_peft_adapter_param(pname):
            continue
        if (
            "shared_domain_expert" in pname
            or "_obf_re_rl_expanded" in pname
            or "aux_verifier_head" in pname
        ):
            canon = _canonicalize_param_name(pname)
            if canon not in collected:
                collected[canon] = param

    sorted_collected = {k: collected[k] for k in sorted(collected.keys())}

    # Detect tied weights (shared parameter object or identical materialized view layout).
    ptr_groups: dict[tuple[Any, ...], list[str]] = {}
    for key, param in sorted_collected.items():
        view_key = _tensor_exact_view_key(param)
        sig: tuple[Any, ...] = view_key if view_key is not None else ("id", id(param))
        ptr_groups.setdefault(sig, []).append(key)

    tied_pairs: list[list[str]] = []
    for keys in ptr_groups.values():
        if len(keys) > 1:
            ordered = sorted(keys)
            src = ordered[0]
            for dst in ordered[1:]:
                tied_pairs.append([src, dst])
    tied_pairs.sort()

    return sorted_collected, {"tied_pairs": tied_pairs}


# ---------------------------------------------------------------------------
# Fail-closed save / load of arch-mod weights & SHA-256 manifest
# ---------------------------------------------------------------------------


def _recover_model_arch_mod_audit(model: Any) -> Mapping[str, Any]:
    unwrapped = _unwrap_peft_model(model)
    candidates = [unwrapped] if unwrapped is model else [unwrapped, model]
    best_audit: Mapping[str, Any] = {}
    best_len: tuple[int, int] = (-1, -1)
    for cand in candidates:
        audit = getattr(cand, "_obf_re_rl_arch_mods", None)
        if not isinstance(audit, Mapping):
            continue
        raw_specs = audit.get("specs", [])
        raw_reports = audit.get("reports", [])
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
            best_audit = audit
    return best_audit


def save_arch_mod_state(
    model: Any,
    tokenizer: Any | None,
    out_dir: str | Path,
    reports: Sequence[ArchModReport | Mapping[str, Any]] | None = None,
    *,
    specs: Sequence[ArchModSpec | Mapping[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist all arch-mod parameters and SHA-256 verification manifest (strictly fail-closed).

    Atomically writes ``out_dir / "arch_mods_weights.pt"`` and
    ``out_dir / "arch_mods_manifest.json"`` (embedding per-tensor shape/dtype/SHA-256
    and aggregate ``weights_sha256`` under ``metadata["arch_mod_state"]``), and
    saves ``tokenizer`` via ``tokenizer.save_pretrained(str(out_dir))`` when available.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    audit = _recover_model_arch_mod_audit(model)
    raw_specs = audit.get("specs", []) if specs is None else specs
    raw_reports = audit.get("reports", []) if reports is None else reports

    norm_specs: list[ArchModSpec] = [
        item if isinstance(item, ArchModSpec) else ArchModSpec.model_validate(dict(item))
        for item in raw_specs
    ]
    norm_reports: list[ArchModReport] = [
        item if isinstance(item, ArchModReport) else ArchModReport.model_validate(dict(item))
        for item in raw_reports
    ]

    collected, aux = collect_arch_mod_parameters(model)
    cpu_tensors: dict[str, Any] = {}
    tensor_records: dict[str, dict[str, Any]] = {}
    for key in sorted(collected.keys()):
        cloned = _clone_plain_cpu_tensor(collected[key])
        sha = _tensor_sha256(cloned)
        cpu_tensors[key] = cloned
        tensor_records[key] = {
            "shape": [int(d) for d in cloned.shape],
            "dtype": str(cloned.dtype),
            "numel": int(cloned.numel()),
            "sha256": sha,
        }

    weights_sha256 = _aggregate_state_sha256(tensor_records)
    weights_path = out_path / WEIGHTS_FILENAME
    _atomic_torch_save(cpu_tensors, weights_path)

    for rep in norm_reports:
        if rep.applied:
            rep.details["weights_sha256"] = weights_sha256
    if reports is not None:
        for orig_rep in reports:
            if isinstance(orig_rep, ArchModReport) and orig_rep.applied:
                orig_rep.details["weights_sha256"] = weights_sha256
            elif isinstance(orig_rep, dict) and orig_rep.get("applied"):
                details_obj = orig_rep.get("details")
                if not isinstance(details_obj, dict):
                    details_obj = {}
                    orig_rep["details"] = details_obj
                details_obj["weights_sha256"] = weights_sha256

    state_meta: dict[str, Any] = {
        "schema_version": 1,
        "weights_file": WEIGHTS_FILENAME,
        "weights_sha256": weights_sha256,
        "tensor_count": len(tensor_records),
        "tensors": tensor_records,
        "tied_pairs": aux["tied_pairs"],
    }
    if tokenizer is not None:
        with contextlib.suppress(TypeError):
            state_meta["tokenizer_vocab_size"] = int(len(tokenizer))

    merged_metadata = dict(metadata or {})
    merged_metadata["arch_mod_state"] = state_meta
    save_arch_mod_manifest(out_path, norm_specs, norm_reports, metadata=merged_metadata)

    if tokenizer is not None and callable(getattr(tokenizer, "save_pretrained", None)):
        tokenizer.save_pretrained(str(out_path))

    return weights_path


def _resolve_parent_and_leaf(root: Any, dotted_name: str) -> tuple[Any, str] | None:
    if not dotted_name:
        return None
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        if not part or not hasattr(parent, part):
            return None
        parent = getattr(parent, part)
    leaf = parts[-1]
    if not leaf or not hasattr(parent, leaf):
        return None
    return parent, leaf


def load_arch_mod_state(
    model: Any,
    ckpt_dir: str | Path,
    *,
    strict_hash: bool = True,
    strict_dtype: bool = True,
) -> dict[str, Any]:
    """Strictly validate and load arch-mod weights transactionally in-place.

    Raises :class:`RuntimeError` (fail-closed) on any missing file/metadata,
    key-set mismatch, shape/dtype mismatch, per-tensor or aggregate SHA-256
    mismatch, or unresolved live parameter — performing zero parameter mutations
    until every validation check passes. Copies weights in-place so registered
    backward grad hooks remain intact, and preserves/re-establishes ``tied_pairs``.
    """
    import torch  # type: ignore[import-not-found]

    ckpt_path = Path(ckpt_dir)
    manifest_path = ckpt_path / MANIFEST_FILENAME if ckpt_path.suffix != ".json" else ckpt_path
    base_dir = manifest_path.parent

    if not manifest_path.is_file():
        raise RuntimeError(f"Missing arch_mod manifest file: {manifest_path}")
    try:
        manifest = load_arch_mod_manifest(manifest_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load/validate arch_mod manifest at {manifest_path}: {exc}"
        ) from exc

    state_meta = manifest.metadata.get("arch_mod_state")
    if not isinstance(state_meta, Mapping):
        raise RuntimeError(
            f"ArchModManifest at {manifest_path} is missing required metadata['arch_mod_state']."
        )

    weights_file = state_meta.get("weights_file")
    expected_agg_sha = state_meta.get("weights_sha256")
    expected_tensors = state_meta.get("tensors")
    if (
        not isinstance(weights_file, str)
        or not weights_file.strip()
        or not isinstance(expected_agg_sha, str)
        or not expected_agg_sha.strip()
        or not isinstance(expected_tensors, Mapping)
    ):
        raise RuntimeError(
            f"Malformed metadata['arch_mod_state'] in {manifest_path}: "
            "expected non-empty 'weights_file', 'weights_sha256', and mapping 'tensors'."
        )

    weights_file_path = Path(weights_file)
    if (
        weights_file in {".", ".."}
        or weights_file_path.is_absolute()
        or weights_file_path.name != weights_file
        or "/" in weights_file
        or "\\" in weights_file
        or "\x00" in weights_file
    ):
        raise RuntimeError(
            f"Invalid arch_mod weights_file {weights_file!r} in {manifest_path}: "
            "must be a plain filename within the checkpoint directory (no path traversal)."
        )

    if any(not isinstance(k, str) for k in expected_tensors):
        raise RuntimeError(
            f"Malformed metadata['arch_mod_state']['tensors'] in {manifest_path}: "
            "all tensor keys must be strings."
        )

    weights_path = base_dir / weights_file
    if not weights_path.is_file():
        raise RuntimeError(f"Missing arch_mod weights file: {weights_path}")

    try:
        saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load arch_mod weights from {weights_path} with weights_only=True: {exc}"
        ) from exc

    if not isinstance(saved, Mapping):
        raise RuntimeError(
            f"Expected dict payload in {weights_path}, got {type(saved).__name__}."
        )

    expected_keys = set(expected_tensors.keys())
    saved_keys = set(saved.keys())
    if saved_keys != expected_keys:
        missing = sorted(expected_keys - saved_keys)
        extra = sorted(saved_keys - expected_keys, key=repr)
        raise RuntimeError(
            f"arch_mod weights key mismatch in {weights_path}: missing={missing}, extra={extra}."
        )

    # Validate every metadata record and saved tensor (schema, type, shape, dtype, SHA-256).
    recomputed_records: dict[str, dict[str, Any]] = {}
    parsed_expected: dict[str, tuple[list[int], str]] = {}
    for key in sorted(expected_keys):
        rec = expected_tensors[key]
        if not isinstance(rec, Mapping):
            raise RuntimeError(f"Malformed tensor metadata for key {key!r} in {manifest_path}.")
        if "shape" not in rec or "dtype" not in rec or "sha256" not in rec:
            raise RuntimeError(
                f"Malformed tensor metadata for key {key!r} in {manifest_path}: "
                "required keys 'shape', 'dtype', and 'sha256' must be present."
            )
        raw_shape = rec["shape"]
        if (
            not isinstance(raw_shape, Sequence)
            or isinstance(raw_shape, (str, bytes, bytearray))
            or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in raw_shape)
        ):
            raise RuntimeError(
                f"Malformed 'shape' metadata for key {key!r} in {manifest_path}: {raw_shape!r}."
            )
        expected_shape = list(raw_shape)
        raw_dtype = rec["dtype"]
        if not isinstance(raw_dtype, str) or not raw_dtype.strip():
            raise RuntimeError(
                f"Malformed 'dtype' metadata for key {key!r} in {manifest_path}: {raw_dtype!r}."
            )
        expected_dtype = raw_dtype
        raw_sha = rec["sha256"]
        if not isinstance(raw_sha, str) or not raw_sha.strip():
            raise RuntimeError(
                f"Malformed 'sha256' metadata for key {key!r} in {manifest_path}: {raw_sha!r}."
            )
        expected_sha = raw_sha
        parsed_expected[key] = (expected_shape, expected_dtype)

        tensor = saved[key]
        if not isinstance(tensor, torch.Tensor):
            raise RuntimeError(
                f"Expected torch.Tensor for key {key!r} in {weights_path}, got {type(tensor).__name__}."
            )
        if getattr(getattr(tensor, "device", None), "type", None) == "meta":
            raise RuntimeError(
                f"Saved arch_mod tensor {key!r} in {weights_path} is on 'meta' device with no data."
            )
        actual_shape = [int(d) for d in tensor.shape]
        actual_dtype = str(tensor.dtype)
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"Saved tensor shape mismatch for {key!r}: expected {expected_shape}, got {actual_shape}."
            )
        if actual_dtype != expected_dtype:
            raise RuntimeError(
                f"Saved tensor dtype mismatch for {key!r}: expected {expected_dtype}, got {actual_dtype}."
            )
        actual_sha = _tensor_sha256(tensor)
        if strict_hash and actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 checksum mismatch for arch_mod tensor {key!r}: "
                f"expected {expected_sha}, got {actual_sha}."
            )
        recomputed_records[key] = {
            "shape": actual_shape,
            "dtype": actual_dtype,
            "sha256": actual_sha,
        }

    if strict_hash:
        actual_agg_sha = _aggregate_state_sha256(recomputed_records)
        if actual_agg_sha != expected_agg_sha:
            raise RuntimeError(
                f"Aggregate arch_mod weights_sha256 mismatch: "
                f"expected {expected_agg_sha}, got {actual_agg_sha}."
            )

    # Resolve every target parameter on the live model BEFORE mutating any tensor!
    root = _unwrap_peft_model(model)
    exact_params: dict[str, tuple[str, Any]] = {}
    canon_params: dict[str, tuple[str, Any]] = {}
    for live_name, live_param in root.named_parameters(remove_duplicate=False):
        if live_name not in exact_params:
            exact_params[live_name] = (live_name, live_param)
        if not _is_peft_adapter_param(live_name):
            canon_name = _canonicalize_param_name(live_name)
            if canon_name not in canon_params:
                canon_params[canon_name] = (live_name, live_param)

    validated_plan: list[tuple[str, str, Any, Any]] = []
    resolved_by_key: dict[str, tuple[str, Any]] = {}
    for key in sorted(expected_keys):
        expected_shape, expected_dtype = parsed_expected[key]
        resolved = exact_params.get(key) or canon_params.get(key)
        if resolved is None:
            raise RuntimeError(
                f"Unresolved arch_mod parameter {key!r} on model; apply matching arch_mods "
                "before calling load_arch_mod_state()."
            )
        actual_name, live_param = resolved
        if getattr(getattr(live_param, "device", None), "type", None) == "meta":
            raise RuntimeError(
                f"Cannot load arch_mod parameter {key!r} ({actual_name!r}) into a 'meta'-device "
                "target tensor; materialize the model on a real device before calling "
                "load_arch_mod_state()."
            )
        live_shape = [int(d) for d in live_param.shape]
        if live_shape != expected_shape:
            raise RuntimeError(
                f"Live parameter shape mismatch for {key!r} ({actual_name!r}): "
                f"expected {expected_shape}, got {live_shape}."
            )
        if strict_dtype and str(live_param.dtype) != expected_dtype:
            raise RuntimeError(
                f"Live parameter dtype mismatch for {key!r} ({actual_name!r}): "
                f"expected {expected_dtype}, got {live_param.dtype}."
            )
        validated_plan.append((key, actual_name, live_param, saved[key]))
        resolved_by_key[key] = (actual_name, live_param)

    parent_of: dict[str, str] = {}
    tied_dst_order: list[str] = []
    if "tied_pairs" in state_meta:
        raw_tied_pairs = state_meta["tied_pairs"]
        if not isinstance(raw_tied_pairs, Sequence) or isinstance(
            raw_tied_pairs, (str, bytes, bytearray)
        ):
            raise RuntimeError(
                f"Malformed 'tied_pairs' in {manifest_path}: expected a sequence of [src, dst] pairs, "
                f"got {type(raw_tied_pairs).__name__}."
            )
        for pair in raw_tied_pairs:
            if (
                not isinstance(pair, Sequence)
                or isinstance(pair, (str, bytes, bytearray))
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not isinstance(pair[1], str)
            ):
                raise RuntimeError(f"Malformed tied_pairs entry {pair!r} in {manifest_path}.")
            src_k, dst_k = pair[0], pair[1]
            if src_k not in resolved_by_key or dst_k not in resolved_by_key:
                raise RuntimeError(
                    f"tied_pairs entry [{src_k!r}, {dst_k!r}] references unknown key."
                )
            if src_k == dst_k:
                raise RuntimeError(
                    f"Self-tie tied_pairs entry [{src_k!r}, {dst_k!r}] in {manifest_path}."
                )
            if dst_k in parent_of:
                raise RuntimeError(
                    f"Duplicate or conflicting tied_pairs target {dst_k!r} in {manifest_path}."
                )
            cur = src_k
            while cur in parent_of:
                cur = parent_of[cur]
            if cur == dst_k:
                raise RuntimeError(
                    f"Cyclic tied_pairs entry [{src_k!r}, {dst_k!r}] in {manifest_path}."
                )
            src_shape, src_dtype = parsed_expected[src_k]
            dst_shape, dst_dtype = parsed_expected[dst_k]
            if (
                src_shape != dst_shape
                or src_dtype != dst_dtype
                or saved[src_k].shape != saved[dst_k].shape
                or saved[src_k].dtype != saved[dst_k].dtype
            ):
                raise RuntimeError(
                    f"tied_pairs entry [{src_k!r}, {dst_k!r}] has incompatible metadata "
                    f"({src_shape}/{src_dtype} vs {dst_shape}/{dst_dtype})."
                )
            if recomputed_records[src_k]["sha256"] != recomputed_records[dst_k]["sha256"]:
                raise RuntimeError(
                    f"tied_pairs entry [{src_k!r}, {dst_k!r}] has mismatched saved tensor "
                    "contents/SHA-256."
                )
            parent_of[dst_k] = src_k
            tied_dst_order.append(dst_k)

    # Canonicalize every transitive chain to its unique forest root & pre-resolve ALL re-tie targets
    # BEFORE mutating any attribute or parameter!
    canonical_tied_targets: list[tuple[str, str]] = []
    for dst_k in tied_dst_order:
        root_k = dst_k
        while root_k in parent_of:
            root_k = parent_of[root_k]
        canonical_tied_targets.append((root_k, dst_k))

    # Step 1: Map every resolvable key in expected_keys to its physical (id(parent), leaf) slot.
    # Keys from custom named_parameters() that do not resolve to an actual attribute/parameter slot
    # are simply omitted (so valid non-retied custom modules are never broken).
    slot_by_key: dict[str, tuple[Any, str]] = {}
    slot_to_keys: dict[tuple[int, str], list[str]] = {}
    for key in sorted(expected_keys):
        actual_name, live_param = resolved_by_key[key]
        parent_leaf = _resolve_parent_and_leaf(root, actual_name)
        if (
            parent_leaf is not None
            and getattr(parent_leaf[0], parent_leaf[1], None) is live_param
            and (
                not isinstance(parent_leaf[0], torch.nn.Module)
                or (
                    isinstance(getattr(parent_leaf[0], "_parameters", None), Mapping)
                    and parent_leaf[0]._parameters.get(parent_leaf[1]) is live_param
                )
            )
        ):
            slot_by_key[key] = parent_leaf
            slot_to_keys.setdefault((id(parent_leaf[0]), parent_leaf[1]), []).append(key)

    # Step 2: Build strictly slot-deduplicated retie_ops & detect conflicting slot targets (D2)
    # and invalid nn.Module setattr payloads (R2-I3-N3) strictly BEFORE any mutation.
    retie_ops: list[tuple[Any, str, Any]] = []
    retie_slot_target: dict[tuple[int, str], tuple[str, Any]] = {}
    for root_k, dst_k in canonical_tied_targets:
        root_name, root_param = resolved_by_key[root_k]
        dst_name, dst_param = resolved_by_key[dst_k]
        if root_param is not dst_param:
            if root_param.dtype != dst_param.dtype or root_param.device != dst_param.device:
                raise RuntimeError(
                    f"Cannot re-tie parameter {dst_k!r} ({dst_name!r}, "
                    f"{dst_param.dtype}/{dst_param.device}) to {root_k!r} ({root_name!r}, "
                    f"{root_param.dtype}/{root_param.device}): live parameter dtype/device mismatch."
                )
            parent_leaf = slot_by_key.get(dst_k)
            if parent_leaf is None:
                raise RuntimeError(
                    f"Unable to re-tie parameter {dst_k!r} ({dst_name!r}) to {root_k!r}."
                )
            dst_parent, dst_leaf = parent_leaf
            if isinstance(dst_parent, torch.nn.Module) and (
                not isinstance(root_param, torch.nn.Parameter)
                or getattr(root_param, "grad_fn", None) is not None
            ):
                raise RuntimeError(
                    f"Unable to re-tie parameter {dst_k!r} ({dst_name!r}) to {root_k!r}: "
                    "target must be a leaf torch.nn.Parameter."
                )
            slot = (id(dst_parent), dst_leaf)
            existing = retie_slot_target.get(slot)
            if existing is not None:
                existing_root_k, existing_root_param = existing
                if existing_root_param is not root_param:
                    raise RuntimeError(
                        f"Conflicting tied_pairs re-tie on shared parameter slot "
                        f"{dst_name!r}: {dst_k!r} -> {root_k!r} conflicts with earlier "
                        f"re-tie to {existing_root_k!r}."
                    )
                continue
            retie_slot_target[slot] = (root_k, root_param)
            retie_ops.append((dst_parent, dst_leaf, root_param))

    # Step 3: Simulate exact post-setattr live parameter mapping by propagating every mutated
    # physical slot to ALL keys sharing that slot (PEFT .base_layer. dual-keys & shared submodules).
    final_param_by_key: dict[str, Any] = {
        key: resolved_by_key[key][1] for key in expected_keys
    }
    for slot, (_root_k, root_param) in retie_slot_target.items():
        for aliased_key in slot_to_keys.get(slot, ()):
            final_param_by_key[aliased_key] = root_param

    # Step 4: Verify post-propagation tie invariant (D3) — catches any case where a forest root's
    # own physical slot was overwritten by another retie_op, or where an already-equal pair was
    # broken when a shared slot was rebound.
    for root_k, dst_k in canonical_tied_targets:
        if final_param_by_key[dst_k] is not final_param_by_key[root_k]:
            raise RuntimeError(
                f"Conflicting tied_pairs on shared parameter slot: re-tying breaks "
                f"required tie between {root_k!r} and {dst_k!r}."
            )

    # Step 5: Post-retie live-parameter collision & overlap pre-check over final_param_by_key.
    # Catches internal memory overlap (0-stride & positive-stride), same-object ties (incl.
    # 0-element tensors), and any overlapping storage byte range (transposed views, overlapping
    # slices, dtype-cast views, conj/neg aliases, cross-storage frombuffer overlaps).
    owner_by_id: dict[int, str] = {}
    spans_by_device: dict[str, list[tuple[int, int, str, Any]]] = {}
    for key in sorted(expected_keys):
        param = final_param_by_key[key]
        if _has_internal_memory_overlap(param):
            raise RuntimeError(
                f"Live parameter for {key!r} has internal memory overlap "
                f"(shape={tuple(int(d) for d in param.shape)}, "
                f"stride={tuple(int(s) for s in param.stride())}); "
                "clone/materialize the parameter before calling load_arch_mod_state()."
            )
        pid = id(param)
        prev_k = owner_by_id.get(pid)
        if prev_k is not None:
            if (
                saved[prev_k].shape != saved[key].shape
                or saved[prev_k].dtype != saved[key].dtype
                or recomputed_records[prev_k]["sha256"] != recomputed_records[key]["sha256"]
            ):
                raise RuntimeError(
                    f"Live parameters for {prev_k!r} and {key!r} are tied/aliased on the target "
                    "model but have different saved checkpoint tensors; untie the target model or "
                    "fix the checkpoint before calling load_arch_mod_state()."
                )
        else:
            owner_by_id[pid] = key

        span = _tensor_storage_byte_span(param)
        if span is not None:
            dev_str, start_addr, end_addr = span
            spans_by_device.setdefault(dev_str, []).append((start_addr, end_addr, key, param))

    # O(N log N) sweep-line per device catching ALL overlapping byte ranges.
    for _dev_str, entries in spans_by_device.items():
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        active_end = -1
        active_key: str | None = None
        active_view_key: tuple[Any, ...] | None = None
        for start_addr, end_addr, key, param in entries:
            view_key = _tensor_exact_view_key(param)
            if active_key is not None and start_addr < active_end:
                if (
                    active_view_key != view_key
                    or saved[active_key].shape != saved[key].shape
                    or saved[active_key].dtype != saved[key].dtype
                    or recomputed_records[active_key]["sha256"]
                    != recomputed_records[key]["sha256"]
                ):
                    raise RuntimeError(
                        f"Live parameters for {active_key!r} and {key!r} share overlapping "
                        "storage with incompatible view layouts or differing saved checkpoint "
                        "tensors; untie/clone the target parameters or fix the checkpoint "
                        "before calling load_arch_mod_state()."
                    )
            else:
                active_end = end_addr
                active_key = key
                active_view_key = view_key

    # Step 6: Transactional in-place re-tie & copy preserving registered backward hooks & identity.
    # Every slot in retie_ops is unique (commuting setattr ops) and live_param comes strictly from
    # final_param_by_key (NEVER stale resolved_by_key or _orig_param -> zero detached orphan copies).
    with torch.no_grad():
        for dst_parent, dst_leaf, root_param in retie_ops:
            setattr(dst_parent, dst_leaf, root_param)

        copied_param_ids: set[int] = set()
        copied_view_keys: set[tuple[Any, ...]] = set()
        for key, _actual_name, _orig_param, saved_tensor in validated_plan:
            live_param = final_param_by_key[key]
            pid = id(live_param)
            view_key = _tensor_exact_view_key(live_param)
            if pid in copied_param_ids or (
                view_key is not None and view_key in copied_view_keys
            ):
                continue
            live_param.copy_(saved_tensor.to(device=live_param.device, dtype=live_param.dtype))
            copied_param_ids.add(pid)
            if view_key is not None:
                copied_view_keys.add(view_key)

    return {
        "loaded_tensors": len(validated_plan),
        "tensor_names": [key for key, _, _, _ in validated_plan],
        "weights_sha256": expected_agg_sha,
        "manifest_path": str(manifest_path),
        "weights_path": str(weights_path),
    }


# ---------------------------------------------------------------------------
# Post-PEFT trainability restoration (Contract C4)
# ---------------------------------------------------------------------------


def _has_slice_grad_mask_hook(param: Any) -> bool:
    hooks = getattr(param, "_backward_hooks", None)
    if not isinstance(hooks, Mapping):
        return False
    return any(
        isinstance(h, (_RowSliceGradMaskHook, _ColSliceGradMaskHook)) for h in hooks.values()
    )


def ensure_arch_mod_params_trainable(model: Any) -> list[str]:
    """Re-enable ``requires_grad=True`` on arch-mod-owned trainable parameters after PEFT attach.

    Honors per-module ``_obf_re_rl_train_enabled``, ``_obf_re_rl_train_new_slice_only``,
    and ``_obf_re_rl_train_new_tokens_only`` flags, idempotently re-attaches missing
    ``_RowSliceGradMaskHook`` / ``_ColSliceGradMaskHook`` hooks if dropped by PyTorch
    ``copy.deepcopy`` or ``pickle``, and strictly refuses to unfreeze MoE routers,
    PLE/vision towers, non-floating-point quantized weights, or unrelated frozen base
    parameters.
    """
    root = _unwrap_peft_model(model)
    enabled_names: set[str] = set()

    def _enable_module(
        mod_prefix: str,
        mod: Any,
        *,
        skip_down_bias: bool = False,
        shared_expert_slice_cut: int | None = None,
        row_mask_cut: int | None = None,
    ) -> None:
        for local_name, param in mod.named_parameters(remove_duplicate=False):
            full_name = _join_attr_path(mod_prefix, local_name)
            if _is_peft_adapter_param(full_name):
                continue
            if not (param.is_floating_point() or param.is_complex()):
                continue
            if _is_router_param_name(full_name) or _is_ple_or_vision_param_name(full_name):
                continue
            canon_local = _canonicalize_param_name(local_name)
            if skip_down_bias and canon_local == "down_proj.bias":
                param.requires_grad = False
                continue
            param.requires_grad = True
            enabled_names.add(_canonicalize_param_name(full_name))

            # Idempotently heal slice grad-mask hooks if PyTorch deepcopy/pickle dropped them.
            if (
                shared_expert_slice_cut is not None
                and shared_expert_slice_cut > 0
                and not _has_slice_grad_mask_hook(param)
            ):
                if (
                    canon_local
                    in {"gate_proj.weight", "gate_proj.bias", "up_proj.weight", "up_proj.bias"}
                    and param.ndim >= 1
                    and int(param.shape[0]) > shared_expert_slice_cut
                ):
                    param.register_hook(_RowSliceGradMaskHook(shared_expert_slice_cut))
                elif (
                    canon_local == "down_proj.weight"
                    and param.ndim >= 2
                    and int(param.shape[1]) > shared_expert_slice_cut
                ):
                    param.register_hook(_ColSliceGradMaskHook(shared_expert_slice_cut))
            elif (
                row_mask_cut is not None
                and row_mask_cut > 0
                and canon_local in {"weight", "bias"}
                and param.ndim >= 1
                and int(param.shape[0]) > row_mask_cut
                and not _has_slice_grad_mask_hook(param)
            ):
                param.register_hook(_RowSliceGradMaskHook(row_mask_cut))

    for mod_name, mod in root.named_modules(remove_duplicate=False):
        if getattr(mod, "_obf_re_rl_expanded_shared_expert", False) and getattr(
            mod, "_obf_re_rl_train_enabled", True
        ):
            train_slice_only = bool(getattr(mod, "_obf_re_rl_train_new_slice_only", False))
            old_d_raw = getattr(mod, "_obf_re_rl_old_intermediate_size", None)
            slice_cut = (
                old_d_raw
                if (
                    train_slice_only
                    and isinstance(old_d_raw, int)
                    and not isinstance(old_d_raw, bool)
                    and old_d_raw > 0
                )
                else None
            )
            _enable_module(
                mod_name,
                mod,
                skip_down_bias=train_slice_only,
                shared_expert_slice_cut=slice_cut,
            )
        if getattr(mod, "_obf_re_rl_expanded_shared_expert_gate", False) and getattr(
            mod, "_obf_re_rl_train_enabled", True
        ):
            _enable_module(mod_name, mod)
        if getattr(mod, "_obf_re_rl_native_shared_expert", False):
            parent_train = bool(getattr(mod, "_obf_re_rl_train_enabled", True))
            for child_attr in ("shared_expert", "shared_expert_gate"):
                child = getattr(mod, child_attr, None)
                if child is not None and getattr(child, "_obf_re_rl_train_enabled", parent_train):
                    _enable_module(_join_attr_path(mod_name, child_attr), child)
        if getattr(mod, "_obf_re_rl_expanded_block", False) and getattr(
            mod, "_obf_re_rl_train_enabled", True
        ):
            _enable_module(mod_name, mod)
        if getattr(mod, "_obf_re_rl_aux_verifier_head", False) and getattr(
            mod, "_obf_re_rl_train_enabled", True
        ):
            _enable_module(mod_name, mod)
        if (
            getattr(mod, "_obf_re_rl_resized_embedding", False)
            or getattr(mod, "_obf_re_rl_resized_lm_head", False)
        ) and getattr(mod, "_obf_re_rl_train_enabled", True):
            train_new_only = bool(getattr(mod, "_obf_re_rl_train_new_tokens_only", False))
            old_v_raw = getattr(mod, "_obf_re_rl_old_vocab_size", None)
            vocab_cut = (
                old_v_raw
                if (
                    train_new_only
                    and isinstance(old_v_raw, int)
                    and not isinstance(old_v_raw, bool)
                    and old_v_raw > 0
                )
                else None
            )
            _enable_module(mod_name, mod, row_mask_cut=vocab_cut)
        if hasattr(mod, "shared_domain_expert_down") and getattr(
            mod, "_obf_re_rl_train_enabled", True
        ):
            for local_name, param in mod.named_parameters(remove_duplicate=False):
                if "shared_domain_expert" not in local_name:
                    continue
                full_name = _join_attr_path(mod_name, local_name)
                if _is_peft_adapter_param(full_name):
                    continue
                if not (param.is_floating_point() or param.is_complex()):
                    continue
                param.requires_grad = True
                enabled_names.add(_canonicalize_param_name(full_name))

    return sorted(enabled_names)


# ---------------------------------------------------------------------------
# Drift-free KL reference bypass: disable_arch_mods(model)
# ---------------------------------------------------------------------------


class _DisableNewTokenLogitsHook:
    """Pickleable temporary forward hook flooring new-vocab logits during ``ref_lp``."""

    def __init__(self, old_vocab_size: int, fill_value: float = -1e4) -> None:
        self.old_vocab_size = int(old_vocab_size)
        self.fill_value = float(fill_value)

    def _mask_tensor(self, tensor: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        if not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
            return tensor
        vocab_dim = int(tensor.shape[-1])
        if self.old_vocab_size >= vocab_dim:
            return tensor
        old_part = tensor[..., : self.old_vocab_size]
        new_part = torch.full_like(tensor[..., self.old_vocab_size :], self.fill_value)
        return torch.cat([old_part, new_part], dim=-1)

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        import torch  # type: ignore[import-not-found]

        if isinstance(output, torch.Tensor):
            return self._mask_tensor(output)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            return (self._mask_tensor(output[0]), *output[1:])
        return output


@contextlib.contextmanager
def disable_arch_mods(model: Any) -> Iterator[None]:
    """Temporarily bypass all added ``ARCH_MOD`` delta paths for drift-free ``ref_lp``.

    Guaranteed LIFO state restoration in ``finally:`` even if an exception is raised
    inside the ``with`` block. Pairs directly with ``model.disable_adapter()`` so
    ``with model.disable_adapter(), disable_arch_mods(model):`` recovers exact
    Step-0 base-policy logits and log-softmax probabilities over ``[:old_vocab]``.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    restore_stack: list[Callable[[], None]] = []
    seen_mods: set[int] = set()
    flag_seen: set[int] = set()
    lm_head_hooked: set[int] = set()
    zeroed_param_ids: set[int] = set()

    roots = [model]
    unwrapped = _unwrap_peft_model(model)
    if unwrapped is not model:
        roots.append(unwrapped)

    def _backup_and_zero_param(param: Any) -> None:
        if not param.is_floating_point():
            return
        pid = id(param)
        if pid in zeroed_param_ids:
            return
        zeroed_param_ids.add(pid)
        backup = param.detach().cpu().clone()
        with torch.no_grad():
            param.zero_()

        def _restore(p: Any = param, b: Any = backup) -> None:
            with torch.no_grad():
                p.copy_(b.to(device=p.device, dtype=p.dtype))

        restore_stack.append(_restore)

    try:
        for root in roots:
            for mod in root.modules():
                mod_id = id(mod)
                if mod_id in seen_mods:
                    continue
                seen_mods.add(mod_id)

                # 1 & 2. Legacy _SharedDomainExpertAdapter and ARCH-2 native shared expert.
                if (
                    hasattr(mod, "shared_domain_expert_down")
                    or getattr(mod, "_obf_re_rl_native_shared_expert", False)
                ) and mod_id not in flag_seen:
                    flag_seen.add(mod_id)
                    prev_flag = bool(getattr(mod, "_obf_re_rl_arch_mod_disabled", False))
                    mod._obf_re_rl_arch_mod_disabled = True

                    def _restore_flag(m: Any = mod, pf: bool = prev_flag) -> None:
                        m._obf_re_rl_arch_mod_disabled = pf

                    restore_stack.append(_restore_flag)

                # 3. ARCH-1+ expanded shared experts (both decoder AND MTP).
                if getattr(mod, "_obf_re_rl_expanded_shared_expert", False):
                    old_d = getattr(mod, "_obf_re_rl_old_intermediate_size", None)
                    down_mod = getattr(mod, "down_proj", None)
                    base_down = getattr(down_mod, "base_layer", down_mod) if down_mod is not None else None
                    if (
                        base_down is not None
                        and isinstance(old_d, int)
                        and hasattr(base_down, "weight")
                    ):
                        w = base_down.weight
                        if w.is_floating_point() and w.ndim >= 2 and int(w.shape[1]) > old_d:
                            slice_backup = w.detach()[:, old_d:].cpu().clone()
                            with torch.no_grad():
                                w[:, old_d:].zero_()

                            def _restore_slice(
                                weight: Any = w,
                                cut: int = old_d,
                                b: Any = slice_backup,
                            ) -> None:
                                with torch.no_grad():
                                    weight[:, cut:].copy_(b.to(device=weight.device, dtype=weight.dtype))

                            restore_stack.append(_restore_slice)

                # 4. identity_block_expansion & ARCH-4 expanded blocks.
                if getattr(mod, "_obf_re_rl_expanded_block", False):
                    zeroed_entries = getattr(mod, "_obf_re_rl_zeroed_projections", None)
                    named_params_map = dict(mod.named_parameters(remove_duplicate=False))
                    canon_params_map = {
                        _canonicalize_param_name(k): p
                        for k, p in named_params_map.items()
                        if not _is_peft_adapter_param(k)
                    }
                    if isinstance(zeroed_entries, Sequence) and not isinstance(
                        zeroed_entries, (str, bytes)
                    ):
                        for entry in zeroed_entries:
                            entry_str = str(entry)
                            sub = _get_nested_attr(mod, entry_str)
                            if isinstance(sub, nn.Module):
                                for p in sub.parameters():
                                    _backup_and_zero_param(p)
                            elif isinstance(sub, nn.Parameter):
                                _backup_and_zero_param(sub)
                            elif entry_str in named_params_map:
                                _backup_and_zero_param(named_params_map[entry_str])
                            elif entry_str in canon_params_map:
                                _backup_and_zero_param(canon_params_map[entry_str])

                # 5. ARCH-3 resized lm_head (supports both plain Linear and PEFT wrapper).
                base_layer = getattr(mod, "base_layer", None)
                if (
                    base_layer is not None
                    and getattr(base_layer, "_obf_re_rl_resized_lm_head", False)
                    and id(base_layer) not in lm_head_hooked
                ):
                    old_v = getattr(base_layer, "_obf_re_rl_old_vocab_size", None)
                    if isinstance(old_v, int) and old_v > 0:
                        lm_head_hooked.add(id(base_layer))
                        lm_head_hooked.add(mod_id)
                        handle = mod.register_forward_hook(
                            _DisableNewTokenLogitsHook(old_v, fill_value=-1e4)
                        )
                        restore_stack.append(handle.remove)
                elif getattr(mod, "_obf_re_rl_resized_lm_head", False) and mod_id not in lm_head_hooked:
                    old_v = getattr(mod, "_obf_re_rl_old_vocab_size", None)
                    if isinstance(old_v, int) and old_v > 0:
                        lm_head_hooked.add(mod_id)
                        handle = mod.register_forward_hook(
                            _DisableNewTokenLogitsHook(old_v, fill_value=-1e4)
                        )
                        restore_stack.append(handle.remove)

        yield
    finally:
        for restore_fn in reversed(restore_stack):
            restore_fn()


# ---------------------------------------------------------------------------
# Fair Cast unbiased FP32 -> BF16 stochastic rounding & error feedback
# ---------------------------------------------------------------------------


def _fair_cast_single_tensor(
    x: Any,
    *,
    seed: int = 0,
    error_feedback: Any | None = None,
) -> Any:
    import torch  # type: ignore[import-not-found]

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for fair_cast input, got {type(x).__name__}.")
    if error_feedback is not None:
        if not isinstance(error_feedback, torch.Tensor):
            raise TypeError(
                f"error_feedback must be a torch.Tensor, got {type(error_feedback).__name__}."
            )
        if tuple(error_feedback.shape) != tuple(x.shape):
            raise ValueError(
                f"error_feedback shape {tuple(error_feedback.shape)} does not match "
                f"tensor shape {tuple(x.shape)}."
            )

    x_f32 = x.detach().to(torch.float32)
    if error_feedback is not None:
        x_eff = x_f32 + error_feedback.detach().to(device=x_f32.device, dtype=torch.float32)
    else:
        x_eff = x_f32

    if int(x_eff.numel()) == 0:
        out = x_eff.to(torch.bfloat16)
        if error_feedback is not None:
            with torch.no_grad():
                error_feedback.zero_()
        return out

    finite_mask = torch.isfinite(x_eff)
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    # Clamp finite lanes to +/- BF16_MAX (preserves -0.0 sign bit & prevents carry overflow to inf).
    x_clamped = torch.clamp(x_eff, min=-bf16_max, max=bf16_max)
    safe_x = torch.where(finite_mask, x_clamped, torch.zeros_like(x_eff))
    # Use int64 unsigned 32-bit math (PyTorch CPU does not implement UInt32 add_stub!).
    bits_u32 = safe_x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    gen = torch.Generator(device=safe_x.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    rand16 = torch.randint(
        0,
        1 << 16,
        safe_x.shape,
        dtype=torch.int64,
        device=safe_x.device,
        generator=gen,
    )
    rounded_u32 = (bits_u32 + rand16) & 0xFFFF0000
    rounded_f32 = rounded_u32.to(torch.int32).view(torch.float32)
    out_bf16 = torch.where(finite_mask, rounded_f32.to(torch.bfloat16), x_eff.to(torch.bfloat16))

    if error_feedback is not None:
        residual = torch.where(
            finite_mask,
            x_clamped - out_bf16.to(torch.float32),
            torch.zeros_like(x_eff),
        )
        with torch.no_grad():
            error_feedback.copy_(
                residual.to(device=error_feedback.device, dtype=error_feedback.dtype)
            )

    return out_bf16


def fair_cast_export_bf16(
    fp32_params: Any,
    bf16_target: Any | None = None,
    seed: int = 0,
    error_feedback: Any | None = None,
) -> Any:
    """Unbiased IEEE-754 stochastic rounding FP32 -> BF16 with optional error feedback.

    Supports a single ``torch.Tensor``, ``Mapping[str, torch.Tensor]`` (iterated in
    sorted key order for order-independent determinism), or ``Sequence[torch.Tensor]``.
    Pre-validates all container types, element types, and tensor shapes transactionally
    before mutating any target or error-feedback buffer.
    """
    import torch  # type: ignore[import-not-found]

    if isinstance(fp32_params, torch.Tensor):
        src_shape = tuple(fp32_params.shape)
        if bf16_target is not None:
            if not isinstance(bf16_target, torch.Tensor):
                raise TypeError(
                    "bf16_target must be a torch.Tensor when fp32_params is a Tensor, "
                    f"got {type(bf16_target).__name__}."
                )
            if tuple(bf16_target.shape) != src_shape:
                raise ValueError(
                    f"bf16_target shape {tuple(bf16_target.shape)} does not match "
                    f"fp32_params shape {src_shape}."
                )
        if error_feedback is not None:
            if not isinstance(error_feedback, torch.Tensor):
                raise TypeError(
                    "error_feedback must be a torch.Tensor when fp32_params is a Tensor, "
                    f"got {type(error_feedback).__name__}."
                )
            if tuple(error_feedback.shape) != src_shape:
                raise ValueError(
                    f"error_feedback shape {tuple(error_feedback.shape)} does not match "
                    f"fp32_params shape {src_shape}."
                )
        seed_int = int(seed)
        out = _fair_cast_single_tensor(fp32_params, seed=seed_int, error_feedback=error_feedback)
        if bf16_target is not None:
            with torch.no_grad():
                bf16_target.copy_(out.to(device=bf16_target.device, dtype=bf16_target.dtype))
            return bf16_target
        return out

    if isinstance(fp32_params, Mapping):
        sorted_keys = sorted(fp32_params.keys())
        key_set = set(sorted_keys)
        if bf16_target is not None:
            if not isinstance(bf16_target, Mapping):
                raise TypeError("bf16_target must be a Mapping when fp32_params is a Mapping.")
            if set(bf16_target.keys()) != key_set:
                raise ValueError("bf16_target keys do not match fp32_params keys.")
        if error_feedback is not None:
            if not isinstance(error_feedback, Mapping):
                raise TypeError("error_feedback must be a Mapping when fp32_params is a Mapping.")
            if set(error_feedback.keys()) != key_set:
                raise ValueError("error_feedback keys do not match fp32_params keys.")

        # Transactional pre-validation: verify every entry BEFORE mutating any buffer!
        validated_map: list[tuple[Any, Any, Any | None, Any | None]] = []
        for key in sorted_keys:
            src = fp32_params[key]
            if not isinstance(src, torch.Tensor):
                raise TypeError(
                    f"fp32_params[{key!r}] must be a torch.Tensor, got {type(src).__name__}."
                )
            src_shape = tuple(src.shape)
            tgt: Any | None = None
            if bf16_target is not None:
                tgt = bf16_target[key]
                if not isinstance(tgt, torch.Tensor):
                    raise TypeError(
                        f"bf16_target[{key!r}] must be a torch.Tensor, got {type(tgt).__name__}."
                    )
                if tuple(tgt.shape) != src_shape:
                    raise ValueError(
                        f"bf16_target[{key!r}] shape {tuple(tgt.shape)} != {src_shape}."
                    )
            ef: Any | None = None
            if error_feedback is not None:
                ef = error_feedback[key]
                if not isinstance(ef, torch.Tensor):
                    raise TypeError(
                        f"error_feedback[{key!r}] must be a torch.Tensor, got {type(ef).__name__}."
                    )
                if tuple(ef.shape) != src_shape:
                    raise ValueError(
                        f"error_feedback[{key!r}] shape {tuple(ef.shape)} != {src_shape}."
                    )
            validated_map.append((key, src, tgt, ef))

        seed_int = int(seed)
        result_map: dict[Any, Any] = {}
        for idx, (key, src, tgt, ef) in enumerate(validated_map):
            out = _fair_cast_single_tensor(src, seed=seed_int + idx, error_feedback=ef)
            if tgt is not None:
                with torch.no_grad():
                    tgt.copy_(out.to(device=tgt.device, dtype=tgt.dtype))
            else:
                result_map[key] = out
        return bf16_target if bf16_target is not None else result_map

    if isinstance(fp32_params, Sequence) and not isinstance(fp32_params, (str, bytes, bytearray)):
        n = len(fp32_params)
        if bf16_target is not None:
            if not isinstance(bf16_target, Sequence) or isinstance(
                bf16_target, (str, bytes, bytearray)
            ):
                raise TypeError(
                    "bf16_target must be a non-str/bytes Sequence when fp32_params is a Sequence, "
                    f"got {type(bf16_target).__name__}."
                )
            if len(bf16_target) != n:
                raise ValueError(
                    f"bf16_target sequence length ({len(bf16_target)}) must match "
                    f"fp32_params length ({n})."
                )
        if error_feedback is not None:
            if not isinstance(error_feedback, Sequence) or isinstance(
                error_feedback, (str, bytes, bytearray)
            ):
                raise TypeError(
                    "error_feedback must be a non-str/bytes Sequence when fp32_params is a Sequence, "
                    f"got {type(error_feedback).__name__}."
                )
            if len(error_feedback) != n:
                raise ValueError(
                    f"error_feedback sequence length ({len(error_feedback)}) must match "
                    f"fp32_params length ({n})."
                )

        # Transactional pre-validation: verify every element BEFORE mutating any buffer!
        validated_seq: list[tuple[Any, Any | None, Any | None]] = []
        for idx, src in enumerate(fp32_params):
            if not isinstance(src, torch.Tensor):
                raise TypeError(
                    f"fp32_params[{idx}] must be a torch.Tensor, got {type(src).__name__}."
                )
            src_shape = tuple(src.shape)
            tgt = None
            if bf16_target is not None:
                tgt = bf16_target[idx]
                if not isinstance(tgt, torch.Tensor):
                    raise TypeError(
                        f"bf16_target[{idx}] must be a torch.Tensor, got {type(tgt).__name__}."
                    )
                if tuple(tgt.shape) != src_shape:
                    raise ValueError(
                        f"bf16_target[{idx}] shape {tuple(tgt.shape)} != {src_shape}."
                    )
            ef = None
            if error_feedback is not None:
                ef = error_feedback[idx]
                if not isinstance(ef, torch.Tensor):
                    raise TypeError(
                        f"error_feedback[{idx}] must be a torch.Tensor, got {type(ef).__name__}."
                    )
                if tuple(ef.shape) != src_shape:
                    raise ValueError(
                        f"error_feedback[{idx}] shape {tuple(ef.shape)} != {src_shape}."
                    )
            validated_seq.append((src, tgt, ef))

        seed_int = int(seed)
        result_seq: list[Any] = []
        for idx, (src, tgt, ef) in enumerate(validated_seq):
            out = _fair_cast_single_tensor(src, seed=seed_int + idx, error_feedback=ef)
            if tgt is not None:
                with torch.no_grad():
                    tgt.copy_(out.to(device=tgt.device, dtype=tgt.dtype))
            else:
                result_seq.append(out)
        return bf16_target if bf16_target is not None else result_seq

    raise TypeError(
        f"fair_cast_export_bf16 expected Tensor, Mapping, or Sequence; got {type(fp32_params).__name__}."
    )


# ---------------------------------------------------------------------------
# Standalone Qwen3Moe auto_map emitter & vLLM merged checkpoint exporter
# ---------------------------------------------------------------------------


_QWEN3_MOE_SHARED_AUTO_MAP_SOURCE = '''"""Standalone Hugging Face auto_map for Qwen3Moe with native vLLM shared experts (ARCH-2).

Matches ``vllm v0.34.0`` ``qwen3_moe.py:177-197`` bit-for-bit:
    ``output = routed_out + sigmoid(shared_expert_gate(h)) * shared_expert(h)``
while keeping ``"architectures": ["Qwen3MoeForCausalLM"]`` in ``config.json`` so
stock vLLM loads natively with ``trust_remote_code=False``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_TRANSFORMERS = True
try:
    from transformers import Qwen3MoeConfig as _BaseQwen3MoeConfig
    from transformers import Qwen3MoeForCausalLM as _BaseQwen3MoeForCausalLM
except ImportError:
    try:
        from transformers.models.qwen3_moe.configuration_qwen3_moe import (
            Qwen3MoeConfig as _BaseQwen3MoeConfig,
        )
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            Qwen3MoeForCausalLM as _BaseQwen3MoeForCausalLM,
        )
    except ImportError:
        _HAS_TRANSFORMERS = False
        _BaseQwen3MoeConfig = object  # type: ignore[assignment,misc]
        _BaseQwen3MoeForCausalLM = nn.Module  # type: ignore[assignment,misc]


class Qwen3MoeSharedConfig(_BaseQwen3MoeConfig):  # type: ignore[misc]
    """Qwen3MoeConfig carrying ``shared_expert_intermediate_size`` for ARCH-2."""

    model_type = "qwen3_moe"

    def __init__(self, shared_expert_intermediate_size: int = 0, **kwargs: Any) -> None:
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "transformers with Qwen3MoeConfig is required to instantiate Qwen3MoeSharedConfig."
            )
        super().__init__(**kwargs)
        self.shared_expert_intermediate_size = int(shared_expert_intermediate_size)


class Qwen3MoeSharedExpertMLP(nn.Module):
    """Native SwiGLU shared expert matching vLLM ``Qwen3MoeMLP`` parameter keys."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.up_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class _Qwen3MoeSharedForwardHook:
    """Pickleable ``with_kwargs=True`` hook adding gated shared-expert deltas."""

    def __call__(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> Any:
        if getattr(module, "_obf_re_rl_arch_mod_disabled", False):
            return output
        shared_expert = getattr(module, "shared_expert", None)
        shared_gate = getattr(module, "shared_expert_gate", None)
        if shared_expert is None or shared_gate is None:
            return output

        hidden_states: Any = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if hidden_states is None and kwargs:
            for key in ("hidden_states", "x", "input", "inputs"):
                val = kwargs.get(key)
                if isinstance(val, torch.Tensor):
                    hidden_states = val
                    break
        if not isinstance(hidden_states, torch.Tensor):
            return output

        ref_param = next((p for p in shared_expert.parameters() if p.is_floating_point()), None)
        x_in = hidden_states
        if ref_param is not None and (
            x_in.device != ref_param.device or x_in.dtype != ref_param.dtype
        ):
            x_in = x_in.to(device=ref_param.device, dtype=ref_param.dtype)

        shared_out = F.sigmoid(shared_gate(x_in)) * shared_expert(x_in)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            out0 = output[0]
            if shared_out.device != out0.device or shared_out.dtype != out0.dtype:
                shared_out = shared_out.to(device=out0.device, dtype=out0.dtype)
            return (out0 + shared_out, *output[1:])
        if isinstance(output, torch.Tensor):
            if shared_out.device != output.device or shared_out.dtype != output.dtype:
                shared_out = shared_out.to(device=output.device, dtype=output.dtype)
            return output + shared_out
        return output


class Qwen3MoeSharedForCausalLM(_BaseQwen3MoeForCausalLM):  # type: ignore[misc]
    """Qwen3MoeForCausalLM attaching native ``shared_expert`` + ``shared_expert_gate``."""

    config_class = Qwen3MoeSharedConfig

    def __init__(self, config: Any) -> None:
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "transformers with Qwen3MoeForCausalLM is required to instantiate "
                "Qwen3MoeSharedForCausalLM."
            )
        super().__init__(config)
        d_sh = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        if d_sh <= 0:
            return
        hidden_size = int(getattr(config, "hidden_size", 0))
        mlp_only = {int(i) for i in (getattr(config, "mlp_only_layers", None) or ())}
        layers = getattr(getattr(self, "model", None), "layers", None)
        if layers is None:
            return
        for idx, layer in enumerate(layers):
            if idx in mlp_only:
                continue
            mlp = getattr(layer, "mlp", None)
            if mlp is None or getattr(mlp, "shared_expert", None) is not None:
                continue
            if getattr(mlp, "experts", None) is None and getattr(mlp, "gate", None) is None:
                continue
            ref_param = next((p for p in mlp.parameters() if p.is_floating_point()), None)
            device = ref_param.device if ref_param is not None else torch.device("cpu")
            dtype = ref_param.dtype if ref_param is not None else torch.float32
            mlp.shared_expert = Qwen3MoeSharedExpertMLP(
                hidden_size=hidden_size,
                intermediate_size=d_sh,
                device=device,
                dtype=dtype,
            )
            mlp.shared_expert_gate = nn.Linear(
                hidden_size, 1, bias=False, device=device, dtype=dtype
            )
            if device.type != "meta":
                nn.init.zeros_(mlp.shared_expert.down_proj.weight)
                nn.init.zeros_(mlp.shared_expert_gate.weight)
            mlp._obf_re_rl_native_shared_expert = True
            mlp._obf_re_rl_arch_mod_disabled = False
            mlp.register_forward_hook(_Qwen3MoeSharedForwardHook(), with_kwargs=True)


if _HAS_TRANSFORMERS:
    Qwen3MoeSharedConfig.register_for_auto_class("AutoConfig")
    Qwen3MoeSharedForCausalLM.register_for_auto_class("AutoModelForCausalLM")
'''


def emit_qwen3_moe_shared_auto_map(
    out_dir: str | Path,
    config_dict: Mapping[str, Any] | None = None,
) -> Path:
    """Emit standalone ``modeling_qwen3_moe_shared.py`` and patch ``config.json`` ``auto_map``.

    Preserves ``"architectures": ["Qwen3MoeForCausalLM"]``, ``"model_type": "qwen3_moe"``,
    and ``"shared_expert_intermediate_size"`` so stock ``vllm v0.34.0`` loads natively
    with ``trust_remote_code=False`` while HF PyTorch loads identically via ``auto_map``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    module_path = out_path / _AUTO_MAP_FILENAME
    _atomic_write_text(module_path, _QWEN3_MOE_SHARED_AUTO_MAP_SOURCE)

    config_path = out_path / "config.json"
    merged_cfg: dict[str, Any] = {}
    if config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            merged_cfg.update(loaded)
    if config_dict is not None:
        merged_cfg.update(dict(config_dict))

    if not merged_cfg.get("architectures"):
        merged_cfg["architectures"] = ["Qwen3MoeForCausalLM"]
    if not merged_cfg.get("model_type"):
        merged_cfg["model_type"] = "qwen3_moe"

    existing_auto_map = merged_cfg.get("auto_map")
    auto_map: dict[str, str] = (
        dict(existing_auto_map) if isinstance(existing_auto_map, Mapping) else {}
    )
    auto_map["AutoConfig"] = "modeling_qwen3_moe_shared.Qwen3MoeSharedConfig"
    auto_map["AutoModelForCausalLM"] = "modeling_qwen3_moe_shared.Qwen3MoeSharedForCausalLM"
    merged_cfg["auto_map"] = auto_map

    _atomic_write_text(config_path, json.dumps(merged_cfg, indent=2, sort_keys=True) + "\n")
    return module_path


def _serialize_config_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _serialize_config_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_serialize_config_value(v) for v in val]
    if callable(getattr(val, "to_dict", None)):
        return _serialize_config_value(val.to_dict())
    if hasattr(val, "__dict__"):
        return {
            str(k): _serialize_config_value(v)
            for k, v in vars(val).items()
            if not str(k).startswith("_")
        }
    return str(val)


def _extract_config_dict(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    serialized = _serialize_config_value(cfg)
    return serialized if isinstance(serialized, dict) else {}


def export_vllm_merged_checkpoint(
    model: Any,
    tokenizer: Any | None,
    out_dir: str | Path,
    *,
    fair_cast: bool = True,
    fair_cast_seed: int = 0,
    emit_auto_map: bool = True,
) -> dict[str, Any]:
    """Merge PEFT, strip training-only ``aux_verifier_head``, Fair-Cast BF16, and export for vLLM.

    Non-destructively strips ``aux_verifier_head.*`` keys from the exported state dict,
    preserves ``"architectures": ["Qwen3_5MoeForConditionalGeneration"]`` and ``"text_config"``
    verbatim, emits ``modeling_qwen3_moe_shared.py`` + ``auto_map`` when exporting an
    ARCH-2 ``Qwen3Moe`` checkpoint, and writes atomic ``pytorch_model.bin`` + ``config.json``
    (zero ``safetensors`` hard dependency).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "merge_and_unload") and callable(model.merge_and_unload):
        merged = model.merge_and_unload()
    else:
        merged = _unwrap_peft_model(model)

    # Identify all training-only auxiliary value head prefixes without mutating `merged`.
    aux_prefixes: set[str] = {"aux_verifier_head"}
    for mod_name, submod in merged.named_modules():
        if mod_name and getattr(submod, "_obf_re_rl_aux_verifier_head", False):
            aux_prefixes.add(mod_name)

    def _is_aux_key(key: str) -> bool:
        for prefix in aux_prefixes:
            if key == prefix or key.startswith(f"{prefix}.") or f".{prefix}." in key:
                return True
        return False

    raw_sd = merged.state_dict()
    stripped_aux_keys: list[str] = []
    kept_keys: list[str] = []
    for key in sorted(raw_sd.keys()):
        if _is_aux_key(key):
            stripped_aux_keys.append(key)
            continue
        if _is_peft_adapter_param(key):
            raise RuntimeError(
                f"Unmerged PEFT adapter parameter {key!r} found during export_vllm_merged_checkpoint."
            )
        kept_keys.append(key)

    # Export tensors in sorted key order, preserving bit-exact equality for tied weights.
    export_sd: dict[str, Any] = {}
    tensor_records: dict[str, dict[str, Any]] = {}
    tied_cache: dict[tuple[Any, ...], Any] = {}
    float_idx = 0

    for key in kept_keys:
        raw_t = raw_sd[key]
        tie_sig = _tensor_exact_view_key(raw_t)

        if tie_sig is not None and tie_sig in tied_cache:
            exported_t = tied_cache[tie_sig]
        else:
            if fair_cast and raw_t.is_floating_point():
                cast_t = _fair_cast_single_tensor(
                    raw_t,
                    seed=int(fair_cast_seed) + float_idx,
                )
                float_idx += 1
                exported_t = _clone_plain_cpu_tensor(cast_t)
            else:
                exported_t = _clone_plain_cpu_tensor(raw_t)
            if tie_sig is not None:
                tied_cache[tie_sig] = exported_t

        export_sd[key] = exported_t
        tensor_records[key] = {
            "shape": [int(d) for d in exported_t.shape],
            "dtype": str(exported_t.dtype),
            "numel": int(exported_t.numel()),
            "sha256": _tensor_sha256(exported_t),
        }

    weights_sha256 = _aggregate_state_sha256(tensor_records)
    weights_path = out_path / "pytorch_model.bin"
    _atomic_torch_save(export_sd, weights_path)

    config_dict = _extract_config_dict(merged)
    archs = list(config_dict.get("architectures") or [])
    model_type = str(config_dict.get("model_type") or "")
    text_cfg_dict = (
        config_dict.get("text_config")
        if isinstance(config_dict.get("text_config"), Mapping)
        else config_dict
    )
    d_sh = int(
        text_cfg_dict.get("shared_expert_intermediate_size")
        or config_dict.get("shared_expert_intermediate_size")
        or 0
    )
    is_qwen3_moe = ("Qwen3MoeForCausalLM" in archs) or (model_type.lower() == "qwen3_moe")

    auto_map_path: Path | None = None
    if emit_auto_map and is_qwen3_moe and d_sh > 0:
        auto_map_path = emit_qwen3_moe_shared_auto_map(out_path, config_dict=config_dict)
    else:
        _atomic_write_text(
            out_path / "config.json",
            json.dumps(config_dict, indent=2, sort_keys=True) + "\n",
        )

    if tokenizer is not None and callable(getattr(tokenizer, "save_pretrained", None)):
        tokenizer.save_pretrained(str(out_path))

    vllm_native = not any(
        "shared_domain_expert" in k or ".base_module." in k for k in export_sd
    )

    return {
        "out_dir": str(out_path),
        "weights_file": str(weights_path),
        "vllm_native": vllm_native,
        "stripped_aux_keys": sorted(stripped_aux_keys),
        "auto_map_path": str(auto_map_path) if auto_map_path is not None else None,
        "fair_cast_applied": bool(fair_cast),
        "weights_sha256": weights_sha256,
        "config_summary": {
            "architectures": archs,
            "model_type": config_dict.get("model_type"),
            "has_text_config": isinstance(config_dict.get("text_config"), Mapping),
            "shared_expert_intermediate_size": d_sh,
            "mlp_only_layers": list(
                text_cfg_dict.get("mlp_only_layers")
                or config_dict.get("mlp_only_layers")
                or []
            ),
            "vocab_size": text_cfg_dict.get("vocab_size", config_dict.get("vocab_size")),
            "num_hidden_layers": text_cfg_dict.get(
                "num_hidden_layers", config_dict.get("num_hidden_layers")
            ),
            "tensor_count": len(export_sd),
        },
    }
