"""Blue Level-2 LLVM-18 New-Pass-Manager obfuscation pass registry & build helper.

Registers the nine clean-room Apache-2.0 LLVM-18 passes implemented in
``ObfPassPlugin.cpp`` into :data:`obf_re_rl.registry.OBF_PASS_REGISTRY`:

* ``mba_sub``     — Mixed Boolean-Arithmetic substitution for integer add/sub/xor/and/or
* ``const_enc``   — Integer constant splitting via opaque volatile key-table arithmetic (v2: affine/classic + arg_mix)
* ``bcf``         — Bogus Control Flow guarded by mathematically invariant opaque predicates
* ``cff``         — Control-Flow Flattening into a state-variable switch dispatcher (with optional MBA-coupled transitions)
* ``ind_br``      — Key-encrypted PC-relative indirect branch jump table
* ``bb_split``    — Basic block splitting with opaque guards and Fisher-Yates block shuffling
* ``inst_sub``    — Instruction substitution (affine wrapping, 3-var MBA, bijective poly_mba, shift/cmp rewriting)
* ``opaque_loop`` — Bounded involutive decoy loop insertion with live data dependency
* ``stack_alias`` — Thread-safe Entry-block stack array pointer-aliasing confusion with decoy neighbor reads

Supports ordered schedules up to ``MAX_PIPELINE_STEPS`` (12), per-step ``region``
targeting (``all``, ``non_loop``, ``loops_only``, ``entry_only``), and single- or
``dual_stage`` (``pre_o2`` + ``optimizer_last``) execution.

At runtime inside Docker, ``/opt/obf/libObfPass.so`` is pre-built during image
construction so ``--read-only`` / ``--network none`` containers never need
``llvm-18-dev`` at runtime. On a local dev host with ``llvm-18-dev``,
:func:`find_pass_plugin` compiles and caches ``libObfPass.so`` automatically.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...protocol import (
    MAX_PIPELINE_STEPS,
    SUPPORTED_OBF_PASSES,
    ObfPassStep,
    PassPipelineSpec,
)
from ...registry import OBF_PASS_REGISTRY

DOCKER_PLUGIN_PATH = Path("/opt/obf/libObfPass.so")
PLUGIN_SOURCE_PATH = Path(__file__).with_name("ObfPassPlugin.cpp")
PLUGIN_BUILD_SCRIPT = Path(__file__).with_name("build_plugin.sh")

VALID_REGIONS: frozenset[str] = frozenset({"all", "non_loop", "loops_only", "entry_only"})
_VALID_STAGES: frozenset[str] = frozenset({"pre_o2", "optimizer_last"})
_VALID_PIPELINE_STAGES: frozenset[str] = frozenset(
    {"pre_o2", "post_o2", "optimizer_last", "dual_stage"}
)
_MBA_VALID_OPS: frozenset[str] = frozenset({"add", "sub", "xor", "and", "or"})
_INST_SUB_VALID_OPS: frozenset[str] = frozenset(
    {"add", "sub", "xor", "and", "or", "shl", "lshr", "ashr", "icmp"}
)
_VALID_OPS = _MBA_VALID_OPS
_SAFE_IDENT_RE = re.compile(r"\A[a-zA-Z0-9_-]+\Z")
_UINT64_MAX: int = (1 << 64) - 1


def _as_builtin_int(val: int) -> int:
    return val if type(val) is int else int.__int__(val)


def _as_builtin_float(val: float) -> float:
    return val if type(val) is float else float.__float__(val)


def _as_builtin_str(val: str) -> str:
    return (
        val
        if type(val) is str
        else str.encode(val, "utf-8", "surrogatepass").decode("utf-8", "surrogatepass")
    )


def _reject_newlines(pass_name: str, key: str, val: str) -> None:
    raw = _as_builtin_str(val)
    if "\n" in raw or "\r" in raw:
        raise ValueError(
            f"Pass {pass_name!r} param {key!r} must not contain newlines, got {raw!r}"
        )


def _parse_prob(pass_name: str, val: Any) -> str:
    if isinstance(val, bool):
        raise ValueError(
            f"Pass {pass_name!r} param 'prob' must be a float in [0, 1], got bool {val!r}"
        )
    if isinstance(val, int):
        ival = _as_builtin_int(val)
        if ival < 0 or ival > 1:
            raise ValueError(f"Pass {pass_name!r} param 'prob' must be in [0, 1], got {ival!r}")
        fval = float(ival)
    elif isinstance(val, float):
        fval = _as_builtin_float(val)
    elif isinstance(val, str):
        raw = _as_builtin_str(val)
        _reject_newlines(pass_name, "prob", raw)
        sval = raw.strip(" \t")
        if (
            not sval
            or "_" in sval
            or not sval.isascii()
            or any(ch.isspace() for ch in sval)
        ):
            raise ValueError(
                f"Pass {pass_name!r} param 'prob' must be a float in [0, 1], got {raw!r}"
            )
        try:
            fval = float(sval)
        except ValueError as exc:
            raise ValueError(
                f"Pass {pass_name!r} param 'prob' must be a float in [0, 1], got {raw!r}"
            ) from exc
    else:
        raise ValueError(
            f"Pass {pass_name!r} param 'prob' must be a float in [0, 1], got {val!r}"
        )
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"Pass {pass_name!r} param 'prob' must be in [0, 1], got {fval!r}")
    if fval == 0.0:
        fval = 0.0
    return f"{fval:.4f}".rstrip("0").rstrip(".") or "0"


def _parse_int_param(
    pass_name: str,
    key: str,
    val: Any,
    bounds: tuple[int | None, int | None],
    *,
    allow_integral_float: bool = True,
) -> str:
    if isinstance(val, bool):
        raise ValueError(
            f"Pass {pass_name!r} param {key!r} must be an integer, got bool {val!r}"
        )
    if isinstance(val, int):
        ival = _as_builtin_int(val)
    elif isinstance(val, float):
        fval = _as_builtin_float(val)
        if not allow_integral_float or not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(
                f"Pass {pass_name!r} param {key!r} must be an integer, got {fval!r}"
            )
        ival = int(fval)
    elif isinstance(val, str):
        raw = _as_builtin_str(val)
        _reject_newlines(pass_name, key, raw)
        sval = raw.strip(" \t")
        if (
            not sval
            or "_" in sval
            or not sval.isascii()
            or any(ch.isspace() for ch in sval)
        ):
            raise ValueError(
                f"Pass {pass_name!r} param {key!r} must be an integer, got {raw!r}"
            )
        try:
            ival = int(sval, 10)
        except ValueError as exc:
            raise ValueError(
                f"Pass {pass_name!r} param {key!r} must be an integer, got {raw!r}"
            ) from exc
    else:
        raise ValueError(f"Pass {pass_name!r} param {key!r} must be an integer, got {val!r}")

    lo, hi = bounds
    if lo is not None and ival < lo:
        raise ValueError(f"Pass {pass_name!r} param {key!r} must be >= {lo}, got {ival}")
    if hi is not None and ival > hi:
        raise ValueError(f"Pass {pass_name!r} param {key!r} must be <= {hi}, got {ival}")
    return str(ival)


def _parse_int_choice_param(
    pass_name: str,
    key: str,
    val: Any,
    choices: tuple[int, ...],
) -> str:
    parsed = _parse_int_param(
        pass_name, key, val, (None, None), allow_integral_float=False
    )
    ival = int(parsed, 10)
    if ival not in choices:
        raise ValueError(
            f"Pass {pass_name!r} param {key!r} must be one of {list(choices)}, got {ival!r}"
        )
    return str(ival)


def _parse_bool_flag(pass_name: str, key: str, val: Any) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        ival = _as_builtin_int(val)
        if ival == 1:
            return "1"
        if ival == 0:
            return "0"
        raise ValueError(
            f"Pass {pass_name!r} bool param {key!r} must be 0 or 1, got {ival!r}"
        )
    if isinstance(val, str):
        raw = _as_builtin_str(val)
        _reject_newlines(pass_name, key, raw)
        if raw.isascii():
            sval = raw.strip(" \t").lower()
            if sval in ("1", "true", "yes"):
                return "1"
            if sval in ("0", "false", "no"):
                return "0"
    raise ValueError(
        f"Pass {pass_name!r} bool param {key!r} must be 0|1|true|false|yes|no, got {val!r}"
    )


def _parse_enum_param(pass_name: str, key: str, val: Any, allowed: frozenset[str]) -> str:
    if not isinstance(val, str):
        raise ValueError(
            f"Pass {pass_name!r} param {key!r} must be one of {sorted(allowed)}, got {val!r}"
        )
    raw = _as_builtin_str(val)
    _reject_newlines(pass_name, key, raw)
    sval = raw.strip(" \t").lower()
    if not raw.isascii() or sval not in allowed:
        raise ValueError(
            f"Pass {pass_name!r} param {key!r} must be one of {sorted(allowed)}, got {raw!r}"
        )
    return sval


@dataclass(frozen=True)
class ObfPassSpecInfo:
    """Descriptor and strict parameter validator for one LLVM-18 obfuscation pass."""

    name: str
    opt_pass_name: str
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)
    allowed_params: frozenset[str] = frozenset()
    int_bounds: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)
    bool_params: frozenset[str] = frozenset()
    enum_params: dict[str, frozenset[str]] = field(default_factory=dict)
    valid_ops: frozenset[str] = _MBA_VALID_OPS
    int_choices: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def normalize_params(self, params: Mapping[str, Any]) -> dict[str, str]:
        """Validate and stringify pass parameters for ``OBF_PASS_PIPELINE``."""
        merged: dict[str, Any] = {
            (_as_builtin_str(k) if isinstance(k, str) else k): v
            for k, v in self.default_params.items()
        }
        seen_keys: set[str] = set()
        for raw_key, val in params.items():
            if not isinstance(raw_key, str):
                raise ValueError(
                    f"Unknown parameter {raw_key!r} for LLVM pass {self.name!r}. "
                    f"Allowed: {sorted(self.allowed_params)}"
                )
            key = _as_builtin_str(raw_key)
            if key not in self.allowed_params:
                raise ValueError(
                    f"Unknown parameter {key!r} for LLVM pass {self.name!r}. "
                    f"Allowed: {sorted(self.allowed_params)}"
                )
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate parameter {key!r} for LLVM pass {self.name!r}"
                )
            seen_keys.add(key)
            merged[key] = val

        out: dict[str, str] = {}
        for key, val in sorted(merged.items()):
            if key == "prob":
                out[key] = _parse_prob(self.name, val)
            elif key in self.int_choices:
                out[key] = _parse_int_choice_param(self.name, key, val, self.int_choices[key])
            elif key in self.int_bounds:
                out[key] = _parse_int_param(self.name, key, val, self.int_bounds[key])
            elif key in self.bool_params:
                out[key] = _parse_bool_flag(self.name, key, val)
            elif key in self.enum_params:
                sval = _parse_enum_param(self.name, key, val, self.enum_params[key])
                if key == "region" and sval == "all":
                    continue
                out[key] = sval
            elif key == "ops":
                if isinstance(val, (set, frozenset)):
                    raw_items: list[str] = []
                    for x in val:
                        if not isinstance(x, str):
                            raise ValueError(
                                f"Pass {self.name!r} param 'ops' elements must be strings"
                            )
                        raw_items.append(_as_builtin_str(x))
                    ops_raw = "+".join(sorted(raw_items))
                elif isinstance(val, (list, tuple)):
                    raw_items = []
                    for x in val:
                        if not isinstance(x, str):
                            raise ValueError(
                                f"Pass {self.name!r} param 'ops' elements must be strings"
                            )
                        raw_items.append(_as_builtin_str(x))
                    ops_raw = "+".join(raw_items)
                elif isinstance(val, str):
                    ops_raw = _as_builtin_str(val)
                else:
                    raise ValueError(
                        f"Pass {self.name!r} param 'ops' must be a string or list of ops"
                    )
                _reject_newlines(self.name, key, ops_raw)
                if not ops_raw.isascii():
                    raise ValueError(
                        f"Pass {self.name!r} param 'ops' must be non-empty subset of "
                        f"{sorted(self.valid_ops)}"
                    )
                parts = list(
                    dict.fromkeys(
                        p.strip(" \t").lower()
                        for p in re.split(r"[,+|]", ops_raw)
                        if p.strip(" \t")
                    )
                )
                if not parts or any(p not in self.valid_ops for p in parts):
                    raise ValueError(
                        f"Pass {self.name!r} param 'ops' must be non-empty subset of "
                        f"{sorted(self.valid_ops)}"
                    )
                out[key] = "+".join(parts)
            else:
                if isinstance(val, str):
                    raw_sval = _as_builtin_str(val)
                elif isinstance(val, bool):
                    raw_sval = "True" if val else "False"
                elif isinstance(val, int):
                    raw_sval = str(_as_builtin_int(val))
                elif isinstance(val, float):
                    raw_sval = str(_as_builtin_float(val))
                else:
                    raw_sval = _as_builtin_str(str(val))
                _reject_newlines(self.name, key, raw_sval)
                sval = raw_sval.strip(" \t")
                if not sval.isascii() or not _SAFE_IDENT_RE.match(sval):
                    raise ValueError(f"Unsafe value {sval!r} for param {key!r}")
                out[key] = sval

        if (
            "min_blocks" in out
            and "max_blocks" in out
            and int(out["min_blocks"]) > int(out["max_blocks"])
        ):
            raise ValueError(
                f"Pass {self.name!r} param 'min_blocks' ({out['min_blocks']}) "
                f"must be <= 'max_blocks' ({out['max_blocks']})"
            )
        return out


MBA_SUB_PASS = ObfPassSpecInfo(
    name="mba_sub",
    opt_pass_name="obf-mba-sub",
    description="Mixed Boolean-Arithmetic rewriting of integer add/sub/xor/and/or with exact modular identities.",
    default_params={"prob": 0.8, "depth": 1, "ops": "add,sub,xor", "opaque_zero": 1},
    allowed_params=frozenset({"prob", "depth", "ops", "seed", "max", "opaque_zero", "region"}),
    int_bounds={"depth": (1, 3), "max": (1, 4096), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"opaque_zero"}),
    enum_params={"region": VALID_REGIONS},
    valid_ops=_MBA_VALID_OPS,
)

CONST_ENC_PASS = ObfPassSpecInfo(
    name="const_enc",
    opt_pass_name="obf-const-enc",
    description=(
        "Integer constant splitting into multi-step runtime arithmetic seeded from a "
        "private key table (v2: affine/classic modes and optional argument mixing)."
    ),
    default_params={"prob": 0.9, "steps": 2, "min_abs": 1, "mode": "affine", "arg_mix": 0},
    allowed_params=frozenset(
        {"prob", "steps", "min_abs", "mode", "arg_mix", "seed", "max", "region"}
    ),
    int_bounds={"steps": (1, 6), "min_abs": (0, None), "max": (1, 4096), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"arg_mix"}),
    enum_params={"mode": frozenset({"classic", "affine"}), "region": VALID_REGIONS},
)

BCF_PASS = ObfPassSpecInfo(
    name="bcf",
    opt_pass_name="obf-bcf",
    description="Bogus Control Flow inserting mathematically invariant opaque predicates with unreachable dead blocks.",
    default_params={"prob": 0.4, "junk": 6, "loop": 1, "min_insts": 1},
    allowed_params=frozenset({"prob", "junk", "loop", "min_insts", "seed", "region"}),
    int_bounds={"junk": (1, 24), "min_insts": (0, None), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"loop"}),
    enum_params={"region": VALID_REGIONS},
)

CFF_PASS = ObfPassSpecInfo(
    name="cff",
    opt_pass_name="obf-cff",
    description=(
        "Control-Flow Flattening transforming multi-block CFGs into a masked "
        "state-variable switch dispatcher with optional MBA-coupled state transitions."
    ),
    default_params={
        "prob": 1.0,
        "min_blocks": 2,
        "max_blocks": 512,
        "split_straight": 1,
        "mba_state": 1,
    },
    allowed_params=frozenset(
        {"prob", "min_blocks", "max_blocks", "split_straight", "mba_state", "seed", "region"}
    ),
    int_bounds={"min_blocks": (2, None), "max_blocks": (2, 1024), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"split_straight", "mba_state"}),
    enum_params={"region": VALID_REGIONS},
)

IND_BR_PASS = ObfPassSpecInfo(
    name="ind_br",
    opt_pass_name="obf-ind-br",
    description=(
        "Indirect branching via key-encrypted PC-relative jump table with zero "
        "dynamic relocations to resist static CFG recovery."
    ),
    default_params={"prob": 0.6, "targets": "all", "key_per_edge": 0, "max_sites": 128},
    allowed_params=frozenset(
        {"prob", "targets", "key_per_edge", "max_sites", "seed", "region"}
    ),
    int_bounds={"max_sites": (1, 512), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"key_per_edge"}),
    enum_params={"targets": frozenset({"all", "cond", "switch"}), "region": VALID_REGIONS},
)

BB_SPLIT_PASS = ObfPassSpecInfo(
    name="bb_split",
    opt_pass_name="obf-bb-split",
    description="Basic block splitting with optional opaque branch guards and block shuffling.",
    default_params={
        "prob": 0.6,
        "max_splits": 3,
        "min_insts": 4,
        "shuffle": 1,
        "opaque_guard": 1,
        "max_blocks": 256,
    },
    allowed_params=frozenset(
        {
            "prob",
            "max_splits",
            "min_insts",
            "shuffle",
            "opaque_guard",
            "max_blocks",
            "seed",
            "region",
        }
    ),
    int_bounds={
        "max_splits": (1, 6),
        "min_insts": (2, 32),
        "max_blocks": (16, 512),
        "seed": (0, _UINT64_MAX),
    },
    bool_params=frozenset({"shuffle", "opaque_guard"}),
    enum_params={"region": VALID_REGIONS},
)

INST_SUB_PASS = ObfPassSpecInfo(
    name="inst_sub",
    opt_pass_name="obf-inst-sub",
    description=(
        "Instruction substitution rewriting arithmetic, bitwise, shift, and icmp "
        "operations via affine wrapping, 3-variable MBA, and bijective "
        "permutation-polynomial MBA (poly_mba) identities."
    ),
    default_params={
        "prob": 0.5,
        "mode": "all",
        "ops": "add+sub+xor+and+or+shl+icmp",
        "max": 1024,
    },
    allowed_params=frozenset({"prob", "mode", "ops", "max", "seed", "region"}),
    int_bounds={"max": (1, 4096), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset(),
    enum_params={
        "mode": frozenset({"affine", "mba3", "poly_mba", "cmp", "all"}),
        "region": VALID_REGIONS,
    },
    valid_ops=_INST_SUB_VALID_OPS,
)

OPAQUE_LOOP_PASS = ObfPassSpecInfo(
    name="opaque_loop",
    opt_pass_name="obf-opaque-loop",
    description=(
        "Bounded involutive decoy loop insertion with live data dependency "
        "preserving exact integer values across 2*rounds iterations."
    ),
    default_params={"prob": 0.3, "rounds": 2, "max_loops": 4, "allow_nested": 0},
    allowed_params=frozenset({"prob", "rounds", "max_loops", "allow_nested", "seed", "region"}),
    int_bounds={"rounds": (1, 4), "max_loops": (1, 12), "seed": (0, _UINT64_MAX)},
    bool_params=frozenset({"allow_nested"}),
    enum_params={"region": VALID_REGIONS},
)

STACK_ALIAS_PASS = ObfPassSpecInfo(
    name="stack_alias",
    opt_pass_name="obf-stack-alias",
    description=(
        "Thread-safe Entry-block stack array pointer-aliasing confusion routing live "
        "integer intermediates through opaque-zero-masked slot stores/loads with "
        "decoy neighbor reads."
    ),
    default_params={"prob": 0.5, "slots": 8, "decoy_reads": 2, "max_sites": 64},
    allowed_params=frozenset({"prob", "slots", "decoy_reads", "max_sites", "seed", "region"}),
    int_bounds={"decoy_reads": (0, 4), "max_sites": (1, 256), "seed": (0, _UINT64_MAX)},
    int_choices={"slots": (4, 8, 16)},
    bool_params=frozenset(),
    enum_params={"region": VALID_REGIONS},
)

PASS_SCHEMAS: dict[str, ObfPassSpecInfo] = {
    p.name: p
    for p in (
        MBA_SUB_PASS,
        CONST_ENC_PASS,
        BCF_PASS,
        CFF_PASS,
        IND_BR_PASS,
        BB_SPLIT_PASS,
        INST_SUB_PASS,
        OPAQUE_LOOP_PASS,
        STACK_ALIAS_PASS,
    )
}
if tuple(PASS_SCHEMAS.keys()) != SUPPORTED_OBF_PASSES:
    raise RuntimeError(
        f"PASS_SCHEMAS keys {tuple(PASS_SCHEMAS.keys())!r} do not match "
        f"SUPPORTED_OBF_PASSES {SUPPORTED_OBF_PASSES!r}"
    )

for _name, _pass in PASS_SCHEMAS.items():
    OBF_PASS_REGISTRY.register_plugin(_name, _pass, overwrite=True)

BUILTIN_PIPELINES: dict[str, PassPipelineSpec] = {
    "s1_light_2pass": PassPipelineSpec(
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "opaque_zero": 1}),
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.5, "steps": 1, "mode": "affine", "arg_mix": 0},
            ),
        ],
        seed=2026,
        max_text_ratio=8.0,
        pipeline_stage="optimizer_last",
        toolchain="x86_64_clang18_obfpass",
    ),
    "s2_4pass_combo": PassPipelineSpec(
        passes=[
            ObfPassStep(name="mba_sub", params={"prob": 0.35, "depth": 1, "opaque_zero": 1}),
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.4, "steps": 1, "mode": "affine", "arg_mix": 0},
            ),
            ObfPassStep(name="bcf", params={"prob": 0.2, "junk": 3}),
            ObfPassStep(name="cff", params={"prob": 1.0, "min_blocks": 2, "split_straight": 1}),
        ],
        seed=2026,
        max_text_ratio=8.0,
        pipeline_stage="optimizer_last",
        toolchain="x86_64_clang18_obfpass",
    ),
    "s3_8pass_canonical": PassPipelineSpec(
        passes=[
            ObfPassStep(
                name="bb_split",
                params={
                    "prob": 0.4,
                    "max_splits": 2,
                    "min_insts": 4,
                    "shuffle": 1,
                    "opaque_guard": 1,
                    "max_blocks": 128,
                },
            ),
            ObfPassStep(
                name="opaque_loop",
                region="non_loop",
                params={"prob": 0.25, "rounds": 2, "max_loops": 2, "allow_nested": 0},
            ),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 4, "loop": 1}),
            ObfPassStep(
                name="cff",
                params={"prob": 1.0, "min_blocks": 2, "max_blocks": 256, "split_straight": 1},
            ),
            ObfPassStep(name="mba_sub", params={"prob": 0.4, "depth": 1, "opaque_zero": 1}),
            ObfPassStep(name="inst_sub", params={"prob": 0.4, "mode": "all"}),
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.6, "steps": 2, "mode": "affine", "arg_mix": 1},
            ),
            ObfPassStep(
                name="ind_br",
                params={"prob": 0.6, "targets": "all", "key_per_edge": 0, "max_sites": 64},
            ),
        ],
        seed=2026,
        max_text_ratio=8.0,
        pipeline_stage="optimizer_last",
        toolchain="x86_64_clang18_obfpass",
    ),
    "s3_dual_stage": PassPipelineSpec(
        passes=[
            ObfPassStep(
                name="inst_sub",
                stage="pre_o2",
                region="all",
                params={"prob": 0.35, "mode": "affine"},
            ),
            ObfPassStep(
                name="bb_split",
                stage="pre_o2",
                region="non_loop",
                params={
                    "prob": 0.4,
                    "max_splits": 2,
                    "min_insts": 4,
                    "shuffle": 1,
                    "opaque_guard": 1,
                },
            ),
            ObfPassStep(
                name="opaque_loop",
                stage="optimizer_last",
                region="non_loop",
                params={"prob": 0.25, "rounds": 2, "max_loops": 2, "allow_nested": 0},
            ),
            ObfPassStep(
                name="bcf",
                stage="optimizer_last",
                region="non_loop",
                params={"prob": 0.25, "junk": 4, "loop": 1},
            ),
            ObfPassStep(
                name="cff",
                stage="optimizer_last",
                params={"prob": 1.0, "min_blocks": 2, "max_blocks": 256, "split_straight": 1},
            ),
            ObfPassStep(
                name="mba_sub",
                stage="optimizer_last",
                params={"prob": 0.4, "depth": 1, "opaque_zero": 1},
            ),
            ObfPassStep(
                name="const_enc",
                stage="optimizer_last",
                params={"prob": 0.6, "steps": 2, "mode": "affine", "arg_mix": 1},
            ),
            ObfPassStep(
                name="ind_br",
                stage="optimizer_last",
                params={"prob": 0.6, "targets": "all", "key_per_edge": 0, "max_sites": 64},
            ),
        ],
        seed=2026,
        max_text_ratio=8.0,
        pipeline_stage="dual_stage",
        toolchain="x86_64_clang18_obfpass",
    ),
    "s4_9pass_anti_frontier": PassPipelineSpec(
        passes=[
            ObfPassStep(
                name="bb_split",
                params={
                    "prob": 0.4,
                    "max_splits": 2,
                    "min_insts": 4,
                    "shuffle": 1,
                    "opaque_guard": 1,
                    "max_blocks": 128,
                },
            ),
            ObfPassStep(
                name="stack_alias",
                params={"prob": 0.45, "slots": 8, "decoy_reads": 2, "max_sites": 48},
            ),
            ObfPassStep(
                name="opaque_loop",
                region="non_loop",
                params={"prob": 0.25, "rounds": 2, "max_loops": 2, "allow_nested": 0},
            ),
            ObfPassStep(name="bcf", params={"prob": 0.25, "junk": 4, "loop": 1}),
            ObfPassStep(
                name="cff",
                params={
                    "prob": 1.0,
                    "min_blocks": 2,
                    "max_blocks": 256,
                    "split_straight": 1,
                    "mba_state": 1,
                },
            ),
            ObfPassStep(name="mba_sub", params={"prob": 0.35, "depth": 1, "opaque_zero": 1}),
            ObfPassStep(name="inst_sub", params={"prob": 0.4, "mode": "poly_mba"}),
            ObfPassStep(
                name="const_enc",
                params={"prob": 0.6, "steps": 2, "mode": "affine", "arg_mix": 1},
            ),
            ObfPassStep(
                name="ind_br",
                params={"prob": 0.6, "targets": "all", "key_per_edge": 1, "max_sites": 64},
            ),
        ],
        seed=2026,
        max_text_ratio=8.0,
        pipeline_stage="optimizer_last",
        toolchain="x86_64_clang18_obfpass",
    ),
}

_PASS_ALIASES: dict[str, str] = {
    "mba": "mba_sub",
    "mbasub": "mba_sub",
    "const": "const_enc",
    "constenc": "const_enc",
    "bogus": "bcf",
    "bogus_cf": "bcf",
    "flatten": "cff",
    "fla": "cff",
    "indbr": "ind_br",
    "indirect_br": "ind_br",
    "indirect_branch": "ind_br",
    "bbsplit": "bb_split",
    "split_bb": "bb_split",
    "block_split": "bb_split",
    "instsub": "inst_sub",
    "sub_inst": "inst_sub",
    "opaqueloop": "opaque_loop",
    "decoy_loop": "opaque_loop",
    "stackalias": "stack_alias",
    "alias": "stack_alias",
    "ptr_alias": "stack_alias",
}


def canonical_pass_name(name: str) -> str:
    """Normalize aliases like ``obf-ind-br`` or ``indirect-branch`` into canonical registry names."""
    raw = _as_builtin_str(name)
    norm = raw.strip(" \t").lower().replace("-", "_")
    if norm.startswith("obf_"):
        norm = norm[4:]
    return _PASS_ALIASES.get(norm, norm)


def serialize_pass_pipeline(spec: PassPipelineSpec) -> tuple[str, dict[str, str]]:
    """Validate a :class:`PassPipelineSpec` and convert to plugin environment variables.

    Returns ``(pipeline_string, env_vars)`` where ``env_vars`` contains
    ``OBF_PASS_PIPELINE``, ``OBF_PASS_SEED``, ``OBF_PASS_STAGE``, and—when
    running in ``dual_stage`` mode—``OBF_PASS_PIPELINE_PRE_O2``.
    """
    active: list[ObfPassStep] = [step for step in spec.passes if step.enabled]
    if not active:
        raise ValueError("PassPipelineSpec must include at least one enabled obfuscation pass.")
    if len(active) > MAX_PIPELINE_STEPS:
        raise ValueError(
            f"PassPipelineSpec has {len(active)} enabled passes; maximum allowed is {MAX_PIPELINE_STEPS}."
        )
    seed_str = _parse_int_param(
        "pipeline", "seed", spec.seed, (0, _UINT64_MAX), allow_integral_float=False
    )
    seed_val = int(seed_str, 10)
    if not isinstance(spec.pipeline_stage, str):
        raise ValueError(
            f"Invalid pipeline_stage {spec.pipeline_stage!r}; "
            f"allowed: {sorted(_VALID_PIPELINE_STAGES)}"
        )
    pipeline_stage = _as_builtin_str(spec.pipeline_stage)
    if pipeline_stage not in _VALID_PIPELINE_STAGES:
        raise ValueError(
            f"Invalid pipeline_stage {pipeline_stage!r}; "
            f"allowed: {sorted(_VALID_PIPELINE_STAGES)}"
        )

    default_eff_stage = "pre_o2" if pipeline_stage == "pre_o2" else "optimizer_last"
    step_entries: list[tuple[str, str]] = []

    for step in active:
        if not isinstance(step.name, str):
            raise ValueError(
                f"Unknown LLVM obfuscation pass {step.name!r}. "
                f"Registered passes: {OBF_PASS_REGISTRY.list_names()}"
            )
        raw_name = _as_builtin_str(step.name)
        if "\n" in raw_name or "\r" in raw_name or not raw_name.isascii():
            raise ValueError(
                f"Unknown LLVM obfuscation pass {raw_name!r}. "
                f"Registered passes: {OBF_PASS_REGISTRY.list_names()}"
            )
        cname = canonical_pass_name(raw_name)
        if not _SAFE_IDENT_RE.match(cname) or cname not in OBF_PASS_REGISTRY:
            raise ValueError(
                f"Unknown LLVM obfuscation pass {raw_name!r}. "
                f"Registered passes: {OBF_PASS_REGISTRY.list_names()}"
            )
        info: ObfPassSpecInfo = OBF_PASS_REGISTRY.get(cname)

        raw_params: dict[str, Any] = {}
        for raw_k, raw_v in step.params.items():
            if not isinstance(raw_k, str):
                raise ValueError(
                    f"Unknown parameter {raw_k!r} for LLVM pass {cname!r}. "
                    f"Allowed: {sorted(info.allowed_params)}"
                )
            clean_k = _as_builtin_str(raw_k)
            if clean_k in raw_params:
                raise ValueError(f"Duplicate parameter {clean_k!r} for LLVM pass {cname!r}")
            raw_params[clean_k] = raw_v

        raw_step_region = (
            _as_builtin_str(step.region) if isinstance(step.region, str) else step.region
        )
        step_region = _parse_enum_param(cname, "region", raw_step_region, VALID_REGIONS)
        if "region" in raw_params:
            raw_param_region = (
                _as_builtin_str(raw_params["region"])
                if isinstance(raw_params["region"], str)
                else raw_params["region"]
            )
            param_region = _parse_enum_param(cname, "region", raw_param_region, VALID_REGIONS)
            if step_region != "all" and param_region != step_region:
                raise ValueError(
                    f"Conflicting region values for pass {cname!r}: "
                    f"step.region={step_region!r} vs params['region']={param_region!r}"
                )
            effective_region = param_region
        else:
            effective_region = step_region

        norm_params = info.normalize_params(raw_params)
        if effective_region != "all":
            norm_params["region"] = effective_region
        else:
            norm_params.pop("region", None)

        if "seed" not in norm_params and seed_val:
            norm_params["seed"] = str(seed_val)
        kv = ":".join(f"{k}={v}" for k, v in sorted(norm_params.items()))
        step_str = f"{cname}:{kv}" if kv else cname

        if step.stage is None:
            eff_stage = default_eff_stage
        else:
            if not isinstance(step.stage, str):
                raise ValueError(
                    f"Pass {cname!r} invalid stage {step.stage!r}; allowed: {sorted(_VALID_STAGES)}"
                )
            raw_stage = _as_builtin_str(step.stage)
            if raw_stage not in _VALID_STAGES:
                raise ValueError(
                    f"Pass {cname!r} invalid stage {raw_stage!r}; allowed: {sorted(_VALID_STAGES)}"
                )
            eff_stage = raw_stage
        step_entries.append((eff_stage, step_str))

    use_dual_stage = (pipeline_stage == "dual_stage") or any(
        st != default_eff_stage for st, _ in step_entries
    )
    if use_dual_stage:
        pre_str = ",".join(s for st, s in step_entries if st == "pre_o2")
        post_str = ",".join(s for st, s in step_entries if st == "optimizer_last")
        summary_segments: list[str] = []
        if pre_str:
            summary_segments.append(f"pre_o2={pre_str}")
        if post_str:
            summary_segments.append(f"optimizer_last={post_str}")
        pipeline_str = ";".join(summary_segments)
        env_vars = {
            "OBF_PASS_STAGE": "dual_stage",
            "OBF_PASS_PIPELINE_PRE_O2": pre_str,
            "OBF_PASS_PIPELINE": post_str,
            "OBF_PASS_SEED": str(seed_val),
        }
    else:
        pipeline_str = ",".join(s for _, s in step_entries)
        env_vars = {
            "OBF_PASS_PIPELINE": pipeline_str,
            "OBF_PASS_SEED": str(seed_val),
            "OBF_PASS_STAGE": pipeline_stage,
        }
    return pipeline_str, env_vars


def _source_digest() -> str:
    if not PLUGIN_SOURCE_PATH.is_file():
        return "missing"
    return hashlib.sha256(PLUGIN_SOURCE_PATH.read_bytes()).hexdigest()[:16]


def find_pass_plugin(*, auto_build: bool = True) -> Path | None:
    """Locate ``libObfPass.so``, optionally building and caching it if ``llvm-18-dev`` is present."""
    env_path = os.environ.get("OBF_PASS_PLUGIN_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    if DOCKER_PLUGIN_PATH.is_file():
        return DOCKER_PLUGIN_PATH

    local_so = Path(__file__).with_name("libObfPass.so")
    if local_so.is_file():
        return local_so

    cache_root = Path(
        os.environ.get("OBF_RE_RL_CACHE") or (Path(tempfile.gettempdir()) / f"obf_re_rl_cache_{os.getuid()}")
    )
    cached = cache_root / "llvm_passes" / f"libObfPass_{_source_digest()}.so"
    if cached.is_file():
        return cached

    if not auto_build or not PLUGIN_SOURCE_PATH.is_file():
        return None

    llvm_cfg = shutil.which("llvm-config-18") or shutil.which("llvm-config")
    cxx = shutil.which("clang++-18") or shutil.which("clang++") or shutil.which("g++")
    if not llvm_cfg or not cxx:
        return None

    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = cached.with_suffix(f".tmp.{os.getpid()}.so")
        cxxflags = subprocess.run(
            [llvm_cfg, "--cxxflags"], capture_output=True, text=True, check=True, timeout=15
        ).stdout.split()
        cmd = [cxx, "-O2", "-shared", "-fPIC", *cxxflags, str(PLUGIN_SOURCE_PATH), "-o", str(tmp_out)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            return None
        os.chmod(tmp_out, 0o755)
        os.replace(tmp_out, cached)
        return cached
    except (OSError, subprocess.SubprocessError):
        return None


def plugin_status() -> dict[str, Any]:
    """Return diagnostic status dictionary for ``/health`` ``available_tools``."""
    plugin_path = find_pass_plugin(auto_build=False)
    return {
        "available": plugin_path is not None,
        "path": str(plugin_path) if plugin_path is not None else None,
        "passes": OBF_PASS_REGISTRY.list_names(),
        "default_stage": "optimizer_last",
        "max_pipeline_steps": MAX_PIPELINE_STEPS,
        "builtin_pipelines": sorted(BUILTIN_PIPELINES.keys()),
    }


__all__ = [
    "ObfPassSpecInfo",
    "MBA_SUB_PASS",
    "CONST_ENC_PASS",
    "BCF_PASS",
    "CFF_PASS",
    "IND_BR_PASS",
    "BB_SPLIT_PASS",
    "INST_SUB_PASS",
    "OPAQUE_LOOP_PASS",
    "STACK_ALIAS_PASS",
    "PASS_SCHEMAS",
    "BUILTIN_PIPELINES",
    "VALID_REGIONS",
    "MAX_PIPELINE_STEPS",
    "DOCKER_PLUGIN_PATH",
    "PLUGIN_SOURCE_PATH",
    "PLUGIN_BUILD_SCRIPT",
    "canonical_pass_name",
    "serialize_pass_pipeline",
    "find_pass_plugin",
    "plugin_status",
]
