"""Blue Level-2 LLVM-18 New-Pass-Manager obfuscation pass registry & build helper.

Registers the four clean-room Apache-2.0 LLVM-18 passes implemented in
``ObfPassPlugin.cpp`` into :data:`obf_re_rl.registry.OBF_PASS_REGISTRY`:

* ``mba_sub``   — Mixed Boolean-Arithmetic substitution for integer add/sub/xor/and/or
* ``const_enc`` — Integer constant splitting via opaque volatile key-table arithmetic
* ``bcf``       — Bogus Control Flow guarded by mathematically invariant opaque predicates
* ``cff``       — Control-Flow Flattening into a state-variable switch dispatcher

At runtime inside Docker, ``/opt/obf/libObfPass.so`` is pre-built during image
construction so ``--read-only`` / ``--network none`` containers never need
``llvm-18-dev`` at runtime. On a local dev host with ``llvm-18-dev``,
:func:`find_pass_plugin` compiles and caches ``libObfPass.so`` automatically.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...protocol import ObfPassStep, PassPipelineSpec
from ...registry import OBF_PASS_REGISTRY

MAX_PIPELINE_STEPS = 8
DOCKER_PLUGIN_PATH = Path("/opt/obf/libObfPass.so")
PLUGIN_SOURCE_PATH = Path(__file__).with_name("ObfPassPlugin.cpp")
PLUGIN_BUILD_SCRIPT = Path(__file__).with_name("build_plugin.sh")

_VALID_OPS = frozenset({"add", "sub", "xor", "and", "or"})
_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z0-9_,-]+$")


@dataclass(frozen=True)
class ObfPassSpecInfo:
    """Descriptor and strict parameter validator for one LLVM-18 obfuscation pass."""

    name: str
    opt_pass_name: str
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)
    allowed_params: frozenset[str] = frozenset()

    def normalize_params(self, params: Mapping[str, Any]) -> dict[str, str]:
        """Validate and stringify pass parameters for ``OBF_PASS_PIPELINE``."""
        merged = dict(self.default_params)
        for key, val in params.items():
            if key not in self.allowed_params:
                raise ValueError(
                    f"Unknown parameter {key!r} for LLVM pass {self.name!r}. "
                    f"Allowed: {sorted(self.allowed_params)}"
                )
            merged[key] = val

        out: dict[str, str] = {}
        for key, val in sorted(merged.items()):
            if key == "prob":
                fval = float(val)
                if not (0.0 <= fval <= 1.0):
                    raise ValueError(f"Pass {self.name!r} param 'prob' must be in [0, 1], got {fval}")
                out[key] = f"{fval:.4f}".rstrip("0").rstrip(".") or "0"
            elif key in ("depth", "steps", "junk", "min_abs", "min_blocks", "max_blocks", "max", "min_insts", "seed"):
                ival = int(val)
                if ival < 0:
                    raise ValueError(f"Pass {self.name!r} param {key!r} must be >= 0, got {ival}")
                if key == "depth" and not (1 <= ival <= 3):
                    raise ValueError(f"Pass {self.name!r} param 'depth' must be in [1, 3], got {ival}")
                if key == "steps" and not (1 <= ival <= 6):
                    raise ValueError(f"Pass {self.name!r} param 'steps' must be in [1, 6], got {ival}")
                if key == "junk" and not (1 <= ival <= 24):
                    raise ValueError(f"Pass {self.name!r} param 'junk' must be in [1, 24], got {ival}")
                if key == "max" and ival > 4096:
                    ival = 4096
                if key == "max_blocks" and ival > 1024:
                    ival = 1024
                out[key] = str(ival)
            elif key in ("loop", "opaque_zero", "split_straight"):
                out[key] = "1" if bool(val) and str(val).lower() not in ("0", "false", "no") else "0"
            elif key == "ops":
                ops_raw = "+".join(val) if isinstance(val, (list, tuple, set)) else str(val)
                parts = [p.strip().lower() for p in re.split(r"[,+|]", ops_raw) if p.strip()]
                if not parts or any(p not in _VALID_OPS for p in parts):
                    raise ValueError(f"Pass {self.name!r} param 'ops' must be subset of {sorted(_VALID_OPS)}")
                out[key] = "+".join(parts)
            else:
                sval = str(val).strip()
                if not _SAFE_IDENT_RE.match(sval):
                    raise ValueError(f"Unsafe value {sval!r} for param {key!r}")
                out[key] = sval
        return out


MBA_SUB_PASS = ObfPassSpecInfo(
    name="mba_sub",
    opt_pass_name="obf-mba-sub",
    description="Mixed Boolean-Arithmetic rewriting of integer add/sub/xor/and/or with exact modular identities.",
    default_params={"prob": 0.8, "depth": 1, "ops": "add,sub,xor", "opaque_zero": 1},
    allowed_params=frozenset({"prob", "depth", "ops", "seed", "max", "opaque_zero"}),
)

CONST_ENC_PASS = ObfPassSpecInfo(
    name="const_enc",
    opt_pass_name="obf-const-enc",
    description="Integer constant splitting into multi-step runtime arithmetic seeded from a private key table.",
    default_params={"prob": 0.9, "steps": 2, "min_abs": 1},
    allowed_params=frozenset({"prob", "steps", "min_abs", "seed", "max"}),
)

BCF_PASS = ObfPassSpecInfo(
    name="bcf",
    opt_pass_name="obf-bcf",
    description="Bogus Control Flow inserting mathematically invariant opaque predicates with unreachable dead blocks.",
    default_params={"prob": 0.4, "junk": 6, "loop": 1, "min_insts": 1},
    allowed_params=frozenset({"prob", "junk", "loop", "min_insts", "seed"}),
)

CFF_PASS = ObfPassSpecInfo(
    name="cff",
    opt_pass_name="obf-cff",
    description="Control-Flow Flattening transforming multi-block CFGs into a masked state-variable switch dispatcher.",
    default_params={"prob": 1.0, "min_blocks": 2, "max_blocks": 512, "split_straight": 1},
    allowed_params=frozenset({"prob", "min_blocks", "max_blocks", "split_straight", "seed"}),
)

for _pass in (MBA_SUB_PASS, CONST_ENC_PASS, BCF_PASS, CFF_PASS):
    OBF_PASS_REGISTRY.register_plugin(_pass.name, _pass, overwrite=True)


def canonical_pass_name(name: str) -> str:
    """Normalize aliases like ``obf-mba-sub`` or ``flatten`` into canonical registry names."""
    norm = name.strip().lower().replace("-", "_")
    if norm.startswith("obf_"):
        norm = norm[4:]
    aliases = {
        "mba": "mba_sub",
        "mbasub": "mba_sub",
        "const": "const_enc",
        "constenc": "const_enc",
        "bogus": "bcf",
        "bogus_cf": "bcf",
        "flatten": "cff",
        "fla": "cff",
    }
    return aliases.get(norm, norm)


def serialize_pass_pipeline(spec: PassPipelineSpec) -> tuple[str, dict[str, str]]:
    """Validate a :class:`PassPipelineSpec` and convert to plugin environment variables.

    Returns ``(pipeline_string, env_vars)`` where ``env_vars`` contains
    ``OBF_PASS_PIPELINE``, ``OBF_PASS_SEED``, and ``OBF_PASS_STAGE``.
    """
    active: list[ObfPassStep] = [step for step in spec.passes if step.enabled]
    if not active:
        raise ValueError("PassPipelineSpec must include at least one enabled obfuscation pass.")
    if len(active) > MAX_PIPELINE_STEPS:
        raise ValueError(
            f"PassPipelineSpec has {len(active)} enabled passes; maximum allowed is {MAX_PIPELINE_STEPS}."
        )

    parts: list[str] = []
    for step in active:
        cname = canonical_pass_name(step.name)
        if cname not in OBF_PASS_REGISTRY:
            raise ValueError(
                f"Unknown LLVM obfuscation pass {step.name!r}. "
                f"Registered passes: {OBF_PASS_REGISTRY.list_names()}"
            )
        info: ObfPassSpecInfo = OBF_PASS_REGISTRY.get(cname)
        norm_params = info.normalize_params(step.params)
        if "seed" not in norm_params and spec.seed:
            norm_params["seed"] = str(int(spec.seed))
        kv = ":".join(f"{k}={v}" for k, v in norm_params.items())
        parts.append(f"{cname}:{kv}" if kv else cname)

    pipeline_str = ",".join(parts)
    env_vars = {
        "OBF_PASS_PIPELINE": pipeline_str,
        "OBF_PASS_SEED": str(int(spec.seed)),
        "OBF_PASS_STAGE": spec.pipeline_stage,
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
    }


__all__ = [
    "ObfPassSpecInfo",
    "MBA_SUB_PASS",
    "CONST_ENC_PASS",
    "BCF_PASS",
    "CFF_PASS",
    "MAX_PIPELINE_STEPS",
    "DOCKER_PLUGIN_PATH",
    "PLUGIN_SOURCE_PATH",
    "PLUGIN_BUILD_SCRIPT",
    "canonical_pass_name",
    "serialize_pass_pipeline",
    "find_pass_plugin",
    "plugin_status",
]
