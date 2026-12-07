"""Real open-source C corpus: pinned manifest, slicer, anti-memorization perturbation.

Public API::

    list_tasks()                       -> list[TaskSummary]
    materialize_task(task_id, ...)     -> TargetFunctionSpec (perturbed + validated + vectors + metrics)
    sample_task(project=None, ...)     -> TargetFunctionSpec
    selfcheck_kats()                   -> list[str]   # failures of unperturbed slices vs upstream known answers

Heavy imports (verifier toolchain/sandbox) are lazy so the corpus package can be
imported cheaply (e.g. by the orchestrator) without clang being installed.
"""

from __future__ import annotations

import hashlib
import random
from functools import lru_cache
from typing import TYPE_CHECKING

from ..protocol import PerturbationSpec, TargetFunctionSpec, TaskSummary, TestVector

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = ["list_tasks", "materialize_task", "sample_task", "selfcheck_kats", "list_projects", "task_ids"]

VALIDATION_FUZZ = 48


def task_ids() -> list[str]:
    from .slicer import list_task_ids

    return list_task_ids()


def list_projects() -> list[str]:
    from .slicer import _manifest

    return [p["name"] for p in _manifest()["projects"]]


def list_tasks() -> list[TaskSummary]:
    from .slicer import slice_task

    out = []
    for tid in task_ids():
        s = slice_task(tid)
        out.append(TaskSummary(task_id=tid, project=s.project, license=s.license, source_file=s.source_file,
                               function_name=s.function_name, harness_kind=s.harness, source_lines=s.source_lines))
    return out


def _run_outputs(code: str, abi: str, driver: str, inputs: list[bytes], *, sanitize: bool, tc, sbx) -> tuple[list[bytes] | None, str]:
    from ..verifier import sandbox as sb

    res = tc.compile_shared(code, abi, sanitize=sanitize)
    if not res.ok or res.so_path is None:
        return None, f"{res.category}: {res.stderr[-200:]}"
    try:
        runner = sb.build_runner(abi, driver, sanitize=sanitize)
        r = sbx.run(res.so_path, runner, inputs, timeout=10.0 if not sanitize else 30.0, sanitize=sanitize, mem_mb=2048)
    finally:
        res.cleanup()
    if not r.ok:
        return None, f"{r.status}: {r.detail} {sb.sanitizer_summary(r.stderr) if sanitize else ''}"[:300]
    return r.outputs, ""


def materialize_task(
    task_id: str,
    perturbation: PerturbationSpec | None = None,
    *,
    fuzz_count: int = 32,
    fuzz_seed: int = 1337,
    include_orig_disassembly: bool = True,
    toolchain=None,
    sandbox=None,
) -> TargetFunctionSpec:
    """Slice -> perturb (validated) -> compute expected vectors/metrics -> TargetFunctionSpec."""
    from ..verifier.compiler import get_toolchain
    from ..verifier.sandbox import get_sandbox
    from .perturb import perturb_source
    from .slicer import edge_inputs, fuzz_inputs, slice_task

    tc = toolchain or get_toolchain()
    sbx = sandbox or get_sandbox()
    s = slice_task(task_id)
    spec = perturbation or PerturbationSpec()
    if not spec.passes and s.perturb_hints.get("passes"):
        spec = spec.model_copy(update={"passes": list(s.perturb_hints["passes"])})
    edge = edge_inputs(s.fuzz, s.kats)
    val_inputs = [b for _, b in edge] + fuzz_inputs(s.fuzz, VALIDATION_FUZZ, 0xC0FFEE)

    base_out, why = _run_outputs(s.original_c, s.abi_header, s.driver_c, val_inputs, sanitize=False, tc=tc, sbx=sbx)
    if base_out is None:
        raise RuntimeError(f"unperturbed slice {task_id} failed to build/run: {why}")
    min_div = float(s.perturb_hints.get("min_divergence", 0.3))

    def validate(code: str) -> tuple[bool, str]:
        san, why = _run_outputs(code, s.abi_header, s.driver_c, val_inputs, sanitize=True, tc=tc, sbx=sbx)
        if san is None:
            return False, f"sanitizer/build: {why}"
        plain, why = _run_outputs(code, s.abi_header, s.driver_c, val_inputs, sanitize=False, tc=tc, sbx=sbx)
        if plain is None:
            return False, f"build/run: {why}"
        if plain != san:
            return False, "UB-dependent behaviour (sanitized != plain)"
        diff = sum(1 for a, b in zip(plain, base_out) if a != b) / max(1, len(plain))
        if diff < min_div:
            return False, f"divergence {diff:.2f} < {min_div}"
        if len(set(plain)) < int(s.perturb_hints.get("min_distinct", 3)):
            return False, "degenerate (near-constant) output"
        return True, ""

    perturbed, spec_out, reasons = perturb_source(s.marked_c, spec, task_id, validate=validate)
    if spec.enabled and spec.profile != "none" and perturbed is None:
        raise RuntimeError(f"could not find a valid perturbation for {task_id}: {reasons[-3:]}")
    truth = perturbed if perturbed is not None else s.original_c

    visible = [(n, b) for n, b in edge]
    truth_out, why = _run_outputs(truth, s.abi_header, s.driver_c, [b for _, b in visible], sanitize=False, tc=tc, sbx=sbx)
    if truth_out is None:
        raise RuntimeError(f"ground truth for {task_id} failed to run: {why}")
    vectors = [
        TestVector(name=n, kind="unit" if n.startswith("unit_") else "edge", inputs={"hex": b.hex()}, expected_output=o.hex())
        for (n, b), o in zip(visible, truth_out)
    ]
    from ..verifier.diff_harness import orig_shared_object

    full = TargetFunctionSpec(
        task_id=task_id, project=s.project, license=s.license, source_file=s.source_file, source_commit=s.source_commit,
        function_name=s.function_name, abi_header=s.abi_header, harness_kind=s.harness, driver_c_code=s.driver_c,
        original_c_code=s.original_c, perturbed_c_code=perturbed, perturbation=spec_out if perturbed is not None else None,
        test_vectors=vectors, fuzz_count=fuzz_count, fuzz_seed=fuzz_seed,
        metadata={"fuzz": s.fuzz, "perturb_rejections": len(reasons), "source_lines": s.source_lines,
                  "perturbation_validated": perturbed is not None},
    )
    so = orig_shared_object(full, tc)
    full.orig_metrics = tc.static_metrics(truth, so)
    if include_orig_disassembly:
        full.orig_disassembly = tc.disassemble(so)
    return full


def sample_task(project: str | None = None, task_id: str | None = None, perturbation: PerturbationSpec | None = None,
                *, fuzz_count: int = 32, fuzz_seed: int = 1337, include_orig_disassembly: bool = True) -> TargetFunctionSpec:
    from .slicer import slice_task

    ids = task_ids()
    if task_id is None:
        pool = [t for t in ids if project is None or slice_task(t).project == project]
        if not pool:
            raise KeyError(f"no tasks for project {project!r}")
        seed = (perturbation.seed if perturbation else 42)
        task_id = random.Random(seed).choice(pool)
    return materialize_task(task_id, perturbation, fuzz_count=fuzz_count, fuzz_seed=fuzz_seed,
                            include_orig_disassembly=include_orig_disassembly)


def selfcheck_kats() -> list[str]:
    """Run every manifest known-answer test on the UNPERTURBED slice; return failures."""
    from ..verifier.compiler import get_toolchain
    from ..verifier.sandbox import get_sandbox
    from .slicer import slice_task

    tc, sbx = get_toolchain(), get_sandbox()
    bad: list[str] = []
    for tid in task_ids():
        s = slice_task(tid)
        if not s.kats:
            bad.append(f"{tid}: no KATs defined")
            continue
        outs, why = _run_outputs(s.original_c, s.abi_header, s.driver_c, [bytes.fromhex(k["in_hex"]) for k in s.kats],
                                 sanitize=False, tc=tc, sbx=sbx)
        if outs is None:
            bad.append(f"{tid}: {why}")
            continue
        for k, o in zip(s.kats, outs):
            if o.hex() != k["out_hex"]:
                bad.append(f"{tid}: in={k['in_hex']} expected={k['out_hex']} got={o.hex()}")
    return bad
