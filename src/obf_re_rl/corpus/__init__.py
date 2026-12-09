"""Real open-source C corpus: pinned manifest, slicer, anti-memorization perturbation.

Public API::

    list_projects(...)                 -> list[str]
    task_ids(...)                      -> list[str]
    list_tasks(...)                    -> list[TaskSummary]
    materialize_task(task_id, ...)     -> TargetFunctionSpec (perturbed + validated + vectors + metrics)
    sample_task(project=None, ...)     -> TargetFunctionSpec
    selfcheck_kats(...)                -> list[str]   # failures of unperturbed slices vs upstream known answers
    selfcheck_tsan(...)                -> list[str]   # 4-thread x 200-call TSan concurrency corpus gate
    check_source_tsan(...)             -> list[str]   # reusable TSan concurrency check for arbitrary C source

Heavy imports (verifier toolchain/sandbox) are lazy so the corpus package can be
imported cheaply (e.g. by the orchestrator) without clang being installed.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import random
import tempfile
import threading
from collections.abc import Collection, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

from ..protocol import CorpusSplit, PerturbationSpec, TargetFunctionSpec, TaskSummary, TestVector

if TYPE_CHECKING:  # pragma: no cover
    from .slicer import SlicedTask

__all__ = [
    "list_tasks",
    "materialize_task",
    "sample_task",
    "selfcheck_kats",
    "selfcheck_tsan",
    "check_source_tsan",
    "list_projects",
    "task_ids",
    "DEFAULT_FUZZ_COUNT",
    "HELD_OUT_FUZZ_COUNT",
    "VALIDATION_FUZZ",
]

VALIDATION_FUZZ = 48
DEFAULT_FUZZ_COUNT = 48
HELD_OUT_FUZZ_COUNT = 100
HELD_OUT_SPLIT: CorpusSplit = "final_held_out"
VALID_CORPUS_SPLITS: frozenset[str] = frozenset({"train", "val", "final_held_out"})
_TSAN_ENV_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Split validation, held-out gating & lazy synthetic_train helpers
# ---------------------------------------------------------------------------


def _validate_split_value(split: Any, *, field_name: str = "split") -> CorpusSplit | None:
    if split is None:
        return None
    if not isinstance(split, str) or split not in VALID_CORPUS_SPLITS:
        raise ValueError(
            f"invalid {field_name} {split!r}; expected one of {sorted(VALID_CORPUS_SPLITS)}"
        )
    return split  # type: ignore[return-value]


def _normalize_exclude_splits(exclude_splits: Any) -> tuple[CorpusSplit, ...]:
    if exclude_splits is None:
        return ()
    if isinstance(exclude_splits, (str, bytes)) or not isinstance(exclude_splits, Sequence):
        raise ValueError("exclude_splits must be a sequence of split names")
    out: list[CorpusSplit] = []
    for item in exclude_splits:
        if item is None:
            raise ValueError("exclude_splits entries cannot be None")
        s = _validate_split_value(item, field_name="exclude_splits")
        if s is not None:
            out.append(s)
    return tuple(sorted(set(out)))


def _validate_tag(tag: Any) -> str | None:
    if tag is None:
        return None
    if not isinstance(tag, str):
        raise ValueError(f"tag must be a string or None, got {type(tag).__name__}")
    return tag


def _require_held_out_manifest(
    *,
    allow_held_out: bool | None = None,
    reason: str = "split='final_held_out'",
) -> dict[str, Any]:
    from . import slicer

    if allow_held_out is False:
        raise PermissionError(f"Access to {reason} denied (allow_held_out=False)")
    return slicer._held_out_manifest(require_opt_in=True)


def _try_import_synthetic() -> Any | None:
    try:
        from . import synthetic_train
    except ImportError:
        return None
    return synthetic_train


def _is_synthetic_id(task_id: str) -> bool:
    syn = _try_import_synthetic()
    if syn is not None:
        checker = getattr(syn, "is_synthetic_task_id", None)
        if callable(checker):
            return bool(checker(task_id))
    return task_id.startswith("syn_")


def _synthetic_summaries(
    *,
    split_val: CorpusSplit | None,
    excl_set: frozenset[CorpusSplit],
    tag_val: str | None,
    include_synthetic: bool,
) -> list[TaskSummary]:
    want_syn = include_synthetic or (tag_val == "synthetic_train")
    if not want_syn or split_val not in (None, "train") or "train" in excl_set:
        return []
    syn = _try_import_synthetic()
    if syn is None:
        return []
    list_fn = getattr(syn, "list_synthetic_tasks", None)
    if not callable(list_fn):
        return []
    out: list[TaskSummary] = []
    for item in list_fn():
        if getattr(item, "split", "train") != "train":
            continue
        tags = list(getattr(item, "tags", None) or ())
        if tag_val is not None and tag_val not in tags:
            continue
        out.append(item)
    return out


def _collect_real_entries(
    *,
    split_val: CorpusSplit | None,
    excl_set: frozenset[CorpusSplit],
    tag_val: str | None,
    include_held_out: bool,
    allow_held_out: bool | None,
) -> list[tuple[dict[str, Any], CorpusSplit]]:
    from . import slicer

    want_held_out = (split_val == HELD_OUT_SPLIT) or include_held_out
    ho_manifest: dict[str, Any] | None = None
    if want_held_out:
        ho_manifest = _require_held_out_manifest(allow_held_out=allow_held_out)

    raw: list[tuple[dict[str, Any], CorpusSplit]] = []
    if split_val != HELD_OUT_SPLIT:
        pub = slicer._public_manifest()
        for entry in pub.get("tasks", []):
            raw.append((entry, entry.get("split") or "train"))
    if ho_manifest is not None:
        for entry in ho_manifest.get("tasks", []):
            raw.append((entry, entry.get("split") or HELD_OUT_SPLIT))

    filtered: list[tuple[dict[str, Any], CorpusSplit]] = []
    for entry, esplit in raw:
        if esplit == HELD_OUT_SPLIT and not want_held_out:
            continue
        if split_val is not None and esplit != split_val:
            continue
        if esplit in excl_set:
            continue
        etags = list(entry.get("tags") or ())
        if tag_val is not None and tag_val not in etags:
            continue
        filtered.append((entry, esplit))
    return filtered


def _slice_any_task(task_id: str) -> SlicedTask:
    from . import slicer

    if _is_synthetic_id(task_id):
        syn = _try_import_synthetic()
        if syn is None:
            raise KeyError(f"unknown synthetic task_id {task_id!r} (synthetic_train not installed)")
        getter = getattr(syn, "get_synthetic_sliced_task", None)
        if not callable(getter):
            raise KeyError(f"unknown synthetic task_id {task_id!r}")
        return getter(task_id)
    return slicer.slice_task(task_id)


# ---------------------------------------------------------------------------
# Public listing & sampling API
# ---------------------------------------------------------------------------


def list_projects(
    split: CorpusSplit | None = None,
    *,
    include_held_out: bool = False,
    allow_held_out: bool | None = None,
) -> list[str]:
    from . import slicer

    split_val = _validate_split_value(split, field_name="split")
    want_held_out = (split_val == HELD_OUT_SPLIT) or include_held_out
    ho_manifest: dict[str, Any] | None = None
    if want_held_out:
        ho_manifest = _require_held_out_manifest(allow_held_out=allow_held_out)

    if split_val is None:
        names: list[str] = []
        seen: set[str] = set()
        for p in slicer._public_manifest().get("projects", []):
            if p["name"] not in seen:
                seen.add(p["name"])
                names.append(p["name"])
        if ho_manifest is not None:
            for p in ho_manifest.get("projects", []):
                if p["name"] not in seen:
                    seen.add(p["name"])
                    names.append(p["name"])
        return names

    entries = _collect_real_entries(
        split_val=split_val,
        excl_set=frozenset(),
        tag_val=None,
        include_held_out=include_held_out,
        allow_held_out=allow_held_out,
    )
    out: list[str] = []
    seen_p: set[str] = set()
    for entry, _ in entries:
        pname = entry["project"]
        if pname not in seen_p:
            seen_p.add(pname)
            out.append(pname)
    return out


def task_ids(
    split: CorpusSplit | None = None,
    *,
    exclude_splits: Sequence[CorpusSplit] | None = None,
    tag: str | None = None,
    include_held_out: bool = False,
    include_synthetic: bool = False,
    allow_held_out: bool | None = None,
) -> list[str]:
    split_val = _validate_split_value(split, field_name="split")
    excl_set = frozenset(_normalize_exclude_splits(exclude_splits))
    tag_val = _validate_tag(tag)

    entries = _collect_real_entries(
        split_val=split_val,
        excl_set=excl_set,
        tag_val=tag_val,
        include_held_out=include_held_out,
        allow_held_out=allow_held_out,
    )
    ids = [entry["id"] for entry, _ in entries]
    syn_items = _synthetic_summaries(
        split_val=split_val,
        excl_set=excl_set,
        tag_val=tag_val,
        include_synthetic=include_synthetic,
    )
    ids.extend(item.task_id for item in syn_items)
    return ids


def list_tasks(
    split: CorpusSplit | None = None,
    *,
    exclude_splits: Sequence[CorpusSplit] | None = None,
    tag: str | None = None,
    include_held_out: bool = False,
    include_synthetic: bool = False,
    allow_held_out: bool | None = None,
) -> list[TaskSummary]:
    from . import slicer

    split_val = _validate_split_value(split, field_name="split")
    excl_set = frozenset(_normalize_exclude_splits(exclude_splits))
    tag_val = _validate_tag(tag)

    entries = _collect_real_entries(
        split_val=split_val,
        excl_set=excl_set,
        tag_val=tag_val,
        include_held_out=include_held_out,
        allow_held_out=allow_held_out,
    )
    out: list[TaskSummary] = []
    for entry, _ in entries:
        tid = entry["id"]
        s = slicer.slice_task(tid)
        out.append(
            TaskSummary(
                task_id=tid,
                project=s.project,
                license=s.license,
                source_file=s.source_file,
                function_name=s.function_name,
                harness_kind=s.harness,
                source_lines=s.source_lines,
                split=s.split,
                repo_group=s.repo_group,
                author_group=s.author_group,
                algorithm_family=s.algorithm_family,
                base_function=s.base_function,
                tags=list(s.tags),
            )
        )
    out.extend(
        _synthetic_summaries(
            split_val=split_val,
            excl_set=excl_set,
            tag_val=tag_val,
            include_synthetic=include_synthetic,
        )
    )
    return out


# ---------------------------------------------------------------------------
# Materialization (fast-plain-first validation + metadata propagation)
# ---------------------------------------------------------------------------


def _run_outputs(
    code: str,
    abi: str,
    driver: str,
    inputs: list[bytes],
    *,
    sanitize: bool,
    tc: Any,
    sbx: Any,
) -> tuple[list[bytes] | None, str]:
    from ..verifier import sandbox as sb

    res = tc.compile_shared(code, abi, sanitize=sanitize)
    if not res.ok or res.so_path is None:
        return None, f"{res.category}: {res.stderr[-200:]}"
    try:
        runner = sb.build_runner(abi, driver, sanitize=sanitize)
        r = sbx.run(
            res.so_path,
            runner,
            inputs,
            timeout=10.0 if not sanitize else 30.0,
            sanitize=sanitize,
            mem_mb=2048,
        )
    finally:
        res.cleanup()
    if not r.ok:
        return None, f"{r.status}: {r.detail} {sb.sanitizer_summary(r.stderr) if sanitize else ''}"[:300]
    return r.outputs, ""


def _collect_protect_constants(s: SlicedTask, spec: PerturbationSpec) -> list[int | str]:
    merged: list[int | str] = []
    for group in (
        s.protect_constants,
        s.perturb_hints.get("protect_constants"),
        spec.plugin_params.get("protect_constants") if isinstance(spec.plugin_params, dict) else None,
    ):
        if isinstance(group, Collection) and not isinstance(group, (str, bytes)):
            for item in group:
                if not isinstance(item, bool) and isinstance(item, (int, str)):
                    merged.append(item)
    return merged


def materialize_task(
    task_id: str,
    perturbation: PerturbationSpec | None = None,
    *,
    fuzz_count: int | None = None,
    fuzz_seed: int = 1337,
    include_orig_disassembly: bool = True,
    toolchain: Any = None,
    sandbox: Any = None,
) -> TargetFunctionSpec:
    """Slice -> perturb (fast-plain-first validated) -> compute vectors/metrics -> TargetFunctionSpec."""
    from ..verifier.compiler import get_toolchain
    from ..verifier.sandbox import get_sandbox
    from .perturb import perturb_source
    from .slicer import edge_inputs, fuzz_inputs

    tc = toolchain or get_toolchain()
    sbx = sandbox or get_sandbox()
    s = _slice_any_task(task_id)
    eff_fuzz_count = (
        int(fuzz_count)
        if fuzz_count is not None
        else (HELD_OUT_FUZZ_COUNT if s.split == HELD_OUT_SPLIT else DEFAULT_FUZZ_COUNT)
    )

    spec = perturbation or PerturbationSpec()
    if not spec.passes and s.perturb_hints.get("passes"):
        spec = spec.model_copy(update={"passes": list(s.perturb_hints["passes"])})
    edge = edge_inputs(s.fuzz, s.kats)
    val_inputs = [b for _, b in edge]
    if s.fuzz.get("alphabet", "bytes") == "bytes":
        lo = max(0, int(s.fuzz.get("min_len", 0)))
        hi = max(lo, int(s.fuzz.get("max_len", 64)))
        seen_val = set(val_inputs)
        for idx_n, n in enumerate(range(lo, min(hi, lo + 24) + 1)):
            probe = bytes(((idx_n * 17 + j * 13 + 5) & 0xFF) for j in range(n))
            if probe not in seen_val:
                seen_val.add(probe)
                val_inputs.append(probe)
    val_inputs.extend(fuzz_inputs(s.fuzz, VALIDATION_FUZZ, 0xC0FFEE))

    base_out, why = _run_outputs(s.original_c, s.abi_header, s.driver_c, val_inputs, sanitize=False, tc=tc, sbx=sbx)
    if base_out is None:
        raise RuntimeError(f"unperturbed slice {task_id} failed to build/run: {why}")
    min_div = float(s.perturb_hints.get("min_divergence", 0.3))
    min_distinct = int(s.perturb_hints.get("min_distinct", 3))
    protect_consts = _collect_protect_constants(s, spec)

    def validate(code: str) -> tuple[bool, str]:
        # Fast-plain-first: reject compile/divergence/degenerate candidates before slow ASan/UBSan
        plain, pwhy = _run_outputs(code, s.abi_header, s.driver_c, val_inputs, sanitize=False, tc=tc, sbx=sbx)
        if plain is None:
            return False, f"build/run: {pwhy}"
        diff = sum(1 for a, b in zip(plain, base_out, strict=True) if a != b) / max(1, len(plain))
        if diff < min_div:
            return False, f"divergence {diff:.2f} < {min_div}"
        if len(set(plain)) < min_distinct:
            return False, "degenerate (near-constant) output"
        san, swhy = _run_outputs(code, s.abi_header, s.driver_c, val_inputs, sanitize=True, tc=tc, sbx=sbx)
        if san is None:
            return False, f"sanitizer/build: {swhy}"
        if plain != san:
            return False, "UB-dependent behaviour (sanitized != plain)"
        return True, ""

    perturbed, spec_out, reasons = perturb_source(
        s.marked_c,
        spec,
        task_id,
        validate=validate,
        protect_constants=protect_consts or None,
    )
    if spec.enabled and spec.profile != "none" and perturbed is None:
        raise RuntimeError(f"could not find a valid perturbation for {task_id}: {reasons[-3:]}")
    truth = perturbed if perturbed is not None else s.original_c

    visible = list(edge)
    truth_out, why = _run_outputs(
        truth,
        s.abi_header,
        s.driver_c,
        [b for _, b in visible],
        sanitize=False,
        tc=tc,
        sbx=sbx,
    )
    if truth_out is None:
        raise RuntimeError(f"ground truth for {task_id} failed to run: {why}")
    vectors = [
        TestVector(
            name=n,
            kind="unit" if n.startswith("unit_") else "edge",
            inputs={"hex": b.hex()},
            expected_output=o.hex(),
        )
        for (n, b), o in zip(visible, truth_out, strict=True)
    ]
    from ..verifier.diff_harness import orig_shared_object

    full = TargetFunctionSpec(
        task_id=task_id,
        project=s.project,
        license=s.license,
        source_file=s.source_file,
        source_commit=s.source_commit,
        function_name=s.function_name,
        abi_header=s.abi_header,
        harness_kind=s.harness,
        driver_c_code=s.driver_c,
        original_c_code=s.original_c,
        perturbed_c_code=perturbed,
        perturbation=spec_out if perturbed is not None else None,
        split=s.split,
        repo_group=s.repo_group,
        author_group=s.author_group,
        algorithm_family=s.algorithm_family,
        base_function=s.base_function,
        tags=list(s.tags),
        test_vectors=vectors,
        fuzz_count=eff_fuzz_count,
        fuzz_seed=fuzz_seed,
        metadata={
            "fuzz": s.fuzz,
            "perturb_rejections": len(reasons),
            "source_lines": s.source_lines,
            "perturbation_validated": perturbed is not None,
            "origin": s.origin,
        },
    )
    so = orig_shared_object(full, tc)
    full.orig_metrics = tc.static_metrics(truth, so)
    if include_orig_disassembly:
        full.orig_disassembly = tc.disassemble(so)
    return full


def sample_task(
    project: str | None = None,
    task_id: str | None = None,
    perturbation: PerturbationSpec | None = None,
    *,
    split: CorpusSplit | None = None,
    exclude_splits: Sequence[CorpusSplit] | None = None,
    tag: str | None = None,
    fuzz_count: int | None = None,
    fuzz_seed: int = 1337,
    include_orig_disassembly: bool = True,
    include_held_out: bool = False,
    include_synthetic: bool = False,
    allow_held_out: bool | None = None,
) -> TargetFunctionSpec:
    from . import slicer

    split_val = _validate_split_value(split, field_name="split")
    excl_set = frozenset(_normalize_exclude_splits(exclude_splits))
    tag_val = _validate_tag(tag)

    if split_val == HELD_OUT_SPLIT or include_held_out:
        _require_held_out_manifest(allow_held_out=allow_held_out)

    if task_id is not None:
        is_ho_id = task_id in slicer._held_out_task_id_set()
        if is_ho_id:
            _require_held_out_manifest(allow_held_out=allow_held_out, reason=f"task_id={task_id!r}")
        if _is_synthetic_id(task_id):
            syn_items = _synthetic_summaries(
                split_val=None,
                excl_set=frozenset(),
                tag_val=None,
                include_synthetic=True,
            )
            match_syn = next((item for item in syn_items if item.task_id == task_id), None)
            if match_syn is None:
                raise KeyError(f"unknown synthetic task_id {task_id!r}")
            t_split: CorpusSplit = match_syn.split
            t_tags = list(match_syn.tags)
        else:
            entry = slicer.task_entry(task_id, include_held_out=is_ho_id)
            t_split = entry.get("split") or (HELD_OUT_SPLIT if is_ho_id else "train")
            t_tags = list(entry.get("tags") or ())
        if split_val is not None and t_split != split_val:
            raise KeyError(f"task {task_id!r} has split={t_split!r}, requested split={split_val!r}")
        if t_split in excl_set:
            raise KeyError(f"task {task_id!r} belongs to excluded split={t_split!r}")
        if tag_val is not None and tag_val not in t_tags:
            raise KeyError(f"task {task_id!r} does not carry tag={tag_val!r}")
        return materialize_task(
            task_id,
            perturbation,
            fuzz_count=fuzz_count,
            fuzz_seed=fuzz_seed,
            include_orig_disassembly=include_orig_disassembly,
        )

    entries = _collect_real_entries(
        split_val=split_val,
        excl_set=excl_set,
        tag_val=tag_val,
        include_held_out=include_held_out,
        allow_held_out=allow_held_out,
    )
    pool = [e["id"] for e, _ in entries if project is None or e["project"] == project]
    syn_items = _synthetic_summaries(
        split_val=split_val,
        excl_set=excl_set,
        tag_val=tag_val,
        include_synthetic=include_synthetic,
    )
    pool.extend(item.task_id for item in syn_items if project is None or item.project == project)
    if not pool:
        raise KeyError(
            f"no tasks match project={project!r} split={split_val!r} "
            f"exclude_splits={sorted(excl_set)!r} tag={tag_val!r}"
        )
    seed = perturbation.seed if perturbation else 42
    chosen_id = random.Random(seed).choice(pool)
    return materialize_task(
        chosen_id,
        perturbation,
        fuzz_count=fuzz_count,
        fuzz_seed=fuzz_seed,
        include_orig_disassembly=include_orig_disassembly,
    )


# ---------------------------------------------------------------------------
# Parallel KAT & ThreadSanitizer (TSan) corpus gates
# ---------------------------------------------------------------------------


def _resolve_workers(max_workers: int | None, n_items: int) -> int:
    if n_items <= 1 or multiprocessing.current_process().daemon:
        return 1
    if max_workers is not None:
        return max(1, min(int(max_workers), n_items))
    return max(1, min(8, os.cpu_count() or 2, n_items))


def _check_kat_worker(task_id: str) -> list[str]:
    from ..verifier.compiler import get_toolchain
    from ..verifier.sandbox import get_sandbox

    tc, sbx = get_toolchain(), get_sandbox()
    s = _slice_any_task(task_id)
    if not s.kats:
        return [f"{task_id}: no KATs defined"]
    outs, why = _run_outputs(
        s.original_c,
        s.abi_header,
        s.driver_c,
        [bytes.fromhex(k["in_hex"]) for k in s.kats],
        sanitize=False,
        tc=tc,
        sbx=sbx,
    )
    if outs is None:
        return [f"{task_id}: {why}"]
    bad: list[str] = []
    for k, o in zip(s.kats, outs, strict=True):
        if o.hex() != k["out_hex"]:
            bad.append(f"{task_id}: in={k['in_hex']} expected={k['out_hex']} got={o.hex()}")
    return bad


def selfcheck_kats(
    task_ids_subset: Sequence[str] | None = None,
    *,
    include_held_out: bool = False,
    max_workers: int | None = None,
) -> list[str]:
    """Run every manifest known-answer test on the UNPERTURBED slice; return failures."""
    if include_held_out:
        _require_held_out_manifest()
    tids = list(task_ids_subset) if task_ids_subset is not None else task_ids(include_held_out=include_held_out)
    if not tids:
        return []
    workers = _resolve_workers(max_workers, len(tids))
    bad: list[str] = []
    if workers <= 1:
        for tid in tids:
            bad.extend(_check_kat_worker(tid))
        return bad
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for errs in ex.map(_check_kat_worker, tids):
            bad.extend(errs)
    return bad


def check_source_tsan(
    source_c: str,
    abi_header: str,
    driver_c: str,
    inputs: list[bytes],
    *,
    expected_outputs: list[bytes] | None = None,
    threads: int = 4,
    calls_per_thread: int = 200,
    task_label: str = "source",
    timeout: float | None = None,
) -> list[str]:
    """Compile & execute ``source_c`` under ThreadSanitizer (``threads`` x ``calls_per_thread``).

    Isolates TSan runner builds (~1.48 MB each) inside an ephemeral temporary cache
    directory so TSan artifacts NEVER pollute ``OBF_RE_RL_BAKED_CACHE`` or leak ``/tmp``.
    """
    from ..verifier import sandbox as sb
    from ..verifier.compiler import get_toolchain
    from ..verifier.sandbox import get_sandbox

    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if calls_per_thread < 1:
        raise ValueError(f"calls_per_thread must be >= 1, got {calls_per_thread}")
    if not inputs:
        return [f"{task_label}: no inputs provided for TSan check"]

    run_inputs = list(inputs)
    reps = max(1, math.ceil(calls_per_thread / len(run_inputs)))
    if reps > 1000:
        tile = math.ceil(reps / 1000)
        run_inputs = run_inputs * tile
        reps = max(1, math.ceil(calls_per_thread / len(run_inputs)))
    eff_timeout = float(timeout) if timeout is not None else max(20.0, 5.0 * threads)

    with tempfile.TemporaryDirectory(prefix="obf_tsan_cache_") as tsan_cache, _TSAN_ENV_LOCK:
        prev_cache = os.environ.get("OBF_RE_RL_CACHE")
        os.environ["OBF_RE_RL_CACHE"] = tsan_cache
        try:
            tc = get_toolchain()
            sbx = get_sandbox()
            comp = tc.compile_shared(source_c, abi_header, sanitizer="tsan")
            if not comp.ok or comp.so_path is None:
                return [f"{task_label}: tsan compile failed ({comp.category}): {comp.stderr[-300:]}"]
            try:
                runner = sb.build_runner(abi_header, driver_c, sanitizer="tsan")
                res = sbx.run(
                    comp.so_path,
                    runner,
                    run_inputs,
                    timeout=eff_timeout,
                    sanitize=True,
                    tsan=True,
                    threads=threads,
                    reps=reps,
                    mem_mb=4096,
                )
            finally:
                comp.cleanup()
        finally:
            if prev_cache is None:
                os.environ.pop("OBF_RE_RL_CACHE", None)
            else:
                os.environ["OBF_RE_RL_CACHE"] = prev_cache

    if not res.ok:
        summary = sb.sanitizer_summary(res.stderr)
        detail = f"{res.detail} {summary}".strip()
        return [f"{task_label}: tsan {res.status} (rc={res.returncode}): {detail}"[:400]]

    if expected_outputs is not None:
        if len(res.outputs) < len(expected_outputs):
            return [
                f"{task_label}: tsan produced only {len(res.outputs)}/{len(expected_outputs)} outputs"
            ]
        for idx, (exp, got) in enumerate(zip(expected_outputs, res.outputs[: len(expected_outputs)], strict=True)):
            if got != exp:
                return [
                    f"{task_label}: tsan output mismatch at idx={idx} expected={exp.hex()} got={got.hex()}"
                ]
    return []


def _check_tsan_worker(args: tuple[str, int, int]) -> list[str]:
    from .slicer import edge_inputs

    task_id, threads, calls_per_thread = args
    s = _slice_any_task(task_id)
    if s.kats:
        inputs = [bytes.fromhex(k["in_hex"]) for k in s.kats]
        expected: list[bytes] | None = [bytes.fromhex(k["out_hex"]) for k in s.kats]
    else:
        inputs = [b for _, b in edge_inputs(s.fuzz, [])[:4]]
        expected = None
    return check_source_tsan(
        s.original_c,
        s.abi_header,
        s.driver_c,
        inputs,
        expected_outputs=expected,
        threads=threads,
        calls_per_thread=calls_per_thread,
        task_label=task_id,
    )


def selfcheck_tsan(
    task_ids_subset: Sequence[str] | None = None,
    *,
    include_held_out: bool = False,
    threads: int = 4,
    calls_per_thread: int = 200,
    max_workers: int | None = None,
) -> list[str]:
    """Run the 4-thread x 200-call ThreadSanitizer corpus gate; return failures."""
    if include_held_out:
        _require_held_out_manifest()
    tids = list(task_ids_subset) if task_ids_subset is not None else task_ids(include_held_out=include_held_out)
    if not tids:
        return []
    workers = _resolve_workers(max_workers, len(tids))
    work = [(tid, threads, calls_per_thread) for tid in tids]
    bad: list[str] = []
    if workers <= 1:
        for item in work:
            bad.extend(_check_tsan_worker(item))
        return bad
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for errs in ex.map(_check_tsan_worker, work):
            bad.extend(errs)
    return bad
