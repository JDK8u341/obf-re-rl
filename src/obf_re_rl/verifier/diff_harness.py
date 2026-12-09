"""ABI hot-swap differential testing: ``liborig.so`` vs ``libobf.so`` / ``libred.so``.

The task's trusted driver is compiled once into a runner; the *same* runner
executes the original (ground-truth, possibly perturbed) shared object and the
candidate shared object in two separate sandboxed processes, on identical input
frames, and the output frames are compared byte-for-byte.

Input suite = visible structured unit/edge vectors carried by the task
+ hidden randomized fuzz vectors (seeded from ``fuzz_seed`` and the candidate's
own hash, so they cannot be predicted/hard-coded ahead of time).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..protocol import PassPipelineSpec, TargetFunctionSpec
from . import compiler as cc
from . import sandbox as sb

DEFAULT_BENCH_REPS = 30
DEFAULT_FUZZ_COUNT = 48
HELD_OUT_FUZZ_COUNT = 100


@dataclass
class InputCase:
    name: str
    kind: str  # unit | edge | fuzz
    data: bytes


@dataclass
class DiffOutcome:
    passed: bool = False
    failure_category: str = "none"
    failure_detail: str = ""
    tests_total: int = 0
    tests_passed: int = 0
    first_mismatch: str | None = None
    runtime_ms_orig: float | None = None
    runtime_ms_candidate: float | None = None
    sanitizer_passed: bool = False
    sanitizer_stderr: str = ""
    sandbox_mode: str = "seccomp_rlimit"
    orig_outputs: list[bytes] = field(default_factory=list)
    tsan_passed: bool = True
    tsan_stderr: str = ""


def visible_cases(task: TargetFunctionSpec) -> list[InputCase]:
    cases = []
    for tv in task.test_vectors:
        h = tv.inputs.get("hex")
        if isinstance(h, str):
            cases.append(InputCase(tv.name, tv.kind, bytes.fromhex(h)))
    return cases


def fuzz_params(task: TargetFunctionSpec) -> dict:
    f = task.metadata.get("fuzz") if isinstance(task.metadata, dict) else None
    return dict(f) if isinstance(f, dict) else {"alphabet": "bytes", "min_len": 0, "max_len": 64}


def hidden_fuzz_cases(task: TargetFunctionSpec, salt: str) -> list[InputCase]:
    from ..corpus.slicer import fuzz_inputs

    seed = int.from_bytes(hashlib.sha256(f"{task.fuzz_seed}:{salt}".encode()).digest()[:8], "little")
    count = int(task.fuzz_count)
    if getattr(task, "split", "train") == "final_held_out":
        count = max(count, HELD_OUT_FUZZ_COUNT)
    return [InputCase(f"fuzz_{i}", "fuzz", b) for i, b in enumerate(fuzz_inputs(fuzz_params(task), count, seed))]


def build_cases(task: TargetFunctionSpec, salt: str) -> list[InputCase]:
    return visible_cases(task) + hidden_fuzz_cases(task, salt)


def orig_shared_object(task: TargetFunctionSpec, toolchain: cc.Toolchain) -> Path:
    """Compile (cached) the clean, un-obfuscated ground-truth ``liborig.so`` for a task."""
    src = task.ground_truth_c_code
    # Always key clean ground truth by target_arch/base compiler so Level-2 pass toolchains
    # share the same clean un-obfuscated liborig.so cache.
    base_name = "x86_64_clang" if toolchain.name == "x86_64_clang18_obfpass" else toolchain.name
    key = cc.sha256_text("orig-v1", base_name, src, task.abi_header)
    hit = cc.cache_lookup(key, "liborig.so")
    if hit:
        return hit
    res = toolchain.compile_shared(src, task.abi_header, pass_pipeline=None)
    if not res.ok or res.so_path is None:
        raise cc.ToolError(f"ground-truth compile failed ({res.category}): {res.stderr[-800:]}")
    try:
        return cc.cache_store(key, "liborig.so", res.so_path)
    finally:
        res.cleanup()


def _driver(task: TargetFunctionSpec) -> str:
    if not task.driver_c_code:
        raise ValueError(f"task {task.task_id} has no driver_c_code")
    return task.driver_c_code


def run_orig(task: TargetFunctionSpec, cases: list[InputCase], toolchain: cc.Toolchain,
             sandbox: sb.SandboxBackend, timeout: float = 10.0) -> list[bytes]:
    runner = sb.build_runner(task.abi_header, _driver(task))
    so = orig_shared_object(task, toolchain)
    res = sandbox.run(so, runner, [c.data for c in cases], timeout=timeout)
    if not res.ok:
        raise cc.ToolError(f"ground-truth execution failed: {res.status} {res.detail} {res.stderr[:300]}")
    return res.outputs


def _hex(b: bytes, n: int = 64) -> str:
    s = b.hex()
    return s if len(s) <= 2 * n else s[: 2 * n] + "..."


def differential_test(
    task: TargetFunctionSpec,
    candidate_so: Path,
    candidate_source: str,
    *,
    toolchain: cc.Toolchain,
    sandbox: sb.SandboxBackend,
    salt: str = "",
    timeout: float = 5.0,
    enable_sanitizers: bool = True,
    measure_runtime: bool = True,
    extra_flags: list[str] | None = None,
    pass_pipeline: PassPipelineSpec | None = None,
    enable_tsan: bool = False,
    tsan_threads: int = 4,
    tsan_reps: int = 2,
) -> DiffOutcome:
    out = DiffOutcome(sandbox_mode=sandbox.describe(), tsan_passed=not enable_tsan)
    effective_salt = salt or hashlib.sha256(
        (candidate_source + (pass_pipeline.model_dump_json() if pass_pipeline else "")).encode()
    ).hexdigest()
    cases = build_cases(task, effective_salt)
    out.tests_total = len(cases)
    try:
        runner = sb.build_runner(task.abi_header, _driver(task))
        expected = run_orig(task, cases, toolchain, sandbox, timeout=max(timeout, 10.0))
    except (cc.ToolError, ValueError) as e:
        out.failure_category, out.failure_detail = "internal_error", str(e)[:800]
        return out
    # consistency of visible expected outputs (guards against stale / tampered tasks)
    for tv in task.test_vectors:
        h = tv.inputs.get("hex")
        if isinstance(h, str) and isinstance(tv.expected_output, str):
            idx = next((i for i, c in enumerate(cases) if c.name == tv.name and c.data.hex() == h), None)
            if idx is not None and expected[idx].hex() != tv.expected_output:
                out.failure_category = "internal_error"
                out.failure_detail = f"task vector {tv.name} disagrees with ground truth (stale task spec?)"
                return out
    out.orig_outputs = expected

    res = sandbox.run(candidate_so, runner, [c.data for c in cases], timeout=timeout)
    got = res.outputs
    passed = 0
    first = None
    for i, c in enumerate(cases):
        if i < len(got) and got[i] == expected[i]:
            passed += 1
        elif first is None and i < len(got):
            if c.kind == "fuzz":
                first = f"hidden fuzz case {i}: input={_hex(c.data)} got={_hex(got[i])} (differs from reference)"
            else:
                first = f"vector '{c.name}' ({c.kind}): input={_hex(c.data)} expected={_hex(expected[i])} got={_hex(got[i])}"
    out.tests_passed = passed
    out.first_mismatch = first
    if not res.ok:
        out.failure_category = {
            "timeout": "sandbox_timeout", "sandbox_violation": "sandbox_crash", "crash": "sandbox_crash",
            "load_error": "link_error", "sandbox_unavailable": "internal_error", "internal_error": "internal_error",
        }.get(res.status, "sandbox_crash")
        out.failure_detail = res.detail
        if out.first_mismatch is None and res.status in ("crash", "sandbox_violation", "timeout"):
            out.first_mismatch = f"candidate terminated before vector {len(got)}: {res.detail}"
        return out
    if passed != len(cases):
        out.failure_category = "functional_mismatch"
        out.failure_detail = f"{passed}/{len(cases)} vectors matched"
        return out
    out.passed = True

    if measure_runtime:
        try:
            so_orig = orig_shared_object(task, toolchain)
            reps = DEFAULT_BENCH_REPS
            to, tc_times = [], []
            for _ in range(3):
                ro = sandbox.run(so_orig, runner, [c.data for c in cases], timeout=timeout * 4, bench_reps=reps)
                rc = sandbox.run(candidate_so, runner, [c.data for c in cases], timeout=timeout * 4, bench_reps=reps)
                if ro.bench_ns is not None:
                    to.append(ro.bench_ns)
                if rc.bench_ns is not None:
                    tc_times.append(rc.bench_ns)
                elif not rc.ok:
                    out.passed = False
                    out.failure_category = "sandbox_timeout" if rc.status == "timeout" else "sandbox_crash"
                    out.failure_detail = f"benchmark phase: {rc.detail}"
                    return out
            if to and tc_times:
                out.runtime_ms_orig = min(to) / 1e6 / reps
                out.runtime_ms_candidate = min(tc_times) / 1e6 / reps
        except cc.ToolError as e:
            out.failure_detail = f"runtime measurement unavailable: {e}"[:300]

    if enable_sanitizers:
        out.sanitizer_passed, out.sanitizer_stderr = _sanitizer_pass(
            task, candidate_source, cases, expected, toolchain, sandbox, timeout, extra_flags,
            pass_pipeline=pass_pipeline,
        )
        if not out.sanitizer_passed:
            out.passed = False
            out.failure_category = "sanitizer_error"
            out.failure_detail = "ASan/UBSan detected memory or undefined behaviour in candidate"
    else:
        out.sanitizer_passed = True

    if enable_tsan and out.passed:
        out.tsan_passed, out.tsan_stderr = _tsan_pass(
            task,
            candidate_source,
            cases,
            expected,
            toolchain,
            sandbox,
            timeout,
            extra_flags,
            pass_pipeline=pass_pipeline,
            threads=tsan_threads,
            reps=tsan_reps,
        )
        if not out.tsan_passed:
            out.passed = False
            out.sanitizer_passed = False
            combined = "\n".join(p for p in (out.sanitizer_stderr, out.tsan_stderr) if p)
            out.sanitizer_stderr = combined[:600]
            out.failure_category = "sanitizer_error"
            out.failure_detail = "ThreadSanitizer detected data race or thread-safety violation in candidate"
    return out


def _sanitizer_pass(
    task, source, cases, expected, toolchain, sandbox, timeout, extra_flags,
    *, pass_pipeline: PassPipelineSpec | None = None,
) -> tuple[bool, str]:
    san = toolchain.compile_shared(
        source, task.abi_header, sanitize=True, extra_flags=extra_flags, pass_pipeline=pass_pipeline
    )
    if not san.ok or san.so_path is None:
        return False, f"sanitizer build failed: {san.stderr[-400:]}"
    try:
        # The sanitized build runs WITHOUT the strict syscall allow-list, so re-check its imports:
        # only libc whitelist + sanitizer runtime symbols may appear (guards `#ifdef __SANITIZE_ADDRESS__` tricks).
        bad = [s for s in san.undefined_symbols
               if s not in cc.ALLOWED_UNDEFINED_SYMBOLS and not s.startswith(cc.SANITIZER_SYMBOL_PREFIXES)]
        if bad:
            return False, "sanitized build imports non-whitelisted symbols: " + ", ".join(bad[:6])
        try:
            runner = sb.build_runner(task.abi_header, _driver(task), sanitize=True)
        except cc.ToolError as e:
            return False, f"sanitizer runner unavailable: {e}"[:400]
        res = sandbox.run(san.so_path, runner, [c.data for c in cases], timeout=timeout * 6, sanitize=True, mem_mb=2048)
    finally:
        san.cleanup()
    if not res.ok:
        return False, (sb.sanitizer_summary(res.stderr) or res.detail)[:600]
    if res.outputs != expected:
        return False, "sanitized build diverges from reference (UB-dependent behaviour)"
    return True, ""


def _tsan_pass(
    task: TargetFunctionSpec,
    source: str,
    cases: list[InputCase],
    expected: list[bytes],
    toolchain: cc.Toolchain,
    sandbox: sb.SandboxBackend,
    timeout: float,
    extra_flags: list[str] | None,
    *,
    pass_pipeline: PassPipelineSpec | None = None,
    threads: int = 4,
    reps: int = 2,
) -> tuple[bool, str]:
    tsan = toolchain.compile_shared(
        source,
        task.abi_header,
        sanitizer="tsan",
        extra_flags=extra_flags,
        pass_pipeline=pass_pipeline,
    )
    if not tsan.ok or tsan.so_path is None:
        tsan.cleanup()
        return False, f"tsan build failed: {tsan.stderr[-400:]}"
    try:
        bad = [
            s
            for s in tsan.undefined_symbols
            if s not in cc.ALLOWED_UNDEFINED_SYMBOLS and not s.startswith(cc.SANITIZER_SYMBOL_PREFIXES)
        ]
        if bad:
            return False, "tsan build imports non-whitelisted symbols: " + ", ".join(bad[:6])
        try:
            runner = sb.build_runner(task.abi_header, _driver(task), sanitizer="tsan")
        except cc.ToolError as e:
            return False, f"tsan runner unavailable: {e}"[:400]
        res = sandbox.run(
            tsan.so_path,
            runner,
            [c.data for c in cases],
            timeout=max(timeout * 8, 10.0),
            sanitize=True,
            tsan=True,
            threads=threads,
            reps=reps,
            mem_mb=4096,
        )
    finally:
        tsan.cleanup()
    if not res.ok:
        return False, (sb.sanitizer_summary(res.stderr) or res.detail)[:600]
    if res.outputs != expected:
        return False, "tsan multi-threaded build diverges from reference"
    return True, ""
