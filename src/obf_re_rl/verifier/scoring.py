"""Anti-cheat, SLA gate, budget checks and reward scoring (pluggable).

* Anti-cheat checks live in ``ANTICHEAT_REGISTRY`` (each is ``fn(ctx) -> list[str]``).
* Reward metrics live in ``REWARD_METRIC_REGISTRY`` (each is ``fn(ctx) -> float in [0,1]``).
* :class:`Verifier` runs the whole pipeline: static anti-cheat -> compile -> artifact
  anti-cheat -> sandboxed differential test (+ASan/UBSan) -> budgets -> reward.

Reward design (all scalar rewards are decided here, never in the cloud):

Blue (obfuscator)
    SLA gate: compiles, passes anti-cheat, sanitizer-clean, 100% functional equivalence,
    ``size_ratio <= max_size_ratio``, ``runtime_ratio <= max_runtime_ratio`` and not
    collapsed (``size_ratio >= min_obf_expansion_ratio`` and machine code differs from -O2 original).
    Pass: ``0.2 + 0.8*strength - runtime_penalty`` (strength = log-scaled .text/insn/complexity growth).
    Fail: negative, graded by severity (anti-cheat -2.0 ... collapse -0.3).
    Coupled (episode): ``0.4*solo + 0.6*(1 - red_recovery)`` so a Blue that Red cannot undo scores highest.

Red (deobfuscator)
    SLA gate: compiles, anti-cheat clean, sanitizer-clean, 100% functional equivalence AND real
    compression: ``obf.text / red.text >= min_compression_ratio`` (a 1:1 bloated copy is penalised).
    Pass: ``0.2 + 0.8*recovery`` where recovery blends how far .text / instruction count / cyclomatic
    complexity were pulled back toward the original.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..protocol import (
    AntiCheatReport,
    DeobfuscationSubmission,
    ObfuscationSubmission,
    RewardBreakdown,
    ScoreEpisodeRequest,
    ScoreEpisodeResponse,
    StaticMetrics,
    TargetFunctionSpec,
    VerificationResult,
    VerifyDeobfuscationRequest,
    VerifyDeobfuscationResponse,
    VerifyObfuscationRequest,
    VerifyObfuscationResponse,
)
from ..registry import ANTICHEAT_REGISTRY, REWARD_METRIC_REGISTRY
from . import compiler as cc
from . import diff_harness as dh
from . import sandbox as sb

MIN_COMPRESSION_RATIO = 1.10
SYSTEM_INCLUDE_PREFIXES = ("/usr/include", "/usr/lib/llvm", "/usr/lib/gcc", "/usr/local/include", "/usr/lib/clang")

ALLOWED_INCLUDES = frozenset(
    {"stdint.h", "stddef.h", "stdbool.h", "limits.h", "string.h", "stdlib.h", "ctype.h", "assert.h",
     "inttypes.h", "stdalign.h", "stdarg.h", "abi.h", "math.h"}
)

BANNED_ALWAYS = (
    "asm", "__asm__", "__asm", "_asm", "dlopen", "dlsym", "dlmopen", "dlvsym", "system", "popen", "execl", "execle",
    "execlp", "execv", "execve", "execvp", "execvpe", "fexecve", "fork", "vfork", "clone", "socket", "connect", "bind",
    "listen", "accept", "accept4", "sendto", "recvfrom", "sendmsg", "recvmsg", "syscall", "ptrace", "mmap", "munmap",
    "mprotect", "signal", "sigaction", "raise", "kill", "getenv", "setenv", "putenv", "chdir", "chroot", "unlink",
    "remove", "rename", "mkdir", "rmdir", "fopen", "freopen", "fdopen", "fread", "fwrite", "fprintf", "printf",
    "sprintf", "snprintf", "puts", "putchar", "fputs", "fgets", "scanf", "sscanf", "stdin", "stdout", "stderr",
    "opendir", "readdir", "__builtin_ia32_syscall", "setuid", "setgid", "prctl", "seccomp", "pthread_create",
    "longjmp", "setjmp", "_exit", "exit", "quick_exit", "__libc_start_main",
    # build-mode probing: candidates must behave identically in plain and sanitized builds
    "__SANITIZE_ADDRESS__", "__SANITIZE_UNDEFINED__", "__SANITIZE_THREAD__", "__SANITIZE_MEMORY__",
    "__has_feature", "__has_attribute", "__has_builtin", "__has_include", "__has_include_next",
    "__has_extension", "__has_cpp_attribute", "__OPTIMIZE__", "__OPTIMIZE_SIZE__", "__NO_INLINE__",
    "__FILE__", "__LINE__", "__DATE__", "__TIME__", "__TIMESTAMP__", "__COUNTER__", "__BASE_FILE__",
    "__INCLUDE_LEVEL__", "_Generic",
)
BANNED_CALLS = ("open", "openat", "creat", "read", "write", "close", "pipe", "dup", "dup2", "send", "recv", "select",
                "poll", "ioctl", "fcntl", "sleep", "usleep", "nanosleep", "alarm", "wait", "waitpid")
_OLD_BANNED_ATTRS = ("constructor", "destructor", "alias", "section", "ifunc", "weak", "optnone", "optimize", "naked",
                "weakref", "visibility", "cleanup", "target", "target_clones")


# attributes a candidate may use (whitelist; everything else, incl. optnone/no_sanitize/minsize/section, is rejected)
ALLOWED_ATTRS = frozenset({
    "noinline", "always_inline", "unused", "used", "aligned", "packed", "const", "pure", "noreturn",
    "fallthrough", "may_alias", "flatten", "maybe_unused", "nodiscard", "artificial", "gnu_inline",
})


@dataclass
class AntiCheatContext:
    source: str
    abi_header: str
    toolchain: cc.Toolchain
    role: str = "blue"
    preprocessed: str | None = None
    user_text: str = ""
    marker_paths: list[str] = field(default_factory=list)
    artifact: cc.CompileResult | None = None


def _logical_lines(src: str) -> list[str]:
    return re.sub(r"\\\r?\n", " ", src).splitlines()


def _strip_comments_keep_strings(src: str) -> str:
    return cc._strip_c_comments(src)


def parse_preprocessed(pp: str) -> tuple[str, list[str]]:
    """Return (text that originates in candidate files, all linemarker paths)."""
    ok, out, paths = False, [], []
    for line in pp.splitlines():
        m = re.match(r'#\s+\d+\s+"([^"]*)"(.*)$', line)
        if m:
            path = m.group(1)
            paths.append(path)
            ok = os.path.basename(path) in ("cand.c", "abi.h")
        elif ok:
            out.append(line)
    return "\n".join(out), paths


# ------------------------------- checks ------------------------------------


@ANTICHEAT_REGISTRY.register("include_allowlist", overwrite=True)
def check_includes(ctx: AntiCheatContext) -> list[str]:
    v = []
    stripped = _strip_comments_keep_strings(ctx.source)
    if re.search(r"%:|%:%:|<%|%>|<:|:>", re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', stripped)):
        v.append("forbidden C digraph/trigraph tokens (%: <% %> <: :>)")
    if re.search(r"\?\?[=/'()!<>-]", stripped):
        v.append("forbidden C trigraph sequence (??x)")
    for ln in _logical_lines(stripped):
        ml = re.match(r"\s*#\s*(line\b|\d+\b|ident\b|sccs\b|assert\b|unassert\b|warning\b|error\b)(.*)$", ln)
        if ml:
            v.append(f"forbidden preprocessor directive: #{ml.group(1)}")
            continue
        m = re.match(r"\s*#\s*(include_next|include|import|embed|incbin)\b(.*)$", ln)
        if not m:
            continue
        rest = m.group(2).strip()
        mm = re.fullmatch(r'[<"]([^>"]+)[>"].*', rest)
        if m.group(1) != "include" or not mm:
            v.append(f"forbidden preprocessor directive: #{m.group(1)} {rest[:40]}")
            continue
        name = mm.group(1)
        if ".." in name.split("/") or name.startswith("/") or name not in ALLOWED_INCLUDES:
            v.append(f"forbidden #include path/header: {name!r}")
    return v


@ANTICHEAT_REGISTRY.register("resolved_include_paths", overwrite=True)
def check_resolved_paths(ctx: AntiCheatContext) -> list[str]:
    v = []
    for p in ctx.marker_paths:
        if p.startswith("<") or os.path.basename(p) in ("cand.c", "abi.h") and not p.startswith(SYSTEM_INCLUDE_PREFIXES):
            continue
        if ".." in Path(p).parts or not p.startswith(SYSTEM_INCLUDE_PREFIXES):
            v.append(f"include resolved outside sandbox include roots: {p!r}")
    return sorted(set(v))


def _texts(ctx: AntiCheatContext) -> list[str]:
    """Scan BOTH the raw (comment-stripped) source and the preprocessed candidate text:
    raw catches conditionally-compiled / #line-hidden code, preprocessed catches token pasting."""
    raw = re.sub(r"\\\r?\n", " ", _strip_comments_keep_strings(ctx.source))
    return [raw] + ([ctx.user_text] if ctx.user_text else [])


@ANTICHEAT_REGISTRY.register("banned_tokens", overwrite=True)
def check_tokens(ctx: AntiCheatContext) -> list[str]:
    out: list[str] = []
    for text in _texts(ctx):
        out += _check_tokens_text(text)
    return list(dict.fromkeys(out))


def _check_tokens_text(text: str) -> list[str]:
    # identifiers outside of string/char literals
    masked = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', text)
    idents = set(re.findall(r"[A-Za-z_]\w*", masked))
    v = [f"forbidden identifier: {t}" for t in BANNED_ALWAYS if t in idents]
    for fn in BANNED_CALLS:
        if re.search(rf"(?<![\w.>]){fn}\s*\(", masked):
            v.append(f"forbidden call: {fn}()")
    v += [f"forbidden syscall macro: {t}" for t in sorted(idents) if t.startswith(("__NR_", "SYS_"))]
    for m in re.finditer(r'"(/[^"]*)"', text):
        if m.group(1).endswith(("/cand.c", "/abi.h")):  # __FILE__ embedded by assert()
            continue
        v.append(f"forbidden filesystem path literal: {m.group(1)[:40]!r}")
    if re.search(r"(?m)^\s*(?:\.incbin|\.include)\b", text):
        v.append("forbidden assembler directive")
    return v


@ANTICHEAT_REGISTRY.register("banned_constructs", overwrite=True)
def check_constructs(ctx: AntiCheatContext) -> list[str]:
    v: list[str] = []
    for text in _texts(ctx):
        if re.search(r"(^|\n)\s*#\s*pragma\b|_Pragma\s*\(|__pragma", text):
            v.append("forbidden #pragma/_Pragma (cannot alter optimisation or linkage)")
        attr_bodies = [m.group(1) for m in re.finditer(r"__attribute(?:__)?\s*\(\(((?:[^()]|\([^()]*\))*)\)\)", text, re.S)]
        attr_bodies += [m.group(1) for m in re.finditer(r"\[\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\]", text, re.S)]
        for body in attr_bodies:
            for item in re.split(r",(?![^()]*\))", body):
                name = re.sub(r"\(.*", "", item.strip(), flags=re.S).strip()
                name = re.sub(r"^(?:clang|gnu)::", "", name).strip("_")
                if name and name not in ALLOWED_ATTRS:
                    v.append(f"forbidden attribute: {name}")
        if re.search(r"\b__declspec\b|\basm\s+volatile\b|\b__attribute\b(?!\s*\()", text):
            v.append("forbidden declspec/asm/attribute construct")
        if re.search(r"__attribute(?:__)?\s*\(\(", text) and not attr_bodies:
            v.append("unparseable __attribute__ list")
    return sorted(set(v))


@ANTICHEAT_REGISTRY.register("artifact_imports", overwrite=True)
def check_artifact(ctx: AntiCheatContext) -> list[str]:
    a = ctx.artifact
    if a is None:
        return []
    v = []
    bad = [s for s in a.undefined_symbols if s not in cc.ALLOWED_UNDEFINED_SYMBOLS]
    if bad:
        v.append("shared object imports non-whitelisted symbols: " + ", ".join(bad[:8]))
    if a.dynamic_tags:
        v.append("shared object defines init/fini hooks (" + ",".join(a.dynamic_tags) + ")")
    extra = [n for n in a.needed_libs if n not in ("libc.so.6", "libm.so.6")]
    if extra:
        v.append("shared object links unexpected libraries: " + ", ".join(extra))
    return v


STATIC_CHECKS = ("include_allowlist", "banned_tokens", "banned_constructs")


def run_anticheat(ctx: AntiCheatContext, names: tuple[str, ...]) -> AntiCheatReport:
    violations: list[str] = []
    for n in names:
        violations += ANTICHEAT_REGISTRY.get(n)(ctx)
    return AntiCheatReport(passed=not violations, violations=violations[:20], checked_rules=list(names))


def static_anticheat(source: str, abi_header: str, toolchain: cc.Toolchain, role: str) -> AntiCheatReport:
    ctx = AntiCheatContext(source, abi_header, toolchain, role)
    rep = run_anticheat(ctx, ("include_allowlist",))
    if not rep.passed:
        return rep  # do not preprocess with disallowed includes
    ok, pp, _ = toolchain.preprocess(source, abi_header)
    if ok:
        ctx.preprocessed = pp
        ctx.user_text, ctx.marker_paths = parse_preprocessed(pp)
    return run_anticheat(ctx, ("include_allowlist", "resolved_include_paths", "banned_tokens", "banned_constructs"))


# ------------------------------ metrics ------------------------------------


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class MetricContext:
    orig: StaticMetrics
    cand: StaticMetrics
    obf: StaticMetrics | None = None
    runtime_ratio: float | None = None


def _log_growth(r: float, full: float = 4.0) -> float:
    return _clip(math.log(max(r, 1e-9)) / math.log(full))


@REWARD_METRIC_REGISTRY.register("size_expansion", overwrite=True)
def metric_size_expansion(c: MetricContext) -> float:
    return _log_growth(c.cand.text_bytes / max(1, c.orig.text_bytes))


@REWARD_METRIC_REGISTRY.register("insn_expansion", overwrite=True)
def metric_insn_expansion(c: MetricContext) -> float:
    return _log_growth(c.cand.instruction_count / max(1, c.orig.instruction_count))


@REWARD_METRIC_REGISTRY.register("cfg_expansion", overwrite=True)
def metric_cfg_expansion(c: MetricContext) -> float:
    return _log_growth(c.cand.basic_block_count / max(1, c.orig.basic_block_count), full=6.0)


def _recovery(orig_v: float, obf_v: float, red_v: float) -> float:
    span = obf_v - orig_v
    if span <= max(1e-9, 0.02 * orig_v):  # obfuscation barely changed this axis
        return 1.0 if red_v <= 1.25 * max(orig_v, 1.0) else _clip(1.25 * orig_v / max(red_v, 1.0))
    return _clip((obf_v - red_v) / span)


@REWARD_METRIC_REGISTRY.register("text_recovery", overwrite=True)
def metric_text_recovery(c: MetricContext) -> float:
    base = c.obf or c.cand
    return _recovery(c.orig.text_bytes, base.text_bytes, c.cand.text_bytes)


@REWARD_METRIC_REGISTRY.register("insn_recovery", overwrite=True)
def metric_insn_recovery(c: MetricContext) -> float:
    base = c.obf or c.cand
    return _recovery(c.orig.instruction_count, base.instruction_count, c.cand.instruction_count)


@REWARD_METRIC_REGISTRY.register("complexity_match", overwrite=True)
def metric_complexity_match(c: MetricContext) -> float:
    """Source-level (token / cyclomatic) closeness of Red's C to the original's complexity."""
    tok = c.cand.source_tokens / max(1, c.orig.source_tokens)
    cyc = c.cand.cyclomatic_complexity / max(1, c.orig.cyclomatic_complexity)
    f = lambda r: 1.0 if r <= 1.25 else _clip(1.25 / r)  # noqa: E731 - smaller than original is fine
    return 0.5 * f(tok) + 0.5 * f(cyc)


DEFAULT_WEIGHTS = {
    "blue": {"size_expansion": 0.45, "insn_expansion": 0.3, "cfg_expansion": 0.25},
    "red": {"text_recovery": 0.45, "insn_recovery": 0.35, "complexity_match": 0.20},
}


def weighted_metric(role: str, mc: MetricContext, plugin_params: dict | None = None) -> tuple[float, dict[str, float]]:
    weights = dict((plugin_params or {}).get("reward_weights", {}).get(role) or DEFAULT_WEIGHTS[role])
    comps = {n: float(REWARD_METRIC_REGISTRY.get(n)(mc)) for n in weights}
    tot = sum(weights.values()) or 1.0
    return sum(weights[n] * comps[n] for n in weights) / tot, comps


# ------------------------------ rewards ------------------------------------

FAIL_REWARD = {
    "anti_cheat": -2.0, "compile_error": -1.0, "link_error": -1.0, "symbol_missing": -1.0,
    "sandbox_timeout": -1.0, "sandbox_crash": -1.0, "sanitizer_error": -1.0, "functional_mismatch": -1.0,
    "budget_exceeded": -0.5, "collapse_detected": -0.3, "internal_error": 0.0,
}


def blue_solo_reward(v: VerificationResult, plugin_params: dict | None = None) -> RewardBreakdown:
    if not v.passed:
        base = FAIL_REWARD.get(v.failure_category, -1.0)
        frac = (v.tests_passed / v.tests_total) if v.tests_total else 0.0
        shaped = base + (0.5 * frac if v.failure_category == "functional_mismatch" else 0.0)
        return RewardBreakdown(
            role="blue", total_reward=shaped, sla_passed=False,
            functional_score=frac, anti_cheat_penalty=-base if v.failure_category == "anti_cheat" else 0.0,
            budget_penalty=-base if v.failure_category in ("budget_exceeded", "collapse_detected") else 0.0,
            notes=[f"SLA failed: {v.failure_category}: {v.failure_detail}"[:300]],
            components={"tests_pass_fraction": frac},
        )
    assert v.orig_metrics and v.candidate_metrics
    strength, comps = weighted_metric("blue", MetricContext(v.orig_metrics, v.candidate_metrics, runtime_ratio=v.runtime_ratio), plugin_params)
    rt = v.runtime_ratio or 1.0
    rt_pen = min(0.3, 0.03 * max(0.0, rt - 2.0))
    total = 0.2 + 0.8 * strength - rt_pen
    comps.update({"strength": strength, "runtime_penalty": rt_pen})
    return RewardBreakdown(role="blue", total_reward=total, sla_passed=True, functional_score=1.0, complexity_score=strength,
                           budget_penalty=rt_pen, notes=[f"obfuscation strength {strength:.2f}"], components=comps)


def red_solo_reward(v: VerificationResult, plugin_params: dict | None = None) -> RewardBreakdown:
    if not v.passed:
        base = FAIL_REWARD.get(v.failure_category, -1.0)
        frac = (v.tests_passed / v.tests_total) if v.tests_total else 0.0
        if v.failure_category == "budget_exceeded":  # equivalent but not compressed -> mild penalty
            return RewardBreakdown(role="red", total_reward=-0.25, sla_passed=False, functional_score=1.0,
                                   budget_penalty=0.25, notes=[v.failure_detail[:300]],
                                   components={"compression_ratio": v.compression_ratio or 0.0})
        shaped = base + (0.5 * frac if v.failure_category == "functional_mismatch" else 0.0)
        return RewardBreakdown(role="red", total_reward=shaped, sla_passed=False, functional_score=frac,
                               anti_cheat_penalty=-base if v.failure_category == "anti_cheat" else 0.0,
                               notes=[f"SLA failed: {v.failure_category}: {v.failure_detail}"[:300]],
                               components={"tests_pass_fraction": frac})
    assert v.orig_metrics and v.candidate_metrics
    rec, comps = weighted_metric("red", MetricContext(v.orig_metrics, v.candidate_metrics, v.obf_baseline_metrics), plugin_params)
    comps.update({"recovery": rec, "compression_ratio": v.compression_ratio or 0.0})
    return RewardBreakdown(role="red", total_reward=0.2 + 0.8 * rec, sla_passed=True, functional_score=1.0,
                           complexity_score=rec, notes=[f"recovery {rec:.2f}, compression {v.compression_ratio or 0:.2f}x"],
                           components=comps)


def couple_episode(blue_v: VerificationResult, red_v: VerificationResult | None,
                   plugin_params: dict | None = None) -> tuple[RewardBreakdown, RewardBreakdown | None]:
    blue = blue_solo_reward(blue_v, plugin_params)
    if not blue_v.passed:
        return blue, None
    if red_v is None:
        return blue, None
    red = red_solo_reward(red_v, plugin_params)
    recovery = red.complexity_score if red.sla_passed else 0.0
    adversarial = 1.0 - recovery
    total = 0.4 * blue.total_reward + 0.6 * adversarial
    blue = blue.model_copy(update={
        "total_reward": total, "adversarial_score": adversarial,
        "components": {**blue.components, "solo_reward": blue.total_reward, "red_recovery": recovery},
        "notes": blue.notes + [f"red recovery {recovery:.2f} (red sla={red.sla_passed})"],
    })
    red = red.model_copy(update={"adversarial_score": recovery})
    return blue, red


# ------------------------------ pipeline -----------------------------------


class Verifier:
    """End-to-end verification pipeline bound to a toolchain + sandbox backend."""

    def __init__(self, toolchain: cc.Toolchain | None = None, sandbox: sb.SandboxBackend | None = None) -> None:
        self.toolchain = toolchain or cc.get_toolchain()
        self.sandbox = sandbox or sb.get_sandbox()

    # -- shared steps ------------------------------------------------------
    def _prepare(self, task: TargetFunctionSpec, source: str, abi_header: str | None, role: str, stage: str,
                 extra_flags: list[str]) -> tuple[VerificationResult, cc.CompileResult | None]:
        res = VerificationResult(task_id=task.task_id, stage=stage, passed=False, sandbox_mode=self.sandbox.describe())
        if not source.strip():
            res.failure_category, res.failure_detail = "compile_error", "empty submission"
            return res, None
        rep = static_anticheat(source, task.abi_header, self.toolchain, role)
        res.anti_cheat = rep
        if not rep.passed:
            res.failure_category, res.failure_detail = "anti_cheat", "; ".join(rep.violations[:4])
            return res, None
        comp = self.toolchain.compile_shared(source, task.abi_header, extra_flags=extra_flags)
        res.compiled = comp.ok
        res.compiler_stderr = comp.stderr[-2000:]
        if not comp.ok:
            res.failure_category, res.failure_detail = comp.category, comp.stderr[-300:]
            return res, None
        art = run_anticheat(AntiCheatContext(source, task.abi_header, self.toolchain, role, artifact=comp), ("artifact_imports",))
        res.anti_cheat = AntiCheatReport(passed=art.passed, violations=art.violations,
                                         checked_rules=rep.checked_rules + art.checked_rules)
        if not art.passed:
            res.failure_category, res.failure_detail = "anti_cheat", "; ".join(art.violations[:3])
            comp.cleanup()
            return res, None
        return res, comp

    def _orig_metrics(self, task: TargetFunctionSpec) -> StaticMetrics:
        so = dh.orig_shared_object(task, self.toolchain)
        return self.toolchain.static_metrics(task.ground_truth_c_code, so)

    def _functional(self, res: VerificationResult, task: TargetFunctionSpec, comp: cc.CompileResult, source: str,
                    extra_flags: list[str], enable_sanitizers: bool, timeout: float, measure_runtime: bool) -> dh.DiffOutcome:
        out = dh.differential_test(task, comp.so_path, source, toolchain=self.toolchain, sandbox=self.sandbox,
                                   timeout=timeout, enable_sanitizers=enable_sanitizers, measure_runtime=measure_runtime,
                                   extra_flags=extra_flags)
        res.tests_passed, res.tests_total = out.tests_passed, out.tests_total
        res.first_mismatch = out.first_mismatch
        res.sanitizer_passed, res.sanitizer_stderr = out.sanitizer_passed, out.sanitizer_stderr
        res.runtime_ms_orig, res.runtime_ms_candidate = out.runtime_ms_orig, out.runtime_ms_candidate
        if out.runtime_ms_orig and out.runtime_ms_candidate:
            res.runtime_ratio = out.runtime_ms_candidate / max(out.runtime_ms_orig, 1e-9)
        res.functional_equivalence = out.passed or (out.tests_passed == out.tests_total and out.tests_total > 0)
        if not out.passed:
            res.failure_category, res.failure_detail = out.failure_category, out.failure_detail
        return out

    # -- Blue ----------------------------------------------------------------
    def verify_obfuscation(self, req: VerifyObfuscationRequest) -> VerifyObfuscationResponse:
        t0 = time.perf_counter()
        task, sub = req.task, req.submission
        res, comp = self._prepare(task, sub.c_code, sub.abi_header, "blue", "obfuscation", sub.compiler_flags)
        try:
            if comp is not None:
                res.orig_metrics = self._orig_metrics(task)
                res.candidate_metrics = self.toolchain.static_metrics(sub.c_code, comp.so_path)
                res.disassembly = self.toolchain.disassemble(comp.so_path)
                o, c = res.orig_metrics, res.candidate_metrics
                res.size_ratio = c.text_bytes / max(1, o.text_bytes)
                res.insn_ratio = c.instruction_count / max(1, o.instruction_count)
                out = self._functional(res, task, comp, sub.c_code, sub.compiler_flags, req.enable_sanitizers,
                                       req.timeout_sec, True)
                if out.passed:
                    self._blue_budget(res, sub)
        except (cc.ToolError, ValueError, AssertionError) as e:
            res.failure_category, res.failure_detail, res.passed = "internal_error", str(e)[:400], False
        finally:
            if comp is not None:
                comp.cleanup()
        res.wall_time_ms = (time.perf_counter() - t0) * 1000
        return VerifyObfuscationResponse(verification=res, reward=blue_solo_reward(res, sub.plugin_params))

    @staticmethod
    def _blue_budget(res: VerificationResult, sub: ObfuscationSubmission) -> None:
        o, c = res.orig_metrics, res.candidate_metrics
        assert o and c and res.size_ratio is not None
        if c.sha256 == o.sha256 or res.size_ratio < sub.min_obf_expansion_ratio:
            res.failure_category = "collapse_detected"
            res.failure_detail = (f"obfuscation collapsed under -O2: .text {c.text_bytes}B vs original {o.text_bytes}B "
                                  f"(ratio {res.size_ratio:.2f} < required {sub.min_obf_expansion_ratio})")
        elif res.size_ratio > sub.max_size_ratio:
            res.failure_category = "budget_exceeded"
            res.failure_detail = f".text size ratio {res.size_ratio:.2f} > budget {sub.max_size_ratio}"
        elif res.runtime_ratio is not None and res.runtime_ratio > sub.max_runtime_ratio:
            res.failure_category = "budget_exceeded"
            res.failure_detail = f"runtime ratio {res.runtime_ratio:.2f} > budget {sub.max_runtime_ratio}"
        else:
            res.passed, res.failure_category, res.failure_detail = True, "none", ""

    # -- Red -----------------------------------------------------------------
    def verify_deobfuscation(self, req: VerifyDeobfuscationRequest) -> VerifyDeobfuscationResponse:
        t0 = time.perf_counter()
        task, sub = req.task, req.submission
        res, comp = self._prepare(task, sub.c_code, None, "red", "deobfuscation", [])
        obf = sub.obfuscated_metrics or (req.blue_verification.candidate_metrics if req.blue_verification else None)
        res.obf_baseline_metrics = obf
        try:
            if comp is not None:
                res.orig_metrics = self._orig_metrics(task)
                res.candidate_metrics = self.toolchain.static_metrics(sub.c_code, comp.so_path)
                res.disassembly = self.toolchain.disassemble(comp.so_path)
                o, c = res.orig_metrics, res.candidate_metrics
                res.size_ratio = c.text_bytes / max(1, o.text_bytes)
                res.insn_ratio = c.instruction_count / max(1, o.instruction_count)
                out = self._functional(res, task, comp, sub.c_code, [], req.enable_sanitizers, req.timeout_sec, False)
                if out.passed:
                    ref = obf.text_bytes if obf else None
                    if ref:
                        res.compression_ratio = ref / max(1, c.text_bytes)
                    if obf and res.compression_ratio is not None and obf.text_bytes > o.text_bytes * 1.1 \
                            and res.compression_ratio < MIN_COMPRESSION_RATIO:
                        res.failure_category = "budget_exceeded"
                        res.failure_detail = (f"insufficient deobfuscation: .text {c.text_bytes}B vs obfuscated {obf.text_bytes}B "
                                              f"(compression {res.compression_ratio:.2f}x < {MIN_COMPRESSION_RATIO}x)")
                    else:
                        res.passed, res.failure_category, res.failure_detail = True, "none", ""
        except (cc.ToolError, ValueError, AssertionError) as e:
            res.failure_category, res.failure_detail, res.passed = "internal_error", str(e)[:400], False
        finally:
            if comp is not None:
                comp.cleanup()
        res.wall_time_ms = (time.perf_counter() - t0) * 1000
        red = red_solo_reward(res, sub.plugin_params)
        blue_reward = None
        if req.blue_verification is not None:
            blue_reward, coupled_red = couple_episode(req.blue_verification, res, sub.plugin_params)
            if coupled_red is not None:
                red = coupled_red
        return VerifyDeobfuscationResponse(verification=res, red_reward=red, blue_reward=blue_reward)

    def score_episode(self, req: ScoreEpisodeRequest) -> ScoreEpisodeResponse:
        blue, red = couple_episode(req.blue_verification, req.red_verification)
        if red is None and req.red_verification is not None:
            red = red_solo_reward(req.red_verification)
        return ScoreEpisodeResponse(blue_reward=blue, red_reward=red)


_VERIFIER: Verifier | None = None


def get_verifier() -> Verifier:
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = Verifier()
    return _VERIFIER


__all__ = [
    "Verifier", "get_verifier", "static_anticheat", "blue_solo_reward", "red_solo_reward", "couple_episode",
    "MIN_COMPRESSION_RATIO",
]
