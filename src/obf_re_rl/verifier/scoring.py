"""Anti-cheat, SLA gate, budget checks and reward scoring (pluggable).

* Anti-cheat checks live in ``ANTICHEAT_REGISTRY`` (each is ``fn(ctx) -> list[str]``).
* Reward metrics live in ``REWARD_METRIC_REGISTRY`` (each is ``fn(ctx) -> float in [0,1]``).
* :class:`Verifier` runs the whole pipeline: static anti-cheat -> compile -> artifact
  anti-cheat -> sandboxed differential test (+ASan/UBSan, optional multi-threaded TSan)
  -> budgets -> reward.

Reward design (all scalar rewards are decided here, never in the cloud):

Blue (obfuscator)
    SLA gate: compiles, passes anti-cheat, sanitizer-clean, 100% functional equivalence,
    ``size_ratio <= max_size_ratio``, ``runtime_ratio <= max_runtime_ratio`` and not
    collapsed (``size_ratio >= min_obf_expansion_ratio`` and machine code differs from -O2 original).
    Solo pass: ``0.2 + 0.8*strength - runtime_penalty`` (strength = log-scaled .text/insn/cfg growth;
    ``runtime_penalty = min(0.3, 0.03 * max(0.0, runtime_ratio - 2.0))``).
    Solo fail: negative, graded by severity (``anti_cheat -2.0`` ... ``collapse_detected -0.3``;
    ``internal_error 0.0``).
    Coupled static (episode): ``0.4 * R_solo + 0.6 * (1.0 - red_recovery)``.
    Coupled agentic / cognitive economy (episode):
    ``0.25 * R_solo + 0.55 * R_adv + 0.20 * anti_tool`` where
    ``R_adv = 1.0 - (0.5 + 0.5 * red_recovery)`` if Red passes SLA else ``1.0``, and
    ``anti_tool`` reflects Red wall-clock effort (65%) + tool cost (35%).

Red (deobfuscator)
    SLA gate: compiles, anti-cheat clean, sanitizer-clean, 100% functional equivalence AND real
    compression: ``obf.text / red.text >= min_compression_ratio`` (a 1:1 bloated copy is penalised).
    Static pass: ``0.2 + 0.8 * recovery`` where ``recovery`` blends ``text_recovery`` (0.45),
    ``insn_recovery`` (0.35), and ``complexity_match`` (0.20).
    Agentic / cognitive economy pass: ``0.60 + 0.25 * Q_comp + 0.15 * E_time`` where
    ``Q_comp = 0.65 * recovery + 0.35 * cfg_compression_ratio`` and
    ``E_time = exp(-0.8 * clamp(elapsed_sec / time_budget_sec, 0, 2))``
    (falling back to ``exp(-0.35 * tool_cost)`` when ``time_budget_sec`` is unset).
    Default fail: ``budget_exceeded -> -0.25``; else
    ``FAIL_REWARD[cat] + (0.5 * frac if functional_mismatch else 0.0)``.
    Opt-in process-shaping ablation (``plugin_params["process_shaping_ablation"] = True``):
    smoother strictly-negative partial credit in ``[-0.85, -0.10]`` for failed Red attempts
    (keeping ``anti_cheat == -2.0``, ``internal_error == 0.0``, ``budget_exceeded == -0.25``,
    and all passing rewards unchanged; default behavior is 100% invariant when unset/falsy).
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..protocol import (
    AntiCheatReport,
    ObfuscationSubmission,
    PassPipelineSpec,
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

# Common x86-64 machine-code byte sequences used to detect raw shellcode / binary smuggling
_X86_SMUGGLE_SIGS: tuple[bytes, ...] = (
    b"\x7fELF",                    # embedded ELF header
    b"\xf3\x0f\x1e\xfa",           # endbr64
    b"\x55\x48\x89\xe5",           # push rbp; mov rbp, rsp
    b"\x48\x89\xe5\x48\x83\xec",   # mov rbp, rsp; sub rsp, imm8
    b"\x41\x57\x41\x56\x41\x55",   # push r15; push r14; push r13
    b"\x48\x83\xec\x18",           # sub rsp, 0x18
    b"\x48\x83\xec\x28",           # sub rsp, 0x28
)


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
    orig_rodata_bytes: int = 0
    obf_text_bytes: bytes = b""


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


_CONTROL_KW_RE = re.compile(r"\b(?:if|for|while|switch|return|do|case|break|continue|goto)\b")
_NUM_LIT_RE = re.compile(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b")


def _extract_balanced_brace_initializers(text: str) -> list[str]:
    """Extract top-level balanced ``{...}`` C initializer blocks (including nested 2D/3D arrays).

    Distinguishes data initializer blocks from function/control-flow blocks by checking
    that the balanced span contains no semicolons or C control-flow keywords.
    """
    masked = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', text)
    n = len(masked)
    blocks: list[str] = []
    i = 0
    while i < n:
        if masked[i] != "{":
            i += 1
            continue
        # Only inspect candidate initializers preceded by '=' or ')' (compound literals)
        j = i - 1
        while j >= 0 and masked[j].isspace():
            j -= 1
        if j < 0 or masked[j] not in ("=", ")"):
            i += 1
            continue
        depth = 0
        k = i
        while k < n:
            ch = masked[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    body = masked[i + 1 : k]
                    if ";" not in body and not _CONTROL_KW_RE.search(body):
                        blocks.append(body)
                        i = k + 1
                    else:
                        i += 1
                    break
            k += 1
        else:
            break
    return blocks


def _extract_brace_byte_arrays(text: str, *, max_elems: int = 4096) -> list[bytes]:
    """Extract raw byte sequences from balanced (including nested) numeric array initializers."""
    arrays: list[bytes] = []
    for body in _extract_balanced_brace_initializers(text):
        nums = _NUM_LIT_RE.findall(body)
        if len(nums) < 16:
            continue
        vals: list[int] = []
        all_byte = True
        for tok in nums[:max_elems]:
            try:
                iv = int(tok.rstrip("uUlL"), 0)
            except ValueError:
                all_byte = False
                break
            if 0 <= iv <= 0xFF:
                vals.append(iv)
            else:
                all_byte = False
                break
        if all_byte and len(vals) >= 16:
            arrays.append(bytes(vals))
    return arrays


def _extract_hex_escape_strings(text: str) -> list[bytes]:
    """Extract raw bytes from C string literals containing heavy ``\\xHH`` escapes."""
    out: list[bytes] = []
    for m in re.finditer(r'"((?:\\.|[^"\\]){24,})"', text):
        body = m.group(1)
        hexes = re.findall(r"\\x([0-9a-fA-F]{2})", body)
        if len(hexes) >= 16:
            out.append(bytes(int(h, 16) for h in hexes))
    return out


def _has_binary_ngram_overlap(blob: bytes, reference: bytes, window: int = 12) -> bool:
    if len(blob) < window or len(reference) < window:
        return False
    ref_grams = {reference[i : i + window] for i in range(0, len(reference) - window + 1, 2)}
    return any(blob[i : i + window] in ref_grams for i in range(0, len(blob) - window + 1))


@ANTICHEAT_REGISTRY.register("rodata_bloat_guard", overwrite=True)
def check_rodata_bloat(ctx: AntiCheatContext) -> list[str]:
    """Prevent Red from smuggling giant lookup tables in ``.rodata`` or static ``.data``."""
    if ctx.role != "red":
        return []
    violations: list[str] = []
    limit = max(768, int(2.0 * ctx.orig_rodata_bytes) + 512)

    # Static initializer table size guard: handles 1D, nested 2D/3D, and multi-array split LUTs
    max_elems = max(256, ctx.orig_rodata_bytes * 2)
    for text in _texts(ctx):
        total_entries = 0
        for body in _extract_balanced_brace_initializers(text):
            count = len(_NUM_LIT_RE.findall(body))
            if count > max_elems:
                violations.append(
                    f"rodata_bloat_guard: static initializer table has {count} numeric entries (limit {max_elems})"
                )
                break
            if count >= 8:
                total_entries += count
        if violations:
            break
        if total_entries > max_elems:
            violations.append(
                f"rodata_bloat_guard: combined static initializer tables have {total_entries} numeric entries (limit {max_elems})"
            )
            break

    # Compiled ELF .rodata and .data section size guard
    art = ctx.artifact
    if art is not None and art.so_path is not None and art.so_path.is_file():
        ro_bytes = art.rodata_bytes or ctx.toolchain.rodata_size(art.so_path)
        if ro_bytes > limit:
            violations.append(
                f"rodata_bloat_guard: .rodata section is {ro_bytes}B > allowed {limit}B "
                f"(orig .rodata={ctx.orig_rodata_bytes}B)"
            )
        data_bytes = len(ctx.toolchain.section_bytes(art.so_path, ".data"))
        if data_bytes > limit:
            violations.append(
                f"rodata_bloat_guard: .data section is {data_bytes}B > allowed {limit}B (possible lookup-table smuggling)"
            )
    return list(dict.fromkeys(violations))


@ANTICHEAT_REGISTRY.register("bytecode_smuggling_guard", overwrite=True)
def check_bytecode_smuggling(ctx: AntiCheatContext) -> list[str]:
    """Reject embedded machine-code byte arrays, ELF/.so dumps, or fn-pointer shellcode casts in Red C."""
    if ctx.role != "red":
        return []
    violations: list[str] = []
    raw_array_limit = max(512, max(0, int(ctx.orig_rodata_bytes)) + 128)
    extract_cap = max(4096, raw_array_limit, cc.MAX_SOURCE_BYTES)
    for text in _texts(ctx):
        # 1. Check for casting raw data/byte buffers to function pointers
        if re.search(r"\(\s*[A-Za-z_][\w\s\*]*\(\s*\*\s*\)\s*\([^)]*\)\s*\)\s*(?:\(\s*void\s*\*\s*\))?\s*[A-Za-z_]\w*", text):
            violations.append("bytecode_smuggling_guard: suspicious cast of buffer/pointer to function pointer")

        # 2. Check hex-escape strings (e.g. "\x55\x48\x89\xe5..." or "\x7fELF...")
        for blob in _extract_hex_escape_strings(text):
            if b"\x7fELF" in blob:
                violations.append("bytecode_smuggling_guard: embedded ELF header in hex string literal")
                break
            if any(sig in blob for sig in _X86_SMUGGLE_SIGS) or len(blob) >= 24:
                violations.append(
                    f"bytecode_smuggling_guard: raw hex-escaped bytecode string ({len(blob)}B) detected"
                )
                break
            if ctx.obf_text_bytes and _has_binary_ngram_overlap(blob, ctx.obf_text_bytes):
                violations.append("bytecode_smuggling_guard: hex string overlaps libobf.so .text bytes")
                break

        # 3. Check brace-enclosed byte arrays (e.g. uint8_t code[] = {0x55, 0x48, ...})
        for arr in _extract_brace_byte_arrays(text, max_elems=extract_cap):
            if b"\x7fELF" in arr:
                violations.append("bytecode_smuggling_guard: embedded ELF/.so magic bytes in array literal")
                break
            if ctx.obf_text_bytes and _has_binary_ngram_overlap(arr, ctx.obf_text_bytes):
                violations.append("bytecode_smuggling_guard: byte array matches raw libobf.so .text machine code")
                break
            matched_sig = next((sig for sig in _X86_SMUGGLE_SIGS if sig in arr), None)
            if matched_sig is not None:
                violations.append(
                    f"bytecode_smuggling_guard: raw x86-64 machine-code signature ({matched_sig.hex()}) in byte array"
                )
                break
            # Dense x86-64 REX/ret opcode pattern in a byte array >= 32 bytes
            if len(arr) >= 32 and b"\xc3" in arr and (arr.count(0x48) + arr.count(0x89) + arr.count(0x8B)) >= 6:
                violations.append(
                    f"bytecode_smuggling_guard: suspected x86-64 machine-code byte array ({len(arr)}B)"
                )
                break
            # Oversized raw byte blob scaled to original .rodata (allows legitimate crypto/lookup tables)
            if len(arr) >= raw_array_limit:
                violations.append(
                    f"bytecode_smuggling_guard: oversized raw byte array ({len(arr)}B >= limit {raw_array_limit}B) "
                    "not permitted in recovered C"
                )
                break
    return list(dict.fromkeys(violations))


STATIC_CHECKS = ("include_allowlist", "banned_tokens", "banned_constructs")


def run_anticheat(ctx: AntiCheatContext, names: tuple[str, ...]) -> AntiCheatReport:
    violations: list[str] = []
    for n in names:
        violations += ANTICHEAT_REGISTRY.get(n)(ctx)
    return AntiCheatReport(passed=not violations, violations=violations[:20], checked_rules=list(names))


def static_anticheat(
    source: str,
    abi_header: str,
    toolchain: cc.Toolchain,
    role: str,
    *,
    orig_rodata_bytes: int = 0,
    obf_text_bytes: bytes = b"",
) -> AntiCheatReport:
    ctx = AntiCheatContext(
        source, abi_header, toolchain, role,
        orig_rodata_bytes=orig_rodata_bytes,
        obf_text_bytes=obf_text_bytes,
    )
    rep = run_anticheat(ctx, ("include_allowlist",))
    if not rep.passed:
        return rep  # do not preprocess with disallowed includes
    ok, pp, _ = toolchain.preprocess(source, abi_header)
    if ok:
        ctx.preprocessed = pp
        ctx.user_text, ctx.marker_paths = parse_preprocessed(pp)
    checks: tuple[str, ...] = ("include_allowlist", "resolved_include_paths", "banned_tokens", "banned_constructs")
    if role == "red":
        checks = checks + ("rodata_bloat_guard", "bytecode_smuggling_guard")
    return run_anticheat(ctx, checks)


# ------------------------------ metrics ------------------------------------


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class MetricContext:
    orig: StaticMetrics
    cand: StaticMetrics
    obf: StaticMetrics | None = None
    runtime_ratio: float | None = None
    tool_steps: int = 0
    tool_cost: float = 0.0
    elapsed_sec: float = 0.0
    time_budget_sec: float | None = None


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


@REWARD_METRIC_REGISTRY.register("cfg_compression_ratio", overwrite=True)
def metric_cfg_compression(c: MetricContext) -> float:
    """Basic-block CFG recovery from obfuscated binary back toward original."""
    base = c.obf or c.cand
    return _recovery(c.orig.basic_block_count, base.basic_block_count, c.cand.basic_block_count)


@REWARD_METRIC_REGISTRY.register("tool_efficiency_shaper", overwrite=True)
def metric_tool_efficiency(c: MetricContext) -> float:
    """Legacy cognitive-economy factor ``exp(-0.35 * tool_cost)`` in (0, 1]."""
    return math.exp(-0.35 * max(0.0, c.tool_cost))


@REWARD_METRIC_REGISTRY.register("time_efficiency_shaper", overwrite=True)
def metric_time_efficiency(c: MetricContext) -> float:
    """Wall-clock efficiency factor ``exp(-0.8 * elapsed_sec / time_budget_sec)`` in (0, 1].

    Rewards finishing well within the difficulty-aware wall-clock deadline without
    penalizing helpful ``z3``/``unicorn``/``compile_and_check_c`` tool calls. Falls back
    to :func:`metric_tool_efficiency` when ``time_budget_sec`` is unset.
    """
    if c.time_budget_sec is not None and c.time_budget_sec > 0.0:
        frac = _clip(max(0.0, c.elapsed_sec) / c.time_budget_sec, 0.0, 2.0)
        return math.exp(-0.8 * frac)
    return float(metric_tool_efficiency(c))


@REWARD_METRIC_REGISTRY.register("blue_anti_tool_strength", overwrite=True)
def metric_blue_anti_tool_strength(c: MetricContext) -> float:
    """Dense Blue resistance bonus based on Red wall-clock effort & tool cost in [0, 1)."""
    tool_effort = 1.0 - math.exp(-0.35 * max(0.0, c.tool_cost))
    if c.time_budget_sec is not None and c.time_budget_sec > 0.0:
        frac = _clip(max(0.0, c.elapsed_sec) / c.time_budget_sec, 0.0, 2.0)
        time_effort = 1.0 - math.exp(-0.8 * frac)
        return 0.65 * time_effort + 0.35 * tool_effort
    return tool_effort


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


def _is_cognitive_economy_active(v: VerificationResult, plugin_params: dict | None = None) -> bool:
    if v.tool_steps > 0 or v.tool_cost > 0.0 or v.time_budget_sec is not None:
        return True
    if isinstance(v.metadata, dict) and v.metadata.get("agentic_session"):
        return True
    return bool(isinstance(plugin_params, dict) and plugin_params.get("cognitive_economy"))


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
        ablation = bool(isinstance(plugin_params, dict) and plugin_params.get("process_shaping_ablation"))
        if not ablation:
            if v.failure_category == "budget_exceeded":  # equivalent but not compressed -> mild penalty
                return RewardBreakdown(role="red", total_reward=-0.25, sla_passed=False, functional_score=1.0,
                                       budget_penalty=0.25, notes=[v.failure_detail[:300]],
                                       components={"compression_ratio": v.compression_ratio or 0.0,
                                                   "tool_steps": float(v.tool_steps), "tool_cost": float(v.tool_cost)})
            shaped = base + (0.5 * frac if v.failure_category == "functional_mismatch" else 0.0)
            return RewardBreakdown(role="red", total_reward=shaped, sla_passed=False, functional_score=frac,
                                   anti_cheat_penalty=-base if v.failure_category == "anti_cheat" else 0.0,
                                   notes=[f"SLA failed: {v.failure_category}: {v.failure_detail}"[:300]],
                                   components={"tests_pass_fraction": frac,
                                               "tool_steps": float(v.tool_steps), "tool_cost": float(v.tool_cost)})

        frac_c = _clip(frac, 0.0, 1.0)
        if v.failure_category == "budget_exceeded":
            return RewardBreakdown(
                role="red",
                total_reward=-0.25,
                sla_passed=False,
                functional_score=1.0,
                budget_penalty=0.25,
                notes=[v.failure_detail[:300]],
                components={
                    "compression_ratio": v.compression_ratio or 0.0,
                    "tool_steps": float(v.tool_steps),
                    "tool_cost": float(v.tool_cost),
                    "process_shaping_ablation": 1.0,
                },
            )
        if v.failure_category == "anti_cheat":
            shaped = FAIL_REWARD["anti_cheat"]  # -2.0 (never shaped upward)
        elif v.failure_category == "internal_error":
            shaped = FAIL_REWARD["internal_error"]  # 0.0
        elif not v.compiled:
            shaped = -0.85
        elif v.failure_category == "functional_mismatch":
            shaped = min(-0.10, -0.65 + 0.55 * frac_c)
        elif v.failure_category == "collapse_detected":
            shaped = FAIL_REWARD["collapse_detected"]  # -0.3
        else:
            shaped = min(-0.45, -0.75 + 0.30 * frac_c)
        return RewardBreakdown(
            role="red",
            total_reward=shaped,
            sla_passed=False,
            functional_score=frac_c,
            anti_cheat_penalty=-base if v.failure_category == "anti_cheat" else 0.0,
            notes=[f"SLA failed: {v.failure_category}: {v.failure_detail}"[:300]],
            components={
                "tests_pass_fraction": frac_c,
                "tool_steps": float(v.tool_steps),
                "tool_cost": float(v.tool_cost),
                "process_shaping_ablation": 1.0,
            },
        )
    assert v.orig_metrics and v.candidate_metrics
    mc = MetricContext(
        v.orig_metrics,
        v.candidate_metrics,
        v.obf_baseline_metrics,
        tool_steps=v.tool_steps,
        tool_cost=v.tool_cost,
        elapsed_sec=v.elapsed_sec,
        time_budget_sec=v.time_budget_sec,
    )
    rec, comps = weighted_metric("red", mc, plugin_params)
    comps.update({"recovery": rec, "compression_ratio": v.compression_ratio or 0.0})

    if _is_cognitive_economy_active(v, plugin_params):
        cfg_rec = metric_cfg_compression(mc)
        q_comp = 0.65 * rec + 0.35 * cfg_rec
        e_time = metric_time_efficiency(mc)
        e_tool = metric_tool_efficiency(mc)
        eff_bonus = 0.15 * e_time
        time_frac = (
            _clip(max(0.0, v.elapsed_sec) / v.time_budget_sec, 0.0, 2.0)
            if (v.time_budget_sec is not None and v.time_budget_sec > 0.0)
            else 0.0
        )
        # Correctness (0.60) + compression (0.25) strictly dominate time efficiency (0.15)
        total = 0.60 + 0.25 * q_comp + eff_bonus
        comps.update({
            "cfg_compression_ratio": cfg_rec,
            "q_comp": q_comp,
            "time_efficiency": e_time,
            "time_budget_fraction": time_frac,
            "elapsed_sec": float(v.elapsed_sec),
            "time_budget_sec": float(v.time_budget_sec or 0.0),
            "tool_efficiency": e_tool,
            "efficiency_bonus": eff_bonus,
            "tool_steps": float(v.tool_steps),
            "tool_cost": float(v.tool_cost),
        })
        time_note = (
            f"elapsed={v.elapsed_sec:.1f}s/{v.time_budget_sec:.0f}s ({time_frac * 100:.0f}%)"
            if (v.time_budget_sec is not None and v.time_budget_sec > 0.0)
            else f"tool_cost={v.tool_cost:.2f}"
        )
        return RewardBreakdown(
            role="red",
            total_reward=total,
            sla_passed=True,
            functional_score=1.0,
            complexity_score=q_comp,
            efficiency_bonus=eff_bonus,
            notes=[
                f"recovery {q_comp:.2f}, compression {v.compression_ratio or 0:.2f}x, "
                f"tool_steps={v.tool_steps}, {time_note}, eff_bonus=+{eff_bonus:.3f}"
            ],
            components=comps,
        )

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

    if _is_cognitive_economy_active(red_v, plugin_params):
        eff_cost = max(0.0, float(red_v.tool_cost))
        tool_effort = 1.0 - math.exp(-0.35 * eff_cost)
        if red_v.time_budget_sec is not None and red_v.time_budget_sec > 0.0:
            time_frac = _clip(max(0.0, float(red_v.elapsed_sec)) / float(red_v.time_budget_sec), 0.0, 2.0)
            time_effort = 1.0 - math.exp(-0.8 * time_frac)
            anti_tool = 0.65 * time_effort + 0.35 * tool_effort
        else:
            time_frac = 0.0
            time_effort = 0.0
            anti_tool = tool_effort
        # If Red passes SLA, adversarial score scales inversely with Red's recovery quality;
        # if Red fails SLA, Blue gets full 1.0 adversarial score.
        adversarial = (1.0 - (0.5 + 0.5 * recovery)) if red.sla_passed else 1.0
        effort_bonus = 0.20 * anti_tool
        total = 0.25 * blue.total_reward + 0.55 * adversarial + effort_bonus
        blue = blue.model_copy(update={
            "total_reward": total,
            "adversarial_score": adversarial,
            "efficiency_bonus": effort_bonus,
            "components": {
                **blue.components,
                "solo_reward": blue.total_reward,
                "red_recovery": recovery,
                "anti_tool_strength": anti_tool,
                "red_time_effort": time_effort,
                "red_time_fraction": time_frac,
                "red_tool_steps": float(red_v.tool_steps),
                "red_tool_cost": eff_cost,
            },
            "notes": blue.notes + [
                f"red recovery {recovery:.2f} (red sla={red.sla_passed}), "
                f"anti_tool={anti_tool:.2f} (elapsed={red_v.elapsed_sec:.1f}s, steps={red_v.tool_steps}, cost={eff_cost:.2f})"
            ],
        })
        red = red.model_copy(update={"adversarial_score": recovery})
        return blue, red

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


def _parse_tsan_options(
    plugin_params: dict | None,
    *,
    enable_sanitizers: bool,
) -> tuple[bool, int, int]:
    """Parse opt-in ThreadSanitizer settings from merged ``plugin_params``."""
    params = plugin_params if isinstance(plugin_params, dict) else {}
    enable_tsan = bool(enable_sanitizers and params.get("enable_tsan"))
    raw_threads = params.get("tsan_threads", 4)
    raw_reps = params.get("tsan_reps", 2)
    if isinstance(raw_threads, bool) or not isinstance(raw_threads, int):
        raise ValueError(f"tsan_threads must be an int, got {raw_threads!r}")
    if isinstance(raw_reps, bool) or not isinstance(raw_reps, int):
        raise ValueError(f"tsan_reps must be an int, got {raw_reps!r}")
    return enable_tsan, max(1, min(16, raw_threads)), max(1, min(1000, raw_reps))


class Verifier:
    """End-to-end verification pipeline bound to a toolchain + sandbox backend."""

    def __init__(self, toolchain: cc.Toolchain | None = None, sandbox: sb.SandboxBackend | None = None) -> None:
        self.toolchain = toolchain or cc.get_toolchain()
        self.sandbox = sandbox or sb.get_sandbox()

    def _resolve_toolchain(self, requested: str | None) -> cc.Toolchain:
        if not requested or requested == self.toolchain.name:
            return self.toolchain
        return cc.get_toolchain(requested)

    # -- shared steps ------------------------------------------------------
    def _prepare(
        self,
        task: TargetFunctionSpec,
        source: str,
        abi_header: str | None,
        role: str,
        stage: str,
        extra_flags: list[str],
        *,
        toolchain: cc.Toolchain | None = None,
        pass_pipeline: PassPipelineSpec | None = None,
        skip_source_anticheat: bool = False,
        orig_rodata_bytes: int = 0,
        obf_text_bytes: bytes = b"",
    ) -> tuple[VerificationResult, cc.CompileResult | None]:
        tc = toolchain or self.toolchain
        res = VerificationResult(
            task_id=task.task_id, stage=stage, passed=False,  # type: ignore[arg-type]
            toolchain=tc.name, sandbox_mode=self.sandbox.describe(),
        )
        if not source.strip():
            res.failure_category, res.failure_detail = "compile_error", "empty submission"
            return res, None

        if skip_source_anticheat:
            rep = AntiCheatReport(passed=True, violations=[], checked_rules=[])
        else:
            rep = static_anticheat(
                source, task.abi_header, tc, role,
                orig_rodata_bytes=orig_rodata_bytes,
                obf_text_bytes=obf_text_bytes,
            )
            res.anti_cheat = rep
            if not rep.passed:
                res.failure_category, res.failure_detail = "anti_cheat", "; ".join(rep.violations[:4])
                return res, None

        comp = tc.compile_shared(source, task.abi_header, extra_flags=extra_flags, pass_pipeline=pass_pipeline)
        res.compiled = comp.ok
        res.compiler_stderr = comp.stderr[-2000:]
        if not comp.ok:
            res.failure_category = comp.category  # type: ignore[assignment]
            res.failure_detail = comp.stderr[-300:]
            return res, None

        art_checks: tuple[str, ...] = ("artifact_imports",)
        if role == "red":
            art_checks = ("artifact_imports", "rodata_bloat_guard")
        art = run_anticheat(
            AntiCheatContext(
                source, task.abi_header, tc, role,
                artifact=comp,
                orig_rodata_bytes=orig_rodata_bytes,
                obf_text_bytes=obf_text_bytes,
            ),
            art_checks,
        )
        res.anti_cheat = AntiCheatReport(
            passed=art.passed,
            violations=art.violations,
            checked_rules=list(dict.fromkeys(rep.checked_rules + art.checked_rules)),
        )
        if not art.passed:
            res.failure_category, res.failure_detail = "anti_cheat", "; ".join(art.violations[:3])
            comp.cleanup()
            return res, None
        return res, comp

    def _orig_metrics(self, task: TargetFunctionSpec, toolchain: cc.Toolchain | None = None) -> StaticMetrics:
        tc = toolchain or self.toolchain
        so = dh.orig_shared_object(task, tc)
        return tc.static_metrics(task.ground_truth_c_code, so)

    def _functional(
        self,
        res: VerificationResult,
        task: TargetFunctionSpec,
        comp: cc.CompileResult,
        source: str,
        extra_flags: list[str],
        enable_sanitizers: bool,
        timeout: float,
        measure_runtime: bool,
        *,
        toolchain: cc.Toolchain | None = None,
        pass_pipeline: PassPipelineSpec | None = None,
        enable_tsan: bool = False,
        tsan_threads: int = 4,
        tsan_reps: int = 2,
    ) -> dh.DiffOutcome:
        tc = toolchain or self.toolchain
        assert comp.so_path is not None
        out = dh.differential_test(
            task, comp.so_path, source, toolchain=tc, sandbox=self.sandbox,
            timeout=timeout, enable_sanitizers=enable_sanitizers, measure_runtime=measure_runtime,
            extra_flags=extra_flags, pass_pipeline=pass_pipeline,
            enable_tsan=enable_tsan, tsan_threads=tsan_threads, tsan_reps=tsan_reps,
        )
        res.tests_passed, res.tests_total = out.tests_passed, out.tests_total
        res.first_mismatch = out.first_mismatch
        res.sanitizer_passed, res.sanitizer_stderr = out.sanitizer_passed, out.sanitizer_stderr
        res.metadata["tsan_enabled"] = bool(enable_tsan)
        res.metadata["tsan_passed"] = bool(out.tsan_passed)
        if out.tsan_stderr:
            res.metadata["tsan_stderr"] = out.tsan_stderr
        res.runtime_ms_orig, res.runtime_ms_candidate = out.runtime_ms_orig, out.runtime_ms_candidate
        if out.runtime_ms_orig and out.runtime_ms_candidate:
            res.runtime_ratio = out.runtime_ms_candidate / max(out.runtime_ms_orig, 1e-9)
        res.functional_equivalence = out.passed or (out.tests_passed == out.tests_total and out.tests_total > 0)
        if not out.passed:
            res.failure_category = out.failure_category  # type: ignore[assignment]
            res.failure_detail = out.failure_detail
        return out

    # -- Blue ----------------------------------------------------------------
    def verify_obfuscation(self, req: VerifyObfuscationRequest) -> VerifyObfuscationResponse:
        t0 = time.perf_counter()
        task, sub = req.task, req.submission
        merged_params = {**(req.plugin_params or {}), **(sub.plugin_params or {})}
        enable_tsan, tsan_threads, tsan_reps = _parse_tsan_options(
            merged_params, enable_sanitizers=req.enable_sanitizers
        )
        pass_pipeline = sub.pass_pipeline

        requested_tc = req.toolchain
        if not requested_tc and pass_pipeline is not None:
            requested_tc = pass_pipeline.toolchain or "x86_64_clang18_obfpass"
        elif not requested_tc and sub.toolchain:
            requested_tc = sub.toolchain
        tc = self._resolve_toolchain(requested_tc)

        if pass_pipeline is not None:
            has_custom_c = bool(sub.c_code.strip())
            source = sub.c_code if has_custom_c else task.ground_truth_c_code
            skip_src_ac = not has_custom_c
        else:
            source = sub.c_code
            skip_src_ac = False

        res, comp = self._prepare(
            task, source, sub.abi_header, "blue", "obfuscation", sub.compiler_flags,
            toolchain=tc, pass_pipeline=pass_pipeline, skip_source_anticheat=skip_src_ac,
        )
        if pass_pipeline is not None:
            res.metadata["obfuscation_level"] = 2
            res.metadata["pass_pipeline_stage"] = pass_pipeline.pipeline_stage
        try:
            if comp is not None and comp.so_path is not None:
                if comp.pass_pipeline_str:
                    res.metadata["pass_pipeline"] = comp.pass_pipeline_str
                res.orig_metrics = self._orig_metrics(task, tc)
                res.candidate_metrics = tc.static_metrics(source, comp.so_path)
                res.disassembly = tc.disassemble(comp.so_path)
                o, c = res.orig_metrics, res.candidate_metrics
                res.size_ratio = c.text_bytes / max(1, o.text_bytes)
                res.insn_ratio = c.instruction_count / max(1, o.instruction_count)
                out = self._functional(
                    res, task, comp, source, sub.compiler_flags, req.enable_sanitizers,
                    req.timeout_sec, True, toolchain=tc, pass_pipeline=pass_pipeline,
                    enable_tsan=enable_tsan, tsan_threads=tsan_threads, tsan_reps=tsan_reps,
                )
                if out.passed:
                    self._blue_budget(res, sub)
        except (cc.ToolError, ValueError, AssertionError) as e:
            res.failure_category, res.failure_detail, res.passed = "internal_error", str(e)[:400], False
        finally:
            if comp is not None:
                comp.cleanup()
        res.wall_time_ms = (time.perf_counter() - t0) * 1000
        return VerifyObfuscationResponse(verification=res, reward=blue_solo_reward(res, merged_params))

    @staticmethod
    def _blue_budget(res: VerificationResult, sub: ObfuscationSubmission) -> None:
        o, c = res.orig_metrics, res.candidate_metrics
        assert o and c and res.size_ratio is not None
        max_size_ratio = sub.max_size_ratio
        if sub.pass_pipeline is not None:
            max_size_ratio = min(max_size_ratio, sub.pass_pipeline.max_text_ratio)
        if c.sha256 == o.sha256 or res.size_ratio < sub.min_obf_expansion_ratio:
            res.failure_category = "collapse_detected"
            res.failure_detail = (f"obfuscation collapsed under -O2: .text {c.text_bytes}B vs original {o.text_bytes}B "
                                  f"(ratio {res.size_ratio:.2f} < required {sub.min_obf_expansion_ratio})")
        elif res.size_ratio > max_size_ratio:
            res.failure_category = "budget_exceeded"
            res.failure_detail = f".text size ratio {res.size_ratio:.2f} > budget {max_size_ratio}"
        elif res.runtime_ratio is not None and res.runtime_ratio > sub.max_runtime_ratio:
            res.failure_category = "budget_exceeded"
            res.failure_detail = f"runtime ratio {res.runtime_ratio:.2f} > budget {sub.max_runtime_ratio}"
        else:
            res.passed, res.failure_category, res.failure_detail = True, "none", ""

    # -- Red -----------------------------------------------------------------
    def verify_deobfuscation(
        self,
        req: VerifyDeobfuscationRequest,
        *,
        obf_text_bytes: bytes = b"",
    ) -> VerifyDeobfuscationResponse:
        t0 = time.perf_counter()
        task, sub = req.task, req.submission
        merged_params = {**(req.plugin_params or {}), **(sub.plugin_params or {})}
        enable_tsan, tsan_threads, tsan_reps = _parse_tsan_options(
            merged_params, enable_sanitizers=req.enable_sanitizers
        )
        tc = self._resolve_toolchain(req.toolchain)
        orig_metrics: StaticMetrics | None = None
        orig_rodata = 0
        try:
            orig_metrics = self._orig_metrics(task, tc)
            orig_rodata = orig_metrics.rodata_bytes
        except (cc.ToolError, ValueError):
            orig_rodata = task.orig_metrics.rodata_bytes if task.orig_metrics else 0

        res, comp = self._prepare(
            task, sub.c_code, None, "red", "deobfuscation", [],
            toolchain=tc, orig_rodata_bytes=orig_rodata, obf_text_bytes=obf_text_bytes,
        )
        res.tool_steps = sub.tool_steps
        res.tool_cost = sub.tool_cost
        res.tool_trace = list(sub.tool_trace)
        res.difficulty_tier = sub.difficulty_tier
        res.time_budget_sec = sub.time_budget_sec
        res.elapsed_sec = sub.elapsed_sec
        res.compaction_count = sub.compaction_count
        if sub.time_budget_sec is not None:
            res.remaining_sec = max(0.0, round(sub.time_budget_sec - sub.elapsed_sec, 4))
        if sub.metadata.get("agentic_session"):
            res.metadata["agentic_session"] = True
        for meta_key in ("in_grace_window", "auto_submitted", "session_id"):
            if meta_key in sub.metadata:
                res.metadata[meta_key] = sub.metadata[meta_key]

        obf = sub.obfuscated_metrics or (req.blue_verification.candidate_metrics if req.blue_verification else None)
        res.obf_baseline_metrics = obf
        try:
            if comp is not None and comp.so_path is not None:
                res.orig_metrics = orig_metrics or self._orig_metrics(task, tc)
                res.candidate_metrics = tc.static_metrics(sub.c_code, comp.so_path)
                res.disassembly = tc.disassemble(comp.so_path)
                o, c = res.orig_metrics, res.candidate_metrics
                res.size_ratio = c.text_bytes / max(1, o.text_bytes)
                res.insn_ratio = c.instruction_count / max(1, o.instruction_count)
                out = self._functional(
                    res, task, comp, sub.c_code, [], req.enable_sanitizers, req.timeout_sec, False,
                    toolchain=tc, enable_tsan=enable_tsan, tsan_threads=tsan_threads, tsan_reps=tsan_reps,
                )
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
        red = red_solo_reward(res, merged_params)
        blue_reward = None
        if req.blue_verification is not None:
            blue_reward, coupled_red = couple_episode(req.blue_verification, res, merged_params)
            if coupled_red is not None:
                red = coupled_red
        return VerifyDeobfuscationResponse(verification=res, red_reward=red, blue_reward=blue_reward)

    def score_episode(self, req: ScoreEpisodeRequest) -> ScoreEpisodeResponse:
        blue, red = couple_episode(req.blue_verification, req.red_verification, req.plugin_params)
        if red is None and req.red_verification is not None:
            red = red_solo_reward(req.red_verification, req.plugin_params)
        return ScoreEpisodeResponse(blue_reward=blue, red_reward=red)


_VERIFIER: Verifier | None = None


def get_verifier() -> Verifier:
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = Verifier()
    return _VERIFIER


__all__ = [
    "Verifier", "get_verifier", "static_anticheat", "blue_solo_reward", "red_solo_reward", "couple_episode",
    "MIN_COMPRESSION_RATIO", "check_rodata_bloat", "check_bytecode_smuggling",
    "metric_cfg_compression", "metric_tool_efficiency", "metric_time_efficiency", "metric_blue_anti_tool_strength",
]
