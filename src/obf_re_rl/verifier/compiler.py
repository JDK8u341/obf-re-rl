"""Toolchain layer: clang -O2 -fPIC -shared, symbol stripping, Intel disassembly, metrics.

The default toolchain (``x86_64_clang``) is registered in
``obf_re_rl.registry.TOOLCHAIN_REGISTRY``. New architectures / compilers plug in
by subclassing :class:`Toolchain` and registering under a new name.
"""

from __future__ import annotations

import hashlib
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..protocol import PassPipelineSpec, StaticMetrics
from ..registry import OBF_PASS_REGISTRY, TOOLCHAIN_REGISTRY
from . import llvm_passes

MAX_SOURCE_BYTES = 256 * 1024
DEFAULT_COMPILE_TIMEOUT = 30.0

# Extra flags a submission may request. Anything else is rejected (a Blue agent
# must not be able to switch optimisation off / change codegen to cheat the
# anti-collapse and budget checks).
ALLOWED_EXTRA_FLAGS = frozenset(
    {
        "-fwrapv",
        "-fno-strict-aliasing",
        "-fno-builtin",
        "-fno-inline",
        "-fno-unroll-loops",
        "-fno-vectorize",
        "-fno-slp-vectorize",
    }
)

# libc symbols a candidate shared object may import. Everything else (open,
# socket, execve, dlopen, system, syscall, ...) makes the artifact inadmissible.
ALLOWED_UNDEFINED_SYMBOLS = frozenset(
    {
        "memcpy", "memmove", "memset", "memcmp", "memchr", "strlen", "strcmp", "strncmp",
        "strchr", "strrchr", "strcpy", "strncpy", "strstr",
        "malloc", "calloc", "realloc", "free", "abs", "labs", "llabs",
        "tolower", "toupper", "isalpha", "isdigit", "isalnum", "isspace", "isxdigit",
        "isupper", "islower", "isprint",
        "__ctype_b_loc", "__ctype_tolower_loc", "__ctype_toupper_loc",
        "qsort", "bsearch",
        "__stack_chk_fail", "__assert_fail", "abort",
        "__memcpy_chk", "__memmove_chk", "__memset_chk", "__strcpy_chk", "__strncpy_chk",
        "__gmon_start__", "_ITM_deregisterTMCloneTable", "_ITM_registerTMCloneTable",
        "__cxa_finalize",
    }
)

SANITIZER_SYMBOL_PREFIXES = ("__asan_", "__ubsan_", "__sanitizer_", "__lsan_", "__msan_", "__tsan_", "__interceptor_")
FORBIDDEN_DYNAMIC_TAGS = ("INIT", "FINI", "INIT_ARRAY", "FINI_ARRAY", "PREINIT_ARRAY", "TEXTREL")


class ToolError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Tool discovery, cache, subprocess helpers
# ---------------------------------------------------------------------------


def find_tool(name: str, env: str | None = None) -> str:
    cand = os.environ.get(env or "") if env else None
    path = cand or shutil.which(name)
    if not path:
        raise ToolError(f"required tool not found: {name}")
    return path


def tool_version(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        return out.splitlines()[0].strip() if out else ""
    except Exception:  # noqa: BLE001
        return ""


def cache_dir() -> Path:
    d = os.environ.get("OBF_RE_RL_CACHE")
    p = Path(d) if d else Path(tempfile.gettempdir()) / f"obf_re_rl_cache_{os.getuid()}"
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p


def baked_cache_dir() -> Path | None:
    d = os.environ.get("OBF_RE_RL_BAKED_CACHE")
    return Path(d) if d and Path(d).is_dir() else None


def cache_lookup(key: str, name: str) -> Path | None:
    for base in (cache_dir(), baked_cache_dir()):
        if base is None:
            continue
        p = base / key[:2] / key / name
        if p.exists():
            return p
    return None


def cache_store(key: str, name: str, src: Path) -> Path:
    dest_dir = cache_dir() / key[:2] / key
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    tmp = dest.with_suffix(dest.suffix + f".tmp{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)
    return dest


def sha256_text(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()


def _limit_child(mem_mb: int, cpu_sec: int):
    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()

    return _apply


def run_tool(
    cmd: list[str], *, cwd: Path | None = None, timeout: float = DEFAULT_COMPILE_TIMEOUT,
    mem_mb: int = 3072, input_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C", "TMPDIR": str(cwd or tempfile.gettempdir())}
    if extra_env:
        env.update(extra_env)
    # ASan-built runtimes reserve huge virtual ranges, so only cap address space for plain tools.
    try:
        return subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, input=input_text,
            preexec_fn=_limit_child(mem_mb, int(timeout) + 5), errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        raise ToolError(f"timeout after {timeout}s: {' '.join(cmd[:3])}") from e


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class CompileResult:
    ok: bool
    so_path: Path | None = None
    stderr: str = ""
    category: str = "none"  # compile_error | link_error | symbol_missing | anti_cheat | internal_error
    build_dir: Path | None = None
    elapsed_ms: float = 0.0
    undefined_symbols: list[str] = field(default_factory=list)
    dynamic_tags: list[str] = field(default_factory=list)
    needed_libs: list[str] = field(default_factory=list)
    rodata_bytes: int = 0
    pass_pipeline_str: str = ""

    def cleanup(self) -> None:
        """Remove the build directory (always call once the .so is no longer needed)."""
        if self.build_dir is not None:
            shutil.rmtree(self.build_dir, ignore_errors=True)
            self.build_dir = None
            self.so_path = None


# ---------------------------------------------------------------------------
# Toolchain interface
# ---------------------------------------------------------------------------


class Toolchain(ABC):
    """Compile, strip, disassemble and measure shared objects for one target."""

    name = "abstract"
    target_arch = "x86_64"
    representation = "x86_64_intel_asm"

    @abstractmethod
    def compile_shared(
        self,
        source: str,
        abi_header: str,
        *,
        sanitize: bool = False,
        sanitizer: str | None = None,
        extra_flags: list[str] | None = None,
        workdir: Path | None = None,
        timeout: float = DEFAULT_COMPILE_TIMEOUT,
        pass_pipeline: PassPipelineSpec | None = None,
    ) -> CompileResult: ...

    @abstractmethod
    def preprocess(self, source: str, abi_header: str, timeout: float = 15.0) -> tuple[bool, str, str]:
        """Return (ok, preprocessed_text_with_linemarkers, stderr)."""

    def emit_llvm_ir(
        self,
        source: str,
        abi_header: str,
        *,
        extra_flags: list[str] | None = None,
        timeout: float = DEFAULT_COMPILE_TIMEOUT,
        pass_pipeline: PassPipelineSpec | None = None,
    ) -> tuple[bool, str, str]:
        """Emit post-``-O2`` textual LLVM IR (``.ll``); returns ``(ok, ir_text, stderr)``."""
        return False, "", "emit_llvm_ir not supported"

    @abstractmethod
    def disassemble(self, so_path: Path) -> str: ...

    @abstractmethod
    def static_metrics(self, source: str, so_path: Path) -> StaticMetrics: ...

    def rodata_size(self, so_path: Path) -> int:
        return 0

    def section_bytes(self, so_path: Path, section_name: str = ".text") -> bytes:
        return b""

    def version_info(self) -> dict[str, str]:
        return {}


# ---------------------------------------------------------------------------
# C source metrics
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    [A-Za-z_]\w*
  | 0[xX][0-9a-fA-F]+[uUlL]*
  | \d+\.?\d*(?:[eE][+-]?\d+)?[uUlLfF]*
  | '(?:\\.|[^'\\])*'
  | "(?:\\.|[^"\\])*"
  | <<=|>>=|\+\+|--|->|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=
  | [^\s\w]
    """,
    re.X,
)
_DECISION = {"if", "for", "while", "case", "&&", "||", "?"}


def _strip_c_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    while i < n:
        c, nx = src[i], src[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "*":
            j = src.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
        elif c == "/" and nx == "/":
            j = src.find("\n", i)
            i = n if j == -1 else j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def c_source_metrics(source: str) -> tuple[int, int, int]:
    """Return (non-blank code lines, token count, McCabe-style cyclomatic complexity)."""
    code = _strip_c_comments(source)
    lines = sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#include"))
    toks = [t for t in _TOKEN_RE.findall(code)]
    cyc = 1 + sum(1 for t in toks if t in _DECISION)
    return lines, len(toks), cyc


# ---------------------------------------------------------------------------
# Disassembly cleaning
# ---------------------------------------------------------------------------

_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\t(.*?)\s*$")
_BRANCH_RE = re.compile(r"^(?P<mn>j\w+|call|loop\w*)\s+(?P<addr>[0-9a-f]+)(?:\s+<(?P<sym>[^>]*)>)?$")
_PAD_RE = re.compile(r"^(nop\b.*|xchg\s+ax,\s*ax|data16\b.*|cs nop\b.*|int3|fs nop.*|ds nop.*)$")


def clean_disassembly(raw: str) -> tuple[str, int, int]:
    """Convert raw ``objdump -d -M intel`` text to labelled assembly.

    Returns (text, instruction_count, basic_block_count).
    """
    insns: list[tuple[int, str]] = []
    for line in raw.splitlines():
        m = _INSN_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        text = re.sub(r"\s+#.*$", "", m.group(2)).strip()  # drop objdump's '# addr <sym>' comments
        if not text or _PAD_RE.match(text):
            continue
        insns.append((addr, text))
    addrs = {a for a, _ in insns}
    jump_targets: dict[int, str] = {}
    call_targets: dict[int, str] = {}
    for _, text in insns:
        m = _BRANCH_RE.match(text)
        if not m or int(m.group("addr"), 16) not in addrs:
            continue
        t = int(m.group("addr"), 16)
        (call_targets if m.group("mn") == "call" else jump_targets).setdefault(t, "")
    first = insns[0][0] if insns else 0
    for i, t in enumerate(sorted(call_targets), 1):
        if t != first:
            call_targets[t] = f"sub_{i}"
    for i, t in enumerate(sorted(jump_targets), 1):
        jump_targets[t] = f".L{i}"
    out: list[str] = []
    leaders = {first}
    after_branch = False
    for _idx, (addr, text) in enumerate(insns):
        if addr == first:
            out.append("target_fn:")
        elif call_targets.get(addr):
            out.append(f"{call_targets[addr]}:")
            leaders.add(addr)
        if addr in jump_targets:
            out.append(f"{jump_targets[addr]}:")
            leaders.add(addr)
        if after_branch:
            leaders.add(addr)
            after_branch = False
        m = _BRANCH_RE.match(text)
        if m:
            t = int(m.group("addr"), 16)
            if t in addrs:
                tgt = call_targets.get(t) if m.group("mn") == "call" else jump_targets.get(t)
                tgt = tgt or "target_fn"
            else:
                tgt = m.group("sym") or f"0x{t:x}"
            text = f"{m.group('mn')} {tgt}"
            if m.group("mn") != "call":
                after_branch = True
        elif text.startswith("ret") or text.startswith("jmp") or text.startswith("ud2"):
            after_branch = True
        text = re.sub(r",(?=\S)", ", ", re.sub(r"\s{2,}|\t", " ", text))
        out.append(f"    {text}")
    return "\n".join(out) + ("\n" if out else ""), len(insns), len(leaders) if insns else 0


# ---------------------------------------------------------------------------
# x86-64 clang toolchain
# ---------------------------------------------------------------------------

BASE_FLAGS = [
    "-std=gnu11", "-fno-trigraphs", "-O2", "-fPIC", "-w", "-D_FORTIFY_SOURCE=0",
    "-fno-stack-protector", "-fcf-protection=none",
    "-fno-asynchronous-unwind-tables", "-fno-unwind-tables",
]
SAN_FLAGS = [
    "-std=gnu11", "-fno-trigraphs", "-O1", "-g0", "-fPIC", "-w", "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
]
TSAN_FLAGS = [
    "-std=gnu11", "-fno-trigraphs", "-O1", "-g0", "-fPIC", "-w",
    "-fsanitize=thread", "-fno-omit-frame-pointer",
]
_SANITIZER_MODES: dict[str, str] = {
    "none": "none",
    "asan_ubsan": "asan_ubsan",
    "tsan": "tsan",
}
ALLOWED_SANITIZERS = frozenset(_SANITIZER_MODES)
LINK_FLAGS = ["-shared", "-nostartfiles", "-Wl,-z,noexecstack", "-Wl,--build-id=none", "-Wl,--hash-style=gnu"]


def _resolve_sanitizer_mode(sanitize: bool, sanitizer: str | None) -> str:
    """Resolve effective sanitizer mode; explicit ``sanitizer`` takes precedence over ``sanitize``."""
    if sanitizer is None:
        return "asan_ubsan" if sanitize else "none"
    if not isinstance(sanitizer, str) or sanitizer not in _SANITIZER_MODES:
        raise ValueError(
            f"Unsupported sanitizer mode {sanitizer!r}; "
            f"expected one of {sorted(_SANITIZER_MODES)} or None"
        )
    return _SANITIZER_MODES[sanitizer]


@TOOLCHAIN_REGISTRY.register("x86_64_clang", overwrite=True)
class X86_64Clang(Toolchain):  # noqa: N801
    name = "x86_64_clang"

    def __init__(self) -> None:
        self.clang = find_tool("clang", "OBF_RE_RL_CLANG")
        self.objdump = find_tool("objdump", "OBF_RE_RL_OBJDUMP")
        self.strip_bin = find_tool("strip", "OBF_RE_RL_STRIP")
        self.readelf = find_tool("readelf")
        self.nm = find_tool("nm")
        self.use_lld = bool(shutil.which("ld.lld")) and os.environ.get("OBF_RE_RL_LINKER", "lld") == "lld"

    # -- build ------------------------------------------------------------
    def _write_inputs(self, d: Path, source: str, abi_header: str) -> None:
        (d / "cand.c").write_text(source, encoding="utf-8")
        (d / "abi.h").write_text(abi_header, encoding="utf-8")
        (d / "exports.map").write_text("{ global: target_fn; local: *; };\n", encoding="ascii")

    def _prepare_pass_pipeline(
        self,
        pass_pipeline: PassPipelineSpec | None,
    ) -> tuple[str, list[str], dict[str, str] | None, str | None, str | None]:
        """Return ``(pipeline_str, pass_flags, pass_env, err_category, err_msg)``."""
        if pass_pipeline is None:
            return "", [], None, None, None
        try:
            pipeline_str, raw_env = llvm_passes.serialize_pass_pipeline(pass_pipeline)
        except ValueError as e:
            return "", [], None, "compile_error", str(e)
        plugin_path = llvm_passes.find_pass_plugin(auto_build=True)
        if plugin_path is None:
            return (
                "",
                [],
                None,
                "internal_error",
                "LLVM-18 obfuscation pass plugin (libObfPass.so) is unavailable",
            )
        # Copy transparently: preserves ALL keys from serialize_pass_pipeline
        # (OBF_PASS_STAGE, OBF_PASS_PIPELINE_PRE_O2, OBF_PASS_PIPELINE, OBF_PASS_SEED, ...).
        pass_env = dict(raw_env)
        # Forward trusted host OBF_PASS_PROFILE_OUT (if set in verifier process env and not
        # already provided by serialize_pass_pipeline), since run_tool() strips os.environ.
        # NEVER read filesystem paths from untrusted pass_pipeline.metadata.
        profile_out = os.environ.get("OBF_PASS_PROFILE_OUT")
        if profile_out and "OBF_PASS_PROFILE_OUT" not in pass_env:
            pass_env["OBF_PASS_PROFILE_OUT"] = profile_out
        return pipeline_str, [f"-fpass-plugin={plugin_path}"], pass_env, None, None

    def preprocess(self, source: str, abi_header: str, timeout: float = 15.0) -> tuple[bool, str, str]:
        with tempfile.TemporaryDirectory(prefix="pp_") as td:
            d = Path(td)
            self._write_inputs(d, source, abi_header)
            try:
                p = run_tool([self.clang, "-E", "-std=gnu11", "-w", "-I", str(d), str(d / "cand.c")], cwd=d, timeout=timeout)
            except ToolError as e:
                return False, "", str(e)
            return p.returncode == 0, p.stdout, p.stderr[-4000:]

    def emit_llvm_ir(
        self,
        source: str,
        abi_header: str,
        *,
        extra_flags: list[str] | None = None,
        timeout: float = DEFAULT_COMPILE_TIMEOUT,
        pass_pipeline: PassPipelineSpec | None = None,
    ) -> tuple[bool, str, str]:
        """Emit post-``-O2`` textual LLVM-18 IR (``.ll``) with zero ``/tmp/ir_*`` leaks."""
        if len(source.encode("utf-8", "replace")) > MAX_SOURCE_BYTES:
            return False, "", f"source exceeds {MAX_SOURCE_BYTES} bytes"
        for f in extra_flags or []:
            if f not in ALLOWED_EXTRA_FLAGS:
                return False, "", f"compiler flag not allowed: {f}"
        _pipeline_str, pass_flags, pass_env, err_cat, err_msg = self._prepare_pass_pipeline(pass_pipeline)
        if err_cat is not None:
            return False, "", err_msg or err_cat

        with tempfile.TemporaryDirectory(prefix="ir_") as td:
            d = Path(td)
            self._write_inputs(d, source, abi_header)
            ll_out = d / "cand.ll"
            flags = [*BASE_FLAGS, "-S", "-emit-llvm", *pass_flags, *list(extra_flags or [])]
            cmd = [self.clang, *flags, "-I", str(d), "-o", str(ll_out), str(d / "cand.c")]
            try:
                p = run_tool(cmd, cwd=d, timeout=timeout, mem_mb=3072, extra_env=pass_env)
            except ToolError as e:
                return False, "", str(e)
            if p.returncode != 0 or not ll_out.exists():
                return False, "", p.stderr[-4000:]
            return True, ll_out.read_text(encoding="utf-8", errors="replace"), p.stderr[-1000:]

    def compile_shared(
        self,
        source: str,
        abi_header: str,
        *,
        sanitize: bool = False,
        sanitizer: str | None = None,
        extra_flags: list[str] | None = None,
        workdir: Path | None = None,
        timeout: float = DEFAULT_COMPILE_TIMEOUT,
        pass_pipeline: PassPipelineSpec | None = None,
    ) -> CompileResult:
        """Compile; on success the caller owns ``result.build_dir`` and must call ``result.cleanup()``."""
        own_dir = workdir is None
        res = self._compile_shared(
            source,
            abi_header,
            sanitize=sanitize,
            sanitizer=sanitizer,
            extra_flags=extra_flags,
            workdir=workdir,
            timeout=timeout,
            pass_pipeline=pass_pipeline,
        )
        if not res.ok and own_dir:
            res.cleanup()
        return res

    def _compile_shared(
        self,
        source: str,
        abi_header: str,
        *,
        sanitize: bool = False,
        sanitizer: str | None = None,
        extra_flags: list[str] | None = None,
        workdir: Path | None = None,
        timeout: float = DEFAULT_COMPILE_TIMEOUT,
        pass_pipeline: PassPipelineSpec | None = None,
    ) -> CompileResult:
        mode = _resolve_sanitizer_mode(sanitize, sanitizer)
        t0 = time.perf_counter()
        if len(source.encode("utf-8", "replace")) > MAX_SOURCE_BYTES:
            return CompileResult(False, stderr=f"source exceeds {MAX_SOURCE_BYTES} bytes", category="compile_error")
        for f in extra_flags or []:
            if f not in ALLOWED_EXTRA_FLAGS:
                return CompileResult(False, stderr=f"compiler flag not allowed: {f}", category="anti_cheat")

        pipeline_str, pass_flags, pass_env, err_cat, err_msg = self._prepare_pass_pipeline(pass_pipeline)
        if err_cat is not None:
            return CompileResult(False, stderr=err_msg or "", category=err_cat)

        d = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="build_"))
        d.mkdir(parents=True, exist_ok=True)
        self._write_inputs(d, source, abi_header)
        out_name = {"none": "cand.so", "asan_ubsan": "cand_san.so", "tsan": "cand_tsan.so"}[mode]
        base_flags = {"none": BASE_FLAGS, "asan_ubsan": SAN_FLAGS, "tsan": TSAN_FLAGS}[mode]
        out = d / out_name
        flags = base_flags + pass_flags + list(extra_flags or [])
        cmd = [self.clang, *flags, "-I", str(d), "-o", str(out), str(d / "cand.c"), *LINK_FLAGS,
               f"-Wl,--version-script={d / 'exports.map'}"]
        if self.use_lld:
            cmd += ["-fuse-ld=lld", "-Wl,--undefined-version"]
        try:
            p = run_tool(cmd, cwd=d, timeout=timeout, mem_mb=4096 if mode != "none" else 3072, extra_env=pass_env)
        except ToolError as e:
            return CompileResult(False, stderr=str(e), category="compile_error", build_dir=d)
        if p.returncode != 0 or not out.exists():
            cat = "link_error" if "ld:" in p.stderr or "undefined reference" in p.stderr or "linker command" in p.stderr else "compile_error"
            return CompileResult(False, stderr=p.stderr[-4000:], category=cat, build_dir=d)
        res = CompileResult(True, so_path=out, stderr=p.stderr[-1000:], build_dir=d, pass_pipeline_str=pipeline_str)
        info = self.inspect(out)
        res.undefined_symbols, res.dynamic_tags, res.needed_libs = info["undefined"], info["tags"], info["needed"]
        if "target_fn" not in info["defined"]:
            res.ok, res.category = False, "symbol_missing"
            res.stderr = "shared object does not export function 'target_fn'"
            return res
        if mode == "none":
            sp = run_tool([self.strip_bin, "--strip-all", "--keep-symbol=target_fn", str(out)], cwd=d, timeout=20)
            if sp.returncode != 0:
                res.ok, res.category, res.stderr = False, "internal_error", f"strip failed: {sp.stderr[-500:]}"
        res.rodata_bytes = self.rodata_size(out)
        res.elapsed_ms = (time.perf_counter() - t0) * 1000
        return res

    # -- inspection -------------------------------------------------------
    def inspect(self, so: Path) -> dict[str, list[str]]:
        nm_u = run_tool([self.nm, "-D", "--undefined-only", str(so)], timeout=15).stdout
        nm_d = run_tool([self.nm, "-D", "--defined-only", str(so)], timeout=15).stdout
        dyn = run_tool([self.readelf, "-dW", str(so)], timeout=15).stdout
        undefined = sorted({ln.split()[-1].split("@")[0] for ln in nm_u.splitlines() if ln.strip()})
        defined = sorted({ln.split()[-1].split("@")[0] for ln in nm_d.splitlines() if ln.strip()})
        tags, needed = [], []
        for ln in dyn.splitlines():
            m = re.match(r"\s*0x[0-9a-f]+\s+\((\w+)\)\s*(.*)", ln)
            if not m:
                continue
            if m.group(1) == "NEEDED":
                needed.append(re.sub(r".*\[(.*)\].*", r"\1", m.group(2)).strip())
            elif m.group(1) in FORBIDDEN_DYNAMIC_TAGS:
                tags.append(m.group(1))
        return {"undefined": undefined, "defined": defined, "tags": sorted(set(tags)), "needed": needed}

    def text_size(self, so: Path) -> int:
        out = run_tool([self.objdump, "-h", str(so)], timeout=15).stdout
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[1] == ".text":
                return int(parts[2], 16)
        return 0

    def rodata_size(self, so: Path) -> int:
        out = run_tool([self.objdump, "-h", str(so)], timeout=15).stdout
        total = 0
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and (parts[1] == ".rodata" or parts[1].startswith(".rodata.")):
                total += int(parts[2], 16)
        return total

    def section_bytes(self, so: Path, section_name: str = ".text") -> bytes:
        out = run_tool([self.objdump, "-h", str(so)], timeout=15).stdout
        raw = so.read_bytes()
        chunks: list[bytes] = []
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 6 and (parts[1] == section_name or parts[1].startswith(section_name + ".")):
                size = int(parts[2], 16)
                file_off = int(parts[5], 16)
                if size > 0 and file_off + size <= len(raw):
                    chunks.append(raw[file_off : file_off + size])
        return b"".join(chunks)

    def disassemble_raw(self, so: Path) -> str:
        p = run_tool([self.objdump, "-d", "-M", "intel", "--no-show-raw-insn", "-j", ".text", str(so)], timeout=30)
        return p.stdout

    def disassemble(self, so_path: Path) -> str:
        return clean_disassembly(self.disassemble_raw(so_path))[0]

    def static_metrics(self, source: str, so_path: Path) -> StaticMetrics:
        text, n_insn, n_bb = clean_disassembly(self.disassemble_raw(so_path))
        lines, tokens, cyc = c_source_metrics(source)
        # text section bytes + digest of just the .text contents for identity checks
        sha = hashlib.sha256(text.encode()).hexdigest()
        return StaticMetrics(
            text_bytes=self.text_size(so_path),
            rodata_bytes=self.rodata_size(so_path),
            instruction_count=n_insn,
            basic_block_count=n_bb,
            source_lines=lines,
            source_tokens=tokens,
            cyclomatic_complexity=cyc,
            sha256=sha,
        )

    def version_info(self) -> dict[str, str]:
        return {"clang": tool_version([self.clang, "--version"]), "objdump": tool_version([self.objdump, "--version"])}


@TOOLCHAIN_REGISTRY.register("x86_64_clang18_obfpass", overwrite=True)
class X86_64Clang18ObfPass(X86_64Clang):  # noqa: N801
    """Clang-18 toolchain augmented with the Blue Level-2 LLVM-18 obfuscation pass plugin."""

    name = "x86_64_clang18_obfpass"

    def version_info(self) -> dict[str, str]:
        info = super().version_info()
        plugin = llvm_passes.find_pass_plugin(auto_build=False)
        info["llvm_obf_pass"] = str(plugin) if plugin is not None else "unavailable"
        info["obf_passes"] = ",".join(OBF_PASS_REGISTRY.list_names())
        return info


def get_toolchain(name: str = "x86_64_clang") -> Toolchain:
    tc: Toolchain = TOOLCHAIN_REGISTRY.create(name)
    return tc
