"""Offline Red Multi-Turn Reverse-Engineering Tool Sandbox.

Provides strictly air-gapped, bounded, read-only RE tools operating ONLY on a
session's stripped ``libobf.so`` and ``abi.h`` — NEVER exposing ``liborig.so``,
``ground_truth_c_code``, or hidden fuzz vectors.

Registered plugins:
* ``SANDBOX_REGISTRY["red_re_tool_sandbox"]`` — :class:`RedReToolSandbox`
* ``RED_TOOL_REGISTRY``:
    1. ``inspect_binary``       — read-only objdump/readelf/nm/radare2 (CFG, disasm, sections, rodata, decompile)
    2. ``run_python_analysis``  — seccomp-bpf + rlimit isolated Python with ``capstone``, ``unicorn``, ``z3``
    3. ``probe_emulate``        — bounded execution/emulation of ``libobf.so`` (enforces ``probe_budget``)
    4. ``compile_and_check_c``  — compile draft C (-O2 + anti-cheat) & self-test ONLY against ``libobf.so``
    5. ``submit_final_c``       — authoritative final grading against hidden perturbed ``liborig.so``
"""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import protocol as P
from ..registry import RED_TOOL_REGISTRY, SANDBOX_REGISTRY
from . import compiler as cc
from . import diff_harness as dh
from . import llvm_passes, scoring
from . import sandbox as sb

MAX_TOOL_OUTPUT_CHARS = 16 * 1024
MAX_PYTHON_SCRIPT_BYTES = 32 * 1024
MAX_SCRATCH_FILE_BYTES = 256 * 1024
MAX_VECTORS_PER_PROBE = 16
DEFAULT_CHECK_VISIBLE_VECTORS = 10
MAX_PREVIEW_LINES = 200
DEFAULT_SESSION_TTL_SEC: float = P.DEFAULT_RED_SESSION_TTL_SEC  # 1800.0s for multi-turn agentic batches on slower L4/dense models
PY_SANDBOX_MEM_MB = 1536  # Unicorn JIT reserves ~1 GiB virtual space; blocks >=1 GiB heap/bytearray bombs
WRITABLE_SCRATCH_FILES: frozenset[str] = frozenset({"notes.md", "draft.c"})

TOOL_COST_WEIGHTS: dict[str, float] = {
    "inspect_binary": 0.15,
    "probe_emulate": 0.25,
    "compile_and_check_c": 0.25,
    "run_python_analysis": 0.35,
    "submit_final_c": 0.0,
}

_SECTION_NAME_RE = re.compile(r"^\.[A-Za-z0-9_.-]{1,32}$")

# ---------------------------------------------------------------------------
# Kernel seccomp-bpf helper shared library for run_python_analysis
# ---------------------------------------------------------------------------

PY_SECCOMP_C = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

#define BPF_ALLOW()  BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
#define BPF_ERRNO(e) BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ((e) & SECCOMP_RET_DATA))
#define BPF_KILL()   BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS)

static const int EPERM_SYSCALLS[] = {
    SYS_socket, SYS_connect, SYS_accept, SYS_accept4, SYS_bind, SYS_listen,
    SYS_sendto, SYS_recvfrom, SYS_sendmsg, SYS_recvmsg, SYS_socketpair,
    SYS_execve, SYS_execveat, SYS_fork, SYS_vfork,
    SYS_ptrace, SYS_mount, SYS_umount2, SYS_chroot, SYS_pivot_root,
    SYS_unlink, SYS_unlinkat, SYS_rename, SYS_renameat,
#ifdef SYS_renameat2
    SYS_renameat2,
#endif
    SYS_mkdir, SYS_mkdirat, SYS_rmdir, SYS_chmod, SYS_fchmod, SYS_chown,
    SYS_symlink, SYS_symlinkat, SYS_link, SYS_linkat,
    SYS_kill, SYS_tkill, SYS_tgkill, SYS_setuid, SYS_setgid,
    SYS_keyctl, SYS_bpf, SYS_perf_event_open, SYS_process_vm_readv,
    SYS_process_vm_writev, SYS_unshare, SYS_setns, SYS_reboot,
    SYS_init_module, SYS_finit_module, SYS_kexec_load, SYS_userfaultfd,
};

static const int EACCES_SYSCALLS[] = {
    SYS_open, SYS_openat,
#ifdef SYS_openat2
    SYS_openat2,
#endif
    SYS_creat, SYS_getdents, SYS_getdents64, SYS_readlink, SYS_readlinkat,
    SYS_chdir, SYS_fchdir,
};

int install_py_seccomp(void) {
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return -1;
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    struct sock_filter f[256];
    int k = 0;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0);
    f[k++] = (struct sock_filter)BPF_KILL();
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1);
    f[k++] = (struct sock_filter)BPF_KILL();
#ifdef SYS_clone3
    /* Force glibc clone3 -> clone fallback so flags can be checked below */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone3, 0, 1);
    f[k++] = (struct sock_filter)BPF_ERRNO(ENOSYS);
#endif
    /* Allow clone ONLY with CLONE_THREAD (Z3 internal timeout thread), block process fork */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 4);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_THREAD, 1, 0);
    f[k++] = (struct sock_filter)BPF_ERRNO(EPERM);
    f[k++] = (struct sock_filter)BPF_ALLOW();

    for (int i = 0; i < (int)(sizeof(EPERM_SYSCALLS) / sizeof(int)); i++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)EPERM_SYSCALLS[i], 0, 1);
        f[k++] = (struct sock_filter)BPF_ERRNO(EPERM);
    }
    for (int i = 0; i < (int)(sizeof(EACCES_SYSCALLS) / sizeof(int)); i++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)EACCES_SYSCALLS[i], 0, 1);
        f[k++] = (struct sock_filter)BPF_ERRNO(EACCES);
    }
    f[k++] = (struct sock_filter)BPF_ALLOW();
    struct sock_fprog prog = {.len = (unsigned short)k, .filter = f};
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog);
}
"""


def build_py_seccomp_helper() -> Path | None:
    """Compile (or fetch from cache) ``libpyseccomp.so`` used by ``run_python_analysis``."""
    key = cc.sha256_text("py-seccomp-v1", PY_SECCOMP_C)
    hit = cc.cache_lookup(key, "libpyseccomp.so")
    if hit is not None:
        return hit
    try:
        clang = cc.find_tool("clang", "OBF_RE_RL_CLANG")
    except cc.ToolError:
        return None
    with tempfile.TemporaryDirectory(prefix="pyseccomp_") as td:
        d = Path(td)
        src = d / "pyseccomp.c"
        out = d / "libpyseccomp.so"
        src.write_text(PY_SECCOMP_C, encoding="utf-8")
        p = cc.run_tool([clang, "-O2", "-shared", "-fPIC", "-w", "-o", str(out), str(src)], cwd=d, timeout=30)
        if p.returncode != 0 or not out.is_file():
            return None
        return cc.cache_store(key, "libpyseccomp.so", out)


# Trusted child bootstrap executed inside isolated subprocess for `run_python_analysis`.
# Reads ONLY session's libobf.so & abi.h, pre-imports RE libraries, applies rlimit +
# kernel seccomp-bpf + virtual read-only FS shim + audit hook, then executes user script.
_PY_SANDBOX_BOOTSTRAP = r"""
import array, binascii, bisect, builtins, collections, ctypes, functools, hashlib
import heapq, io, itertools, json, math, os, pathlib, re, resource, socket
import struct, sys, traceback, typing, zlib
import _thread

_has_capstone = False
try:
    import capstone
    import capstone.x86
    import capstone.x86_const
    _ = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    _has_capstone = True
except Exception:
    capstone = None

_has_unicorn = False
try:
    import unicorn
    import unicorn.x86_const
    _u = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    del _u
    _has_unicorn = True
except Exception:
    unicorn = None

_has_z3 = False
try:
    import z3
    z3.set_param("parallel.enable", False)
    z3.set_param("memory_max_size", 256)
    _ = z3.Solver()
    _has_z3 = True
except Exception:
    z3 = None

_payload = json.loads(sys.stdin.read())
_script = _payload["script"]
_sess_dir = os.path.realpath(_payload["session_dir"])
_timeout_sec = float(_payload["timeout_sec"])
_mem_mb = int(_payload["mem_mb"])
_seccomp_so = _payload.get("seccomp_so")
_no_seccomp = bool(_payload.get("no_seccomp", False))
_max_scratch = int(_payload.get("max_scratch_bytes", 262144))
_ws_fd = int(os.environ.get("_OBF_WS_FD", "-1"))

if _has_z3:
    z3.set_param("timeout", max(500, int(_timeout_sec * 1000)))

_RO_FILES = frozenset({"libobf.so", "abi.h"})
_WRITABLE_SCRATCH = frozenset({"notes.md", "draft.c"})

# Pre-read strictly the allowed session files into memory before installing seccomp
_vfiles = {}
for _fname in ("libobf.so", "abi.h", "notes.md", "draft.c"):
    _fpath = os.path.join(_sess_dir, _fname)
    if os.path.isfile(_fpath):
        with builtins.open(_fpath, "rb") as _fh:
            _vfiles[_fname] = _fh.read()

_dirty_scratch = {}


def _canonical_vname(path):
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = p.decode("utf-8", "replace")
    if p in _RO_FILES or p in _WRITABLE_SCRATCH:
        return p
    if p.startswith("./") and p[2:] in (_RO_FILES | _WRITABLE_SCRATCH):
        return p[2:]
    norm = os.path.normpath(os.path.join(_sess_dir, p)) if not os.path.isabs(p) else os.path.normpath(p)
    for _k in (_RO_FILES | _WRITABLE_SCRATCH):
        if norm == os.path.join(_sess_dir, _k):
            return _k
    return None


def _commit_scratch(key, data):
    if len(data) > _max_scratch:
        raise OSError(f"sandbox: scratch file {key!r} exceeds {_max_scratch} byte limit")
    _vfiles[key] = data
    _dirty_scratch[key] = data


class _ScratchTextIO(io.StringIO):
    def __init__(self, key, initial="", encoding="utf-8", errors="replace", append=False):
        super().__init__(initial)
        self._key = key
        self._encoding = encoding or "utf-8"
        self._errors = errors or "replace"
        if append:
            self.seek(0, io.SEEK_END)

    def _sync(self):
        if not self.closed:
            _commit_scratch(self._key, self.getvalue().encode(self._encoding, self._errors))

    def write(self, s):
        n = super().write(s)
        self._sync()
        return n

    def writelines(self, lines):
        super().writelines(lines)
        self._sync()

    def flush(self):
        super().flush()
        self._sync()

    def close(self):
        self._sync()
        super().close()


class _ScratchBytesIO(io.BytesIO):
    def __init__(self, key, initial=b"", append=False):
        super().__init__(initial)
        self._key = key
        if append:
            self.seek(0, io.SEEK_END)

    def _sync(self):
        if not self.closed:
            _commit_scratch(self._key, self.getvalue())

    def write(self, b):
        n = super().write(b)
        self._sync()
        return n

    def writelines(self, lines):
        super().writelines(lines)
        self._sync()

    def flush(self):
        super().flush()
        self._sync()

    def close(self):
        self._sync()
        super().close()


def _safe_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
    key = _canonical_vname(file)
    is_write = any(ch in mode for ch in ("w", "a", "x", "+"))
    if is_write:
        if key not in _WRITABLE_SCRATCH:
            raise PermissionError(
                f"sandbox: write mode is disabled for {file!r} (only notes.md and draft.c are writable scratch files)"
            )
        if "x" in mode and key in _vfiles:
            raise FileExistsError(f"sandbox: {key!r} already exists")
        is_append = "a" in mode
        existing = _vfiles.get(key, b"") if (is_append or ("+" in mode and "w" not in mode)) else b""
        if "b" in mode:
            return _ScratchBytesIO(key, existing, append=is_append)
        return _ScratchTextIO(
            key,
            existing.decode(encoding or "utf-8", errors or "replace"),
            encoding=encoding,
            errors=errors,
            append=is_append,
        )

    if key is None:
        raise PermissionError(f"sandbox: access denied for {file!r} (only session workspace files are readable)")
    if key not in _vfiles:
        raise FileNotFoundError(f"sandbox: workspace file {key!r} has not been created yet")
    data = _vfiles[key]
    if "b" in mode:
        return io.BytesIO(data)
    return io.StringIO(data.decode(encoding or "utf-8", errors or "replace"))


def _safe_listdir(path="."):
    p = os.fspath(path)
    if isinstance(p, bytes):
        p = p.decode("utf-8", "replace")
    norm = _sess_dir if p in ("", ".") else os.path.normpath(os.path.join(_sess_dir, p) if not os.path.isabs(p) else p)
    if norm != _sess_dir:
        raise PermissionError(f"sandbox: directory listing denied for {path!r}")
    return sorted(_vfiles.keys())


def _safe_path_open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
    return _safe_open(str(self), mode=mode, encoding=encoding, errors=errors)


def _safe_path_read_bytes(self):
    key = _canonical_vname(str(self))
    if key is None:
        raise PermissionError(f"sandbox: access denied for {str(self)!r}")
    if key not in _vfiles:
        raise FileNotFoundError(f"sandbox: workspace file {key!r} does not exist")
    return _vfiles[key]


def _safe_path_read_text(self, encoding=None, errors=None):
    return _safe_path_read_bytes(self).decode(encoding or "utf-8", errors or "replace")


def _safe_path_write_bytes(self, data):
    key = _canonical_vname(str(self))
    if key not in _WRITABLE_SCRATCH:
        raise PermissionError(f"sandbox: write denied for {str(self)!r}")
    raw = bytes(data)
    _commit_scratch(key, raw)
    return len(raw)


def _safe_path_write_text(self, data, encoding=None, errors=None, newline=None):
    raw = str(data).encode(encoding or "utf-8", errors or "replace")
    return _safe_path_write_bytes(self, raw)


def _safe_path_exists(self):
    key = _canonical_vname(str(self))
    return key is not None and key in _vfiles


def _blocked_thread(*a, **kw):
    raise PermissionError("sandbox: thread spawning is disabled")


builtins.open = _safe_open
io.open = _safe_open
os.listdir = _safe_listdir
pathlib.Path.open = _safe_path_open
pathlib.Path.read_bytes = _safe_path_read_bytes
pathlib.Path.read_text = _safe_path_read_text
pathlib.Path.write_bytes = _safe_path_write_bytes
pathlib.Path.write_text = _safe_path_write_text
pathlib.Path.exists = _safe_path_exists
pathlib.Path.is_file = _safe_path_exists
_thread.start_new_thread = _blocked_thread

# Apply rlimits
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
_cpu = max(1, int(math.ceil(_timeout_sec)) + 1)
resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu + 1))
_as = _mem_mb << 20
resource.setrlimit(resource.RLIMIT_AS, (_as, _as))

# Install kernel seccomp-bpf filter (load helper BEFORE blocking ctypes.dlopen in audit hook)
if not _no_seccomp:
    if not _seccomp_so:
        sys.stderr.write("sandbox: seccomp helper library unavailable\n")
        sys.exit(95)
    _libsec = ctypes.CDLL(_seccomp_so)
    if _libsec.install_py_seccomp() != 0:
        sys.stderr.write("sandbox: prctl(PR_SET_SECCOMP) failed\n")
        sys.exit(95)

# Install Python audit hook as defense-in-depth before executing untrusted script
def _audit(event, args):
    if event in ("os.system", "os.fork", "os.forkpty", "os.spawn", "os.exec", "subprocess.Popen",
                 "ctypes.dlopen", "socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo"):
        raise PermissionError(f"sandbox: blocked event {event}")

sys.addaudithook(_audit)

# Execute untrusted Red analysis script in clean namespace
_ns = {
    "__name__": "__main__",
    "__builtins__": builtins,
    "LIBOBF_BYTES": _vfiles.get("libobf.so", b""),
    "LIBOBF_PATH": "libobf.so",
    "ABI_H": _vfiles.get("abi.h", b"").decode("utf-8", "replace"),
    "NOTES_MD": _vfiles.get("notes.md", b"").decode("utf-8", "replace"),
    "DRAFT_C": _vfiles.get("draft.c", b"").decode("utf-8", "replace"),
}
if _has_capstone:
    _ns["capstone"] = capstone
if _has_unicorn:
    _ns["unicorn"] = unicorn
if _has_z3:
    _ns["z3"] = z3

_exit_code = 0
try:
    exec(compile(_script, "<red_analysis>", "exec"), _ns, _ns)
except SystemExit as _se:
    _exit_code = _se.code if isinstance(_se.code, int) else (0 if _se.code is None else 1)
except BaseException:
    traceback.print_exc(limit=6)
    _exit_code = 1
finally:
    if _ws_fd >= 0:
        try:
            if _exit_code == 0 and _dirty_scratch:
                _blob = json.dumps(
                    {k: v.decode("utf-8", "replace") for k, v in _dirty_scratch.items()}
                ).encode("utf-8")
                _mv = memoryview(_blob)
                _off = 0
                while _off < len(_mv):
                    _off += os.write(_ws_fd, _mv[_off:])
        except Exception:
            pass
        finally:
            try:
                os.close(_ws_fd)
            except Exception:
                pass
if _exit_code != 0:
    sys.exit(_exit_code)
"""


# ---------------------------------------------------------------------------
# Tool availability diagnostics (for GET /health)
# ---------------------------------------------------------------------------


def _pkg_version(module_name: str, dist_name: str | None = None) -> dict[str, Any]:
    if importlib.util.find_spec(module_name) is None:
        return {"available": False, "version": None}
    version = None
    try:
        from importlib.metadata import version as _dist_ver

        version = _dist_ver(dist_name or module_name)
    except Exception:  # noqa: BLE001
        pass
    return {"available": True, "version": version}


_R2_GHIDRA_CACHE: bool | None = None


def _has_r2ghidra(r2_bin: str | None) -> bool:
    global _R2_GHIDRA_CACHE
    if _R2_GHIDRA_CACHE is not None:
        return _R2_GHIDRA_CACHE
    if not r2_bin:
        _R2_GHIDRA_CACHE = False
        return False
    try:
        p = subprocess.run(
            [r2_bin, "-q", "-2", "-e", "scr.color=0", "-c", "Lc", "--", "/bin/true"],
            capture_output=True, text=True, timeout=5,
        )
        _R2_GHIDRA_CACHE = "ghidra" in p.stdout.lower()
    except Exception:  # noqa: BLE001
        _R2_GHIDRA_CACHE = False
    return _R2_GHIDRA_CACHE


def available_tools_report() -> dict[str, Any]:
    """Return offline RE tool & LLVM pass availability map for ``/health``."""
    r2_bin = shutil.which("radare2") or shutil.which("r2")
    r2_ver = cc.tool_version([r2_bin, "-v"]) if r2_bin else ""
    return {
        "llvm_obf_pass": llvm_passes.plugin_status(),
        "capstone": _pkg_version("capstone"),
        "unicorn": _pkg_version("unicorn"),
        "z3": _pkg_version("z3", "z3-solver"),
        "r2pipe": _pkg_version("r2pipe"),
        "radare2": {
            "available": bool(r2_bin),
            "path": r2_bin,
            "version": r2_ver,
            "pdc": bool(r2_bin),
            "r2ghidra": _has_r2ghidra(r2_bin),
        },
        "objdump": {"available": bool(shutil.which("objdump"))},
        "readelf": {"available": bool(shutil.which("readelf"))},
        "nm": {"available": bool(shutil.which("nm"))},
        "red_tools": RED_TOOL_REGISTRY.list_names(),
    }


# ---------------------------------------------------------------------------
# Helpers: truncation, input parsing, Unicorn ELF emulation
# ---------------------------------------------------------------------------


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]", True


def _parse_probe_inputs(arguments: dict[str, Any], task: P.TargetFunctionSpec) -> list[bytes]:
    """Parse hex or structured probe input frames from tool arguments."""
    raw = arguments.get("inputs")
    if raw is None:
        raw = arguments.get("hex_inputs")
    if raw is None:
        raw = arguments.get("inputs_hex")
    if raw is None:
        raw = arguments.get("probe_inputs")
    if raw is None:
        raw = arguments.get("args")

    if raw is None:
        # Default to the first visible sample vector if caller supplied no inputs
        vis = dh.visible_cases(task)
        return [vis[0].data] if vis else [b""]

    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, dict):
        raw = [raw["hex"]] if "hex" in raw and isinstance(raw["hex"], str) else [raw]
    if not isinstance(raw, list):
        raise ValueError("'inputs' must be a list of hex strings (or dicts with 'hex').")
    if len(raw) > MAX_VECTORS_PER_PROBE:
        raise ValueError(f"At most {MAX_VECTORS_PER_PROBE} inputs allowed per probe call (got {len(raw)}).")

    out: list[bytes] = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("hex"), str):
            cleaned = item["hex"].strip().removeprefix("0x")
            out.append(bytes.fromhex(cleaned))
        elif isinstance(item, str):
            cleaned = item.strip().removeprefix("0x").replace(" ", "")
            try:
                out.append(bytes.fromhex(cleaned))
            except ValueError:
                out.append(item.encode("utf-8"))
        elif isinstance(item, int):
            out.append(int(item & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))
        else:
            raise ValueError(f"Unsupported probe input element: {type(item).__name__}")
    return out


def _select_stratified_visible_cases(
    cases: list[dh.InputCase],
    limit: int = DEFAULT_CHECK_VISIBLE_VECTORS,
) -> list[dh.InputCase]:
    """Deterministically select up to ``limit`` diverse visible vectors (NEVER hidden fuzz)."""
    if limit <= 0 or not cases:
        return []
    if len(cases) <= limit:
        return list(cases)

    picked: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if len(picked) < limit and 0 <= idx < len(cases) and idx not in seen:
            seen.add(idx)
            picked.append(idx)

    # 1. Up to 2 unit KAT vectors first
    for idx in (i for i, c in enumerate(cases) if c.kind == "unit"):
        if len(picked) >= min(2, limit):
            break
        _add(idx)

    # 2. Boundary / extremal edge vectors
    edge_indices = [i for i, c in enumerate(cases) if c.kind != "unit" and i not in seen]
    pool = edge_indices if edge_indices else [i for i in range(len(cases)) if i not in seen]
    if pool:
        _add(min(pool, key=lambda i: (len(cases[i].data), i)))
        _add(max(pool, key=lambda i: (len(cases[i].data), -i)))
        for i in pool:
            d = cases[i].data
            if d and all(b == 0 for b in d):
                _add(i)
                break
        for i in pool:
            if any(b >= 0x80 for b in cases[i].data):
                _add(i)
                break
        for i in pool:
            d = cases[i].data
            if i not in seen and (
                b"\x00" in d
                or any(b < 0x20 or b >= 0x7F for b in d)
                or any(not chr(b).isalnum() for b in d)
            ):
                _add(i)
                break

    # 3. Evenly spaced fill from remaining edge cases first, then any remaining unit cases
    rem_edges = [i for i in range(len(cases)) if i not in seen and cases[i].kind != "unit"]
    rem_units = [i for i in range(len(cases)) if i not in seen and cases[i].kind == "unit"]
    for bucket in (rem_edges, rem_units):
        need = limit - len(picked)
        if need <= 0:
            break
        if not bucket:
            continue
        if len(bucket) <= need:
            for idx in bucket:
                _add(idx)
        elif need == 1:
            _add(bucket[len(bucket) // 2])
        else:
            for step in range(need):
                pos = (step * (len(bucket) - 1)) // (need - 1)
                _add(bucket[pos])
            for idx in bucket:
                if len(picked) >= limit:
                    break
                _add(idx)

    picked.sort()
    return [cases[i] for i in picked]


def _run_unicorn_emulate(
    so_path: Path,
    reg_args: list[int],
    timeout_sec: float,
    max_insns: int = 50_000,
) -> tuple[bool, str, str | None]:
    """Safely emulate ``target_fn`` inside ``libobf.so`` in an isolated Unicorn child process."""
    if importlib.util.find_spec("unicorn") is None:
        return False, "", "unicorn package is not installed"

    # Find target_fn symbol offset in libobf.so via nm -D
    nm_out = cc.run_tool([cc.find_tool("nm"), "-D", "--defined-only", str(so_path)], timeout=10).stdout
    sym_addr: int | None = None
    for ln in nm_out.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[2].split("@")[0] == "target_fn":
            sym_addr = int(parts[0], 16)
            break
    if sym_addr is None:
        return False, "", "target_fn symbol offset not found in libobf.so"

    emu_script = r"""
import json, struct, sys
from pathlib import Path
import unicorn as uc
from unicorn import x86_const as x86

cfg = json.loads(sys.stdin.read())
raw = Path(cfg["so_path"]).read_bytes()
sym_vaddr = int(cfg["sym_addr"])
reg_args = [int(v) & 0xFFFFFFFFFFFFFFFF for v in cfg["reg_args"][:6]]
max_insns = int(cfg["max_insns"])
timeout_us = int(float(cfg["timeout_sec"]) * 1_000_000)

# Minimal ELF64 PT_LOAD mapper
if raw[:4] != b"\x7fELF" or raw[4] != 2:
    raise RuntimeError("not an ELF64 binary")
e_phoff = struct.unpack_from("<Q", raw, 32)[0]
e_phentsize = struct.unpack_from("<H", raw, 54)[0]
e_phnum = struct.unpack_from("<H", raw, 56)[0]

BASE = 0x400000
STACK = 0x700000
STACK_SIZE = 0x10000
SENTINEL = 0x900000

mu = uc.Uc(uc.UC_ARCH_X86, uc.UC_MODE_64)
mapped = set()
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz, p_memsz, _align = struct.unpack_from("<IIQQQQQQ", raw, off)
    if p_type != 1 or p_memsz == 0:
        continue
    start = (BASE + p_vaddr) & ~0xFFF
    end = (BASE + p_vaddr + p_memsz + 0xFFF) & ~0xFFF
    for page in range(start, end, 0x1000):
        if page not in mapped:
            mu.mem_map(page, 0x1000)
            mapped.add(page)
    if p_filesz > 0:
        mu.mem_write(BASE + p_vaddr, raw[p_offset : p_offset + p_filesz])

mu.mem_map(STACK, STACK_SIZE)
mu.mem_map(SENTINEL, 0x1000)
rsp = STACK + STACK_SIZE - 0x100
mu.mem_write(rsp, struct.pack("<Q", SENTINEL))
mu.reg_write(x86.UC_X86_REG_RSP, rsp)

arg_regs = [
    x86.UC_X86_REG_RDI, x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDX,
    x86.UC_X86_REG_RCX, x86.UC_X86_REG_R8, x86.UC_X86_REG_R9,
]
for reg, val in zip(arg_regs, reg_args):
    mu.reg_write(reg, val)

insn_count = [0]
def _hook_code(_uc, _addr, _size, _ud):
    insn_count[0] += 1

mu.hook_add(uc.UC_HOOK_CODE, _hook_code)
mu.emu_start(BASE + sym_vaddr, SENTINEL, timeout=timeout_us, count=max_insns)
rax = mu.reg_read(x86.UC_X86_REG_RAX)
rip = mu.reg_read(x86.UC_X86_REG_RIP)
print(json.dumps({
    "mode": "unicorn",
    "completed": rip == SENTINEL,
    "rax": rax,
    "rax_hex": hex(rax),
    "instructions_executed": insn_count[0],
    "hit_insn_cap": insn_count[0] >= max_insns and rip != SENTINEL,
}))
"""
    payload = json.dumps({
        "so_path": str(so_path),
        "sym_addr": sym_addr,
        "reg_args": reg_args,
        "max_insns": min(max_insns, 50_000),
        "timeout_sec": timeout_sec,
    })
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", emu_script],
            cwd=so_path.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            close_fds=True,
        )
        try:
            out, err = proc.communicate(payload, timeout=timeout_sec + 1.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return False, "", f"unicorn emulation timed out after {timeout_sec:.1f}s"
        if proc.returncode != 0:
            return False, out, (err.strip() or f"unicorn exited with code {proc.returncode}")[-600:]
        return True, out.strip(), None
    except OSError as e:
        return False, "", f"unicorn launch error: {e}"


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class RedSession:
    """Server-side state for one active multi-turn offline Red RE session."""

    session_id: str
    task: P.TargetFunctionSpec
    session_dir: Path  # Contains read-only libobf.so + abi.h and optional scratch notes.md / draft.c
    libobf_path: Path
    abi_path: Path
    obf_metrics: P.StaticMetrics
    disasm: str
    disasm_sha256: str
    obf_text_bytes: bytes
    orig_rodata_bytes: int
    toolchain_name: str
    sandbox_name: str
    enable_sanitizers: bool
    blue_verification: P.VerificationResult | None
    max_steps: int
    probe_budget: int
    tool_timeout_sec: float
    expires_at: float
    allowed_tools: list[str]
    difficulty_tier: P.DifficultyTier = "medium"
    time_budget_sec: float = 420.0
    submit_grace_sec: float = P.DEFAULT_RED_SUBMIT_GRACE_SEC
    started_at: float = 0.0
    deadline_at: float = 0.0
    submit_deadline_at: float = 0.0
    started_at_unix: float = 0.0
    deadline_at_unix: float = 0.0
    episode_id: str = ""
    model_id: str = ""
    step_index: int = 0
    remaining_probes: int = P.DEFAULT_RED_PROBE_BUDGET
    total_tool_cost: float = 0.0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    latest_draft_c: str | None = None
    best_draft_c: str | None = None
    best_draft_match_ratio: float = -1.0
    best_draft_compression: float = 0.0
    best_draft_status: str = "none"
    closed: bool = False

    def elapsed_sec(self, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else now
        return max(0.0, cur - self.started_at)

    def remaining_sec(self, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else now
        return max(0.0, self.deadline_at - cur)

    def is_time_expired(self, now: float | None = None) -> bool:
        cur = time.monotonic() if now is None else now
        return cur >= self.deadline_at

    def is_in_submit_grace(self, now: float | None = None) -> bool:
        cur = time.monotonic() if now is None else now
        return self.deadline_at <= cur <= self.submit_deadline_at

    def is_submit_expired(self, now: float | None = None) -> bool:
        cur = time.monotonic() if now is None else now
        return cur > self.submit_deadline_at

    def workspace_files(self) -> list[str]:
        present: list[str] = []
        for fname in ("abi.h", "draft.c", "libobf.so", "notes.md"):
            if (self.session_dir / fname).is_file():
                present.append(fname)
        return present

    def write_scratch_file(self, filename: str, content: str) -> None:
        if filename not in WRITABLE_SCRATCH_FILES:
            raise PermissionError(f"scratch file {filename!r} is not allowed")
        encoded = content.encode("utf-8", "replace")
        if len(encoded) > MAX_SCRATCH_FILE_BYTES:
            encoded = encoded[:MAX_SCRATCH_FILE_BYTES]
        target = self.session_dir / filename
        target.write_bytes(encoded)
        if filename == "draft.c":
            self.latest_draft_c = encoded.decode("utf-8", "replace")

    def read_scratch_file(self, filename: str) -> str | None:
        if filename not in WRITABLE_SCRATCH_FILES:
            return None
        target = self.session_dir / filename
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="replace")

    def cleanup(self) -> None:
        self.closed = True
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Registered Red RE Tools (`RED_TOOL_REGISTRY`)
# ---------------------------------------------------------------------------


@dataclass
class ToolExecResult:
    ok: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@RED_TOOL_REGISTRY.register("inspect_binary", overwrite=True)
def tool_inspect_binary(session: RedSession, arguments: dict[str, Any], timeout_sec: float) -> ToolExecResult:
    """Read-only static binary inspection on the session's stripped ``libobf.so``."""
    mode = str(arguments.get("mode", "disasm")).strip().lower()
    offset = max(0, int(arguments.get("offset", 0)))
    max_lines = max(1, min(400, int(arguments.get("max_lines", arguments.get("limit", 200)))))
    so = session.libobf_path

    if mode == "disasm":
        lines = session.disasm.splitlines()
        sliced = lines[offset : offset + max_lines]
        header = f"# disasm lines {offset}..{offset + len(sliced)} of {len(lines)} (text={session.obf_metrics.text_bytes}B, bb={session.obf_metrics.basic_block_count})\n"
        return ToolExecResult(True, header + "\n".join(sliced), metadata={"mode": "disasm", "total_lines": len(lines)})

    if mode == "sections":
        p = cc.run_tool([cc.find_tool("readelf"), "-SW", str(so)], cwd=session.session_dir, timeout=timeout_sec)
        return ToolExecResult(p.returncode == 0, p.stdout, None if p.returncode == 0 else p.stderr[-500:], {"mode": "sections"})

    if mode == "symbols":
        p = cc.run_tool([cc.find_tool("nm"), "-D", str(so)], cwd=session.session_dir, timeout=timeout_sec)
        return ToolExecResult(p.returncode == 0, p.stdout, None if p.returncode == 0 else p.stderr[-500:], {"mode": "symbols"})

    if mode == "rodata":
        sec = str(arguments.get("section", ".rodata")).strip()
        if not _SECTION_NAME_RE.match(sec):
            return ToolExecResult(False, "", f"invalid section name: {sec!r}")
        p = cc.run_tool([cc.find_tool("objdump"), "-s", "-j", sec, str(so)], cwd=session.session_dir, timeout=timeout_sec)
        return ToolExecResult(True, p.stdout or f"(section {sec} is empty or absent)", None, {"mode": "rodata", "section": sec})

    if mode == "summary":
        summary = {
            "difficulty_tier": session.difficulty_tier,
            "time_budget_sec": round(session.time_budget_sec, 3),
            "remaining_sec": round(session.remaining_sec(), 3),
            "text_bytes": session.obf_metrics.text_bytes,
            "rodata_bytes": session.obf_metrics.rodata_bytes,
            "instruction_count": session.obf_metrics.instruction_count,
            "basic_block_count": session.obf_metrics.basic_block_count,
            "disassembly_sha256": session.disasm_sha256,
            "files": session.workspace_files(),
            "best_draft_status": session.best_draft_status,
        }
        return ToolExecResult(True, json.dumps(summary, indent=2), metadata={"mode": "summary"})

    if mode in ("notes", "draft"):
        fname = "notes.md" if mode == "notes" else "draft.c"
        content = session.read_scratch_file(fname)
        if content is None:
            return ToolExecResult(True, f"({fname} does not exist yet)", metadata={"mode": mode, "exists": False})
        lines = content.splitlines()
        sliced = lines[offset : offset + max_lines]
        return ToolExecResult(True, "\n".join(sliced), metadata={"mode": mode, "exists": True, "total_lines": len(lines)})

    r2_bin = shutil.which("radare2") or shutil.which("r2")
    if mode in ("cfg", "decompile"):
        if r2_bin:
            if mode == "cfg":
                r2_cmd = "s sym.target_fn; af; agj"
                decompiler_used = "radare2_agj"
            elif _has_r2ghidra(r2_bin):
                r2_cmd = "s sym.target_fn; af; pdg"
                decompiler_used = "r2ghidra"
            else:
                r2_cmd = "s sym.target_fn; af; pdc"
                decompiler_used = "r2_pdc"
            try:
                p = cc.run_tool(
                    [
                        r2_bin, "-q", "-2",
                        "-e", "cfg.sandbox=true",
                        "-e", "bin.relocs=false",
                        "-e", "scr.color=0",
                        "-e", "anal.timeout=3",
                        "-c", r2_cmd,
                        so.name,
                    ],
                    cwd=session.session_dir,
                    timeout=timeout_sec,
                    mem_mb=1024,
                )
                out = p.stdout.strip()
                if out:
                    lines = out.splitlines()
                    sliced = lines[offset : offset + max_lines]
                    return ToolExecResult(
                        True, "\n".join(sliced),
                        metadata={"mode": mode, "backend": decompiler_used, "total_lines": len(lines)},
                    )
            except cc.ToolError as e:
                return ToolExecResult(False, "", f"radare2 failed: {e}", {"mode": mode})

        # Clean fallback to objdump-based disassembly/CFG summary when r2 output is unavailable
        lines = session.disasm.splitlines()
        blocks = [ln for ln in lines if ln.endswith(":") or re.match(r"^\s+j\w+\s+", ln)]
        fallback = "\n".join((blocks if mode == "cfg" else lines)[offset : offset + max_lines])
        return ToolExecResult(True, fallback, metadata={"mode": mode, "backend": "objdump_fallback"})

    return ToolExecResult(
        False, "",
        f"unsupported inspect_binary mode {mode!r}; expected one of disasm, cfg, sections, rodata, symbols, decompile, summary, notes, draft",
    )


@RED_TOOL_REGISTRY.register("run_python_analysis", overwrite=True)
def tool_run_python_analysis(session: RedSession, arguments: dict[str, Any], timeout_sec: float) -> ToolExecResult:
    """Execute a bounded Python analysis script in a kernel seccomp-bpf + rlimit child process."""
    script = arguments.get("script")
    if script is None:
        script = arguments.get("code")
    if not isinstance(script, str) or not script.strip():
        return ToolExecResult(False, "", "run_python_analysis requires a non-empty 'script' string.")
    if len(script.encode("utf-8", "replace")) > MAX_PYTHON_SCRIPT_BYTES:
        return ToolExecResult(False, "", f"script exceeds {MAX_PYTHON_SCRIPT_BYTES} byte limit.")

    no_seccomp = os.environ.get("OBF_RE_RL_SANDBOX_NO_SECCOMP") == "1"
    seccomp_so = None if no_seccomp else build_py_seccomp_helper()
    if not no_seccomp and seccomp_so is None:
        return ToolExecResult(False, "", "python seccomp helper unavailable")

    mem_mb = PY_SANDBOX_MEM_MB if "unicorn" in script else 512
    payload = json.dumps({
        "script": script,
        "session_dir": str(session.session_dir),
        "timeout_sec": timeout_sec,
        "mem_mb": mem_mb,
        "seccomp_so": str(seccomp_so) if seccomp_so else None,
        "no_seccomp": no_seccomp,
        "max_scratch_bytes": MAX_SCRATCH_FILE_BYTES,
    })

    # Dedicated pipe so child can flush bounded edits to notes.md / draft.c under seccomp-bpf
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)

    # Clean minimal environment: no secrets, no host paths beyond Python runtime
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LC_ALL": "C",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": "/nonexistent",
        "_OBF_WS_FD": str(w_fd),
    }

    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", _PY_SANDBOX_BOOTSTRAP],
            cwd=session.session_dir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            close_fds=True,
            pass_fds=(w_fd,),
            start_new_session=True,
        )
    except OSError as e:
        os.close(r_fd)
        os.close(w_fd)
        return ToolExecResult(False, "", f"failed to launch python sandbox: {e}")
    finally:
        with contextlib.suppress(OSError):
            os.close(w_fd)

    scratch_chunks: list[bytes] = []
    max_pipe_bytes = MAX_SCRATCH_FILE_BYTES * 2 + 4096

    def _drain_scratch_pipe() -> None:
        total = 0
        try:
            while True:
                chunk = os.read(r_fd, 16384)
                if not chunk:
                    break
                if total < max_pipe_bytes:
                    scratch_chunks.append(chunk[: max_pipe_bytes - total])
                    total += len(chunk)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                os.close(r_fd)

    reader = threading.Thread(target=_drain_scratch_pipe, daemon=True)
    reader.start()

    timed_out = False
    try:
        out, err = proc.communicate(payload, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        reader.join(timeout=1.0)

    rc = proc.returncode
    if timed_out or (rc is not None and rc < 0 and -rc in (signal.SIGKILL, signal.SIGXCPU)):
        return ToolExecResult(
            False, out, f"python analysis exceeded timeout/CPU limit ({timeout_sec:.1f}s)",
            metadata={"timed_out": True, "returncode": rc},
        )
    if rc != 0:
        err_msg = (err.strip() or f"python sandbox exited with code {rc}")[-2000:]
        return ToolExecResult(False, out, err_msg, metadata={"returncode": rc})

    updated_files: list[str] = []
    raw_scratch = b"".join(scratch_chunks)
    if raw_scratch:
        try:
            updates = json.loads(raw_scratch.decode("utf-8", "replace"))
            if isinstance(updates, dict):
                for fname, content in updates.items():
                    if fname in WRITABLE_SCRATCH_FILES and isinstance(content, str):
                        session.write_scratch_file(fname, content)
                        updated_files.append(fname)
        except (ValueError, OSError):
            pass

    combined = out if not err.strip() else (out + ("\n[stderr]\n" + err if out else err))
    return ToolExecResult(
        True,
        combined,
        metadata={
            "returncode": 0,
            "seccomp": not no_seccomp,
            "updated_files": updated_files,
            "workspace_files": session.workspace_files(),
        },
    )


@RED_TOOL_REGISTRY.register("probe_emulate", overwrite=True)
def tool_probe_emulate(session: RedSession, arguments: dict[str, Any], timeout_sec: float) -> ToolExecResult:
    """Safely probe ``target_fn`` inside ``libobf.so`` on bounded user-supplied inputs."""
    mode = str(arguments.get("mode", "runner")).strip().lower()
    if mode == "unicorn":
        raw_args = arguments.get("args", arguments.get("reg_args", [0, 0]))
        if isinstance(raw_args, dict):
            order = ("rdi", "rsi", "rdx", "rcx", "r8", "r9")
            reg_args = [int(raw_args.get(k, 0)) for k in order]
        elif isinstance(raw_args, list):
            reg_args = [int(v) for v in raw_args[:6]]
        else:
            return ToolExecResult(False, "", "unicorn mode expects 'args' as list of ints or {rdi,rsi,...} dict")
        max_insns = max(1, min(50_000, int(arguments.get("max_insns", 50_000))))
        ok, out, err = _run_unicorn_emulate(session.libobf_path, reg_args, timeout_sec, max_insns=max_insns)
        return ToolExecResult(ok, out, err, metadata={"mode": "unicorn"})

    try:
        raw_inputs = _parse_probe_inputs(arguments, session.task)
    except ValueError as e:
        return ToolExecResult(False, "", str(e))

    if not session.task.driver_c_code:
        return ToolExecResult(False, "", f"task {session.task.task_id} has no driver_c_code")

    runner = sb.build_runner(session.task.abi_header, session.task.driver_c_code)
    sbx = sb.get_sandbox(session.sandbox_name)
    res = sbx.run(session.libobf_path, runner, raw_inputs, timeout=timeout_sec)
    if not res.ok:
        return ToolExecResult(False, "", f"probe execution failed ({res.status}): {res.detail}", metadata={"status": res.status})

    pairs = [
        {"index": i, "input_hex": inp.hex(), "output_hex": out.hex(), "output_len": len(out)}
        for i, (inp, out) in enumerate(zip(raw_inputs, res.outputs, strict=False))
    ]
    return ToolExecResult(
        True,
        json.dumps({"mode": "runner", "probes": pairs}, indent=2),
        metadata={"mode": "runner", "count": len(pairs)},
    )


@RED_TOOL_REGISTRY.register("compile_and_check_c", overwrite=True)
def tool_compile_and_check_c(session: RedSession, arguments: dict[str, Any], timeout_sec: float) -> ToolExecResult:
    """Compile a draft C candidate (-O2 + anti-cheat) and compare ONLY against ``libobf.so``."""
    c_code = arguments.get("c_code")
    if c_code is None:
        c_code = arguments.get("code")
    if (c_code is None or (isinstance(c_code, str) and not c_code.strip())) and session.read_scratch_file("draft.c"):
        c_code = session.read_scratch_file("draft.c")
    if not isinstance(c_code, str) or not c_code.strip():
        return ToolExecResult(False, "", "compile_and_check_c requires non-empty 'c_code' (or existing draft.c).")

    # Persist latest candidate to session workstation draft.c
    session.write_scratch_file("draft.c", c_code)

    tc = cc.get_toolchain("x86_64_clang")
    ac = scoring.static_anticheat(
        c_code,
        session.task.abi_header,
        tc,
        "red",
        orig_rodata_bytes=session.orig_rodata_bytes,
        obf_text_bytes=session.obf_text_bytes,
    )
    if not ac.passed:
        if session.best_draft_c is None:
            session.best_draft_status = "anti_cheat_failed"
        return ToolExecResult(
            False,
            json.dumps(
                {
                    "compiled": False,
                    "anti_cheat_passed": False,
                    "violations": ac.violations[:4],
                },
                indent=2,
            ),
            "anti_cheat violation: " + "; ".join(ac.violations[:4]),
            metadata={"compiled": False, "anti_cheat_passed": False},
        )

    comp = tc.compile_shared(c_code, session.task.abi_header, timeout=max(timeout_sec, 15.0))
    if not comp.ok or comp.so_path is None:
        diag = comp.stderr.strip()[-2000:]
        if session.best_draft_c is None:
            session.best_draft_status = "compiles=no"
        return ToolExecResult(
            False,
            json.dumps(
                {
                    "compiled": False,
                    "category": comp.category,
                    "compiler_stderr": diag,
                },
                indent=2,
            ),
            f"compile failed ({comp.category}): {diag[-1200:]}",
            metadata={"compiled": False, "category": comp.category},
        )

    compiler_warnings = comp.stderr.strip()[-1500:]
    try:
        art_ac = scoring.run_anticheat(
            scoring.AntiCheatContext(
                c_code,
                session.task.abi_header,
                tc,
                "red",
                artifact=comp,
                orig_rodata_bytes=session.orig_rodata_bytes,
                obf_text_bytes=session.obf_text_bytes,
            ),
            ("artifact_imports", "rodata_bloat_guard"),
        )
        if not art_ac.passed:
            return ToolExecResult(
                False,
                json.dumps(
                    {
                        "compiled": True,
                        "anti_cheat_passed": False,
                        "violations": art_ac.violations[:3],
                    },
                    indent=2,
                ),
                "anti_cheat artifact violation: " + "; ".join(art_ac.violations[:3]),
                metadata={"compiled": True, "anti_cheat_passed": False},
            )

        # Select ONLY Red-provided probe inputs or up to DEFAULT_CHECK_VISIBLE_VECTORS stratified visible vectors (NEVER hidden fuzz!)
        has_custom = any(
            k in arguments and arguments[k] is not None
            for k in ("probe_inputs", "inputs", "hex_inputs", "inputs_hex")
        )
        case_names: list[str] = []
        if has_custom:
            try:
                inputs = _parse_probe_inputs(arguments, session.task)
            except ValueError as e:
                return ToolExecResult(False, "", str(e))
            case_names = [""] * len(inputs)
        else:
            vis = _select_stratified_visible_cases(dh.visible_cases(session.task), DEFAULT_CHECK_VISIBLE_VECTORS)
            if vis:
                inputs = [c.data for c in vis]
                case_names = [c.name for c in vis]
            else:
                inputs = [b""]
                case_names = ["empty"]

        if not session.task.driver_c_code:
            return ToolExecResult(False, "", f"task {session.task.task_id} has no driver_c_code")

        runner = sb.build_runner(session.task.abi_header, session.task.driver_c_code)
        sbx = sb.get_sandbox(session.sandbox_name)
        obf_run = sbx.run(session.libobf_path, runner, inputs, timeout=timeout_sec)
        if not obf_run.ok:
            return ToolExecResult(
                False,
                "",
                f"libobf execution failed ({obf_run.status}): {obf_run.detail}",
                metadata={"compiled": True, "status": obf_run.status},
            )
        cand_run = sbx.run(comp.so_path, runner, inputs, timeout=timeout_sec)

        cand_metrics = tc.static_metrics(c_code, comp.so_path)
        comp_ratio = session.obf_metrics.text_bytes / max(1, cand_metrics.text_bytes)

        if not cand_run.ok:
            if session.best_draft_c is None:
                session.best_draft_status = f"compiles=yes, runtime={cand_run.status}"
            return ToolExecResult(
                False,
                json.dumps({
                    "compiled": True,
                    "compiler_warnings": compiler_warnings,
                    "candidate_text_bytes": cand_metrics.text_bytes,
                    "obf_text_bytes": session.obf_metrics.text_bytes,
                    "compression_ratio": round(comp_ratio, 3),
                    "runtime_status": cand_run.status,
                }, indent=2),
                f"draft execution failed ({cand_run.status}): {cand_run.detail}",
                metadata={"compiled": True, "status": cand_run.status},
            )

        matched = 0
        cases_out: list[dict[str, Any]] = []
        mismatch_summaries: list[str] = []
        for i, inp in enumerate(inputs):
            exp = obf_run.outputs[i] if i < len(obf_run.outputs) else b""
            got = cand_run.outputs[i] if i < len(cand_run.outputs) else b""
            same = (exp == got)
            if same:
                matched += 1
                entry: dict[str, Any] = {"index": i, "matched": True, "input_hex": inp.hex()[:48]}
            else:
                mismatch_summaries.append(
                    f"Mismatch on input #{i} (in=0x{inp.hex()[:32]}): "
                    f"libobf returned 0x{exp.hex()[:48]}, your draft returned 0x{got.hex()[:48]}"
                )
                entry = {
                    "index": i,
                    "matched": False,
                    "input_hex": inp.hex()[:64],
                    "obf_output_hex": exp.hex()[:64],
                    "draft_output_hex": got.hex()[:64],
                }
            if case_names[i]:
                entry["name"] = case_names[i]
            cases_out.append(entry)

        total_checked = len(inputs)
        match_ratio = matched / max(1, total_checked)
        if (
            match_ratio > session.best_draft_match_ratio
            or (
                match_ratio == session.best_draft_match_ratio
                and comp_ratio >= session.best_draft_compression
            )
        ):
            session.best_draft_c = c_code
            session.best_draft_match_ratio = match_ratio
            session.best_draft_compression = comp_ratio
            session.best_draft_status = (
                f"compiles=yes, local_diff={matched}/{total_checked} match, "
                f"text={cand_metrics.text_bytes}B ({comp_ratio:.2f}x)"
            )

        diff_summary = (
            f"{matched}/{total_checked} match"
            if not mismatch_summaries
            else f"{matched}/{total_checked} match — {mismatch_summaries[0]}"
        )
        all_matched = total_checked > 0 and matched == total_checked
        report = {
            "compiled": True,
            "anti_cheat_passed": True,
            "compiler_warnings": compiler_warnings,
            "matched": matched,
            "total_checked": total_checked,
            "all_matched": all_matched,
            "diff_summary": diff_summary,
            "mismatch_summaries": mismatch_summaries[:4],
            "candidate_text_bytes": cand_metrics.text_bytes,
            "candidate_rodata_bytes": cand_metrics.rodata_bytes,
            "candidate_basic_blocks": cand_metrics.basic_block_count,
            "obf_text_bytes": session.obf_metrics.text_bytes,
            "compression_ratio": round(comp_ratio, 3),
            "saved_to": "draft.c",
            "cases": cases_out,
        }
        return ToolExecResult(
            True,
            json.dumps(report, indent=2),
            metadata={
                "compiled": True,
                "matched": matched,
                "total": total_checked,
                "all_matched": all_matched,
                "compression_ratio": round(comp_ratio, 3),
                "diff_summary": diff_summary,
            },
        )
    finally:
        comp.cleanup()


@RED_TOOL_REGISTRY.register("submit_final_c", overwrite=True)
def tool_submit_final_c_placeholder(session: RedSession, arguments: dict[str, Any], timeout_sec: float) -> ToolExecResult:
    """Handled directly by :meth:`RedReToolSandbox.call_tool` -> :meth:`submit_session`."""
    return ToolExecResult(False, "", "submit_final_c must be invoked via RedReToolSandbox")


# ---------------------------------------------------------------------------
# RedReToolSandbox manager (`SANDBOX_REGISTRY["red_re_tool_sandbox"]`)
# ---------------------------------------------------------------------------


@SANDBOX_REGISTRY.register("red_re_tool_sandbox", overwrite=True)
class RedReToolSandbox(sb.SandboxBackend):
    """Manages ephemeral offline Red multi-turn tool sessions with wall-clock deadline & TTL cleanup.

    Also implements :class:`SandboxBackend` (delegating ``run()`` to
    ``seccomp_rlimit``) so configs setting ``sandbox_backend: red_re_tool_sandbox``
    work seamlessly across both ``/v1/session/red/*`` and ``/v1/verify/*``.
    """

    name = "red_re_tool_sandbox"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, RedSession] = {}
        self._exec_sandbox = sb.SeccompRlimitSandbox()
        atexit.register(self.cleanup_all)

    def run(
        self,
        so_path: Path,
        runner: Path,
        inputs: list[bytes],
        *,
        timeout: float = 5.0,
        bench_reps: int = 0,
        sanitize: bool = False,
        mem_mb: int = 512,
        threads: int = 1,
        reps: int = 1,
        tsan: bool = False,
    ) -> sb.SandboxResult:
        return self._exec_sandbox.run(
            so_path,
            runner,
            inputs,
            timeout=timeout,
            bench_reps=bench_reps,
            sanitize=sanitize,
            mem_mb=mem_mb,
            threads=threads,
            reps=reps,
            tsan=tsan,
        )

    def describe(self) -> str:
        no_sc = os.environ.get("OBF_RE_RL_SANDBOX_NO_SECCOMP") == "1"
        return "red_re_tool_sandbox" + ("(DEGRADED: seccomp disabled)" if no_sc else "")

    def sweep_expired(self) -> int:
        """Destroy any sessions past their TTL so ``/tmp`` never leaks."""
        now = time.monotonic()
        expired: list[RedSession] = []
        with self._lock:
            for sid, sess in list(self._sessions.items()):
                if now >= sess.expires_at or sess.closed:
                    expired.append(self._sessions.pop(sid))
        for sess in expired:
            sess.cleanup()
        return len(expired)

    def cleanup_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.cleanup()

    def active_session_count(self) -> int:
        self.sweep_expired()
        with self._lock:
            return len(self._sessions)

    @staticmethod
    def _timing_kwargs(sess: RedSession, now: float | None = None) -> dict[str, Any]:
        cur = time.monotonic() if now is None else now
        return {
            "difficulty_tier": sess.difficulty_tier,
            "time_budget_sec": round(sess.time_budget_sec, 3),
            "elapsed_sec": round(sess.elapsed_sec(cur), 4),
            "remaining_sec": round(sess.remaining_sec(cur), 3),
            "submit_grace_sec": round(sess.submit_grace_sec, 3),
            "in_grace_window": sess.is_in_submit_grace(cur),
            "time_expired": sess.is_time_expired(cur),
            "workspace_files": sess.workspace_files(),
            "best_draft_status": sess.best_draft_status,
        }

    def _compile_obf_binary(self, req: P.StartRedSessionRequest) -> tuple[cc.CompileResult, str, cc.Toolchain]:
        """Compile the target binary to present to Red as stripped ``libobf.so``."""
        sub = req.blue_submission
        pass_pipeline = req.pass_pipeline or (sub.pass_pipeline if sub is not None else None)

        tc_name = req.toolchain
        if not tc_name and pass_pipeline is not None:
            tc_name = pass_pipeline.toolchain or "x86_64_clang18_obfpass"
        elif not tc_name and sub is not None and sub.toolchain:
            tc_name = sub.toolchain
        tc = cc.get_toolchain(tc_name or "x86_64_clang")

        if sub is not None and sub.c_code.strip():
            src = sub.c_code
            extra_flags = list(sub.compiler_flags)
        else:
            src = req.task.ground_truth_c_code
            extra_flags = list(sub.compiler_flags) if sub is not None else []

        comp = tc.compile_shared(src, req.task.abi_header, extra_flags=extra_flags, pass_pipeline=pass_pipeline)
        if not comp.ok or comp.so_path is None:
            raise ValueError(f"failed to compile target libobf.so ({comp.category}): {comp.stderr[-500:]}")
        return comp, src, tc

    def start_session(self, req: P.StartRedSessionRequest) -> P.StartRedSessionResponse:
        self.sweep_expired()
        comp, obf_src, tc = self._compile_obf_binary(req)
        session_id = uuid.uuid4().hex[:16]
        sess_dir = Path(tempfile.mkdtemp(prefix=f"red_sess_{session_id}_"))
        try:
            sess_dir.chmod(0o755)
            libobf_path = sess_dir / "libobf.so"
            abi_path = sess_dir / "abi.h"
            assert comp.so_path is not None
            shutil.copy2(comp.so_path, libobf_path)

            # Strip any extra comment/note sections so compiler/build metadata never leaks
            objcopy = shutil.which("objcopy")
            if objcopy:
                cc.run_tool(
                    [objcopy, "--remove-section=.comment", "--remove-section=.note.gnu.build-id", str(libobf_path)],
                    cwd=sess_dir, timeout=10,
                )
            libobf_path.chmod(0o555)
            abi_path.write_text(req.task.abi_header, encoding="utf-8")
            abi_path.chmod(0o444)

            obf_metrics = tc.static_metrics(obf_src, libobf_path)
            disasm = tc.disassemble(libobf_path)
            obf_text_bytes = tc.section_bytes(libobf_path, ".text")
            orig_so = dh.orig_shared_object(req.task, tc)
            orig_rodata = tc.rodata_size(orig_so)
            orig_text_len = max(1, len(tc.section_bytes(orig_so, ".text")))
        except Exception:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise
        finally:
            comp.cleanup()

        all_tools = RED_TOOL_REGISTRY.list_names()
        if req.allowed_tools is not None:
            allowed = [t for t in req.allowed_tools if t in RED_TOOL_REGISTRY]
        else:
            allowed = all_tools

        exec_sandbox_name = (
            "seccomp_rlimit"
            if req.sandbox_backend in (None, "", "red_re_tool_sandbox")
            else req.sandbox_backend
        )

        disasm_lines = disasm.splitlines()
        size_ratio = (
            float(req.blue_verification.size_ratio)
            if (req.blue_verification is not None and req.blue_verification.size_ratio is not None)
            else float(obf_metrics.text_bytes) / float(orig_text_len)
        )
        difficulty_tier, time_budget_sec = P.estimate_task_time_budget(
            obf_metrics,
            disasm_lines=len(disasm_lines),
            size_ratio=size_ratio,
            explicit_time_budget_sec=req.time_budget_sec,
            explicit_difficulty=req.difficulty_tier,
            policy=req.time_budget_policy,
        )
        if "submit_grace_sec" in req.model_fields_set:
            submit_grace_sec = float(req.submit_grace_sec)
        elif req.time_budget_policy is not None:
            submit_grace_sec = float(req.time_budget_policy.submit_grace_sec)
        else:
            submit_grace_sec = float(req.submit_grace_sec)

        now_mono = time.monotonic()
        now_unix = time.time()
        deadline_at = now_mono + time_budget_sec
        submit_deadline_at = deadline_at + submit_grace_sec

        ttl_sec = float(
            req.session_ttl_sec if req.session_ttl_sec is not None else DEFAULT_SESSION_TTL_SEC
        )
        # Auto-extend default reaper TTL if caller explicitly asked for a larger wall-clock budget,
        # while strictly honoring any explicit small session_ttl_sec (e.g. TTL expiration tests).
        if "session_ttl_sec" not in req.model_fields_set:
            ttl_sec = max(ttl_sec, time_budget_sec + submit_grace_sec + 60.0)

        sess = RedSession(
            session_id=session_id,
            task=req.task,
            session_dir=sess_dir,
            libobf_path=libobf_path,
            abi_path=abi_path,
            obf_metrics=obf_metrics,
            disasm=disasm,
            disasm_sha256=obf_metrics.sha256,
            obf_text_bytes=obf_text_bytes,
            orig_rodata_bytes=orig_rodata,
            toolchain_name=tc.name,
            sandbox_name=exec_sandbox_name,
            enable_sanitizers=req.enable_sanitizers,
            blue_verification=req.blue_verification,
            max_steps=req.max_steps,
            probe_budget=req.probe_budget,
            remaining_probes=req.probe_budget,
            tool_timeout_sec=req.tool_timeout_sec,
            expires_at=now_mono + ttl_sec,
            allowed_tools=allowed,
            difficulty_tier=difficulty_tier,
            time_budget_sec=time_budget_sec,
            submit_grace_sec=submit_grace_sec,
            started_at=now_mono,
            deadline_at=deadline_at,
            submit_deadline_at=submit_deadline_at,
            started_at_unix=now_unix,
            deadline_at_unix=now_unix + time_budget_sec,
            episode_id=req.episode_id,
            model_id=req.model_id,
        )
        with self._lock:
            self._sessions[session_id] = sess

        preview = "\n".join(disasm_lines[:MAX_PREVIEW_LINES])
        if len(disasm_lines) > MAX_PREVIEW_LINES:
            preview += f"\n# ... ({len(disasm_lines) - MAX_PREVIEW_LINES} more lines; use inspect_binary)"

        vis_samples = [v.inputs["hex"][:48] for v in req.task.test_vectors[:2] if isinstance(v.inputs.get("hex"), str)]
        ws_files = sess.workspace_files()
        initial_summary = (
            f"Target: {req.task.task_id} ({req.task.target_arch}) | "
            f"difficulty={difficulty_tier.upper()} | time_budget={time_budget_sec:.0f}s (+{submit_grace_sec:.0f}s grace) | "
            f".text={obf_metrics.text_bytes}B (ratio={size_ratio:.2f}x), .rodata={obf_metrics.rodata_bytes}B, "
            f"insns={obf_metrics.instruction_count}, basic_blocks={obf_metrics.basic_block_count}, disasm_lines={len(disasm_lines)} | "
            f"safety_max_steps={req.max_steps}, probe_budget={req.probe_budget} | "
            f"workspace files: {', '.join(ws_files)} (writable scratch: notes.md, draft.c) | "
            f"sample input hex frames: {vis_samples}"
        )
        return P.StartRedSessionResponse(
            session_id=session_id,
            task_id=req.task.task_id,
            abi_header=req.task.abi_header,
            available_tools=allowed,
            max_steps=req.max_steps,
            probe_budget=req.probe_budget,
            difficulty_tier=difficulty_tier,
            time_budget_sec=round(time_budget_sec, 3),
            submit_grace_sec=round(submit_grace_sec, 3),
            elapsed_sec=0.0,
            remaining_sec=round(time_budget_sec, 3),
            started_at_unix=round(now_unix, 3),
            deadline_at_unix=round(now_unix + time_budget_sec, 3),
            workspace_files=ws_files,
            initial_summary=initial_summary,
            obfuscated_metrics=obf_metrics,
            obfuscated_disassembly_preview=preview,
            obfuscated_disassembly_sha256=obf_metrics.sha256,
            metadata={
                "toolchain": tc.name,
                "disasm_lines": len(disasm_lines),
                "size_ratio": round(size_ratio, 3),
                "session_ttl_sec": ttl_sec,
                "difficulty_tier": difficulty_tier,
                "time_budget_sec": round(time_budget_sec, 3),
                "submit_grace_sec": round(submit_grace_sec, 3),
            },
        )

    def _get_session(self, session_id: str) -> RedSession:
        self.sweep_expired()
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None or sess.closed:
                raise KeyError(f"Unknown or expired Red session: {session_id!r}")
            return sess

    def call_tool(self, req: P.RedToolCallRequest) -> P.RedToolCallResponse:
        sess = self._get_session(req.session_id)
        tool_name = req.tool_name.strip()

        if tool_name not in RED_TOOL_REGISTRY:
            available = (
                sorted(sess.allowed_tools)
                if sess.allowed_tools
                else sorted(RED_TOOL_REGISTRY.list_names())
            )
            return P.RedToolCallResponse(
                session_id=sess.session_id,
                tool_name=tool_name,
                ok=False,
                error=f"Unknown tool {tool_name!r}. Available tools: {', '.join(available)}",
                step_index=sess.step_index,
                remaining_steps=max(0, sess.max_steps - sess.step_index),
                remaining_probes=sess.remaining_probes,
                **self._timing_kwargs(sess),
            )
        if tool_name not in sess.allowed_tools:
            return P.RedToolCallResponse(
                session_id=sess.session_id,
                tool_name=tool_name,
                ok=False,
                error=f"tool {tool_name!r} is not enabled for this session",
                step_index=sess.step_index,
                remaining_steps=max(0, sess.max_steps - sess.step_index),
                remaining_probes=sess.remaining_probes,
                **self._timing_kwargs(sess),
            )

        # Allow submit_final_c via /v1/session/red/tool as well as /v1/session/red/submit
        # (explicitly permitted during the +submit_grace_sec grace window after deadline!)
        if tool_name == "submit_final_c":
            c_code = req.arguments.get("recovered_c_code") or req.arguments.get("c_code") or ""
            now_sub = time.monotonic()
            timing = self._timing_kwargs(sess, now_sub)
            sub_res = self.submit_session(
                P.SubmitRedSessionRequest(
                    session_id=sess.session_id,
                    recovered_c_code=str(c_code),
                    episode_id=sess.episode_id,
                    model_id=sess.model_id,
                )
            )
            out_txt, truncated = _truncate(sub_res.model_dump_json(indent=2))
            return P.RedToolCallResponse(
                session_id=sess.session_id,
                tool_name=tool_name,
                ok=sub_res.verification.passed,
                output=out_txt,
                error=None if sub_res.verification.passed else sub_res.verification.failure_detail,
                elapsed_ms=sub_res.verification.wall_time_ms,
                step_index=sess.step_index,
                remaining_steps=0,
                remaining_probes=sess.remaining_probes,
                tool_cost=0.0,
                truncated=truncated,
                metadata={"submitted": True, "passed": sub_res.verification.passed},
                **timing,
            )

        # Enforce wall-clock deadline, safety step cap, and probe budget atomically
        with self._lock:
            if sess.closed:
                raise KeyError(f"Red session {sess.session_id!r} is already closed.")
            now = time.monotonic()
            if sess.is_time_expired(now):
                grace_left = max(0.0, sess.submit_deadline_at - now)
                return P.RedToolCallResponse(
                    session_id=sess.session_id,
                    tool_name=tool_name,
                    ok=False,
                    error=(
                        f"wall-clock time_budget ({sess.time_budget_sec:.1f}s) expired "
                        f"(elapsed {sess.elapsed_sec(now):.1f}s); no new analysis tool calls allowed — "
                        f"submit final C via submit_final_c immediately (grace window: {grace_left:.1f}s left)"
                    ),
                    step_index=sess.step_index,
                    remaining_steps=max(0, sess.max_steps - sess.step_index),
                    remaining_probes=sess.remaining_probes,
                    **self._timing_kwargs(sess, now),
                )
            if sess.step_index >= sess.max_steps:
                return P.RedToolCallResponse(
                    session_id=sess.session_id,
                    tool_name=tool_name,
                    ok=False,
                    error=f"max_steps budget ({sess.max_steps}) exhausted; submit final C via submit_final_c",
                    step_index=sess.step_index,
                    remaining_steps=0,
                    remaining_probes=sess.remaining_probes,
                    **self._timing_kwargs(sess, now),
                )
            if tool_name == "probe_emulate" and sess.remaining_probes <= 0:
                return P.RedToolCallResponse(
                    session_id=sess.session_id,
                    tool_name=tool_name,
                    ok=False,
                    error=f"probe_budget ({sess.probe_budget}) exhausted",
                    step_index=sess.step_index,
                    remaining_steps=max(0, sess.max_steps - sess.step_index),
                    remaining_probes=0,
                    **self._timing_kwargs(sess, now),
                )
            sess.step_index += 1
            if tool_name == "probe_emulate":
                sess.remaining_probes -= 1
            step_idx = sess.step_index
            rem_steps = max(0, sess.max_steps - sess.step_index)
            rem_probes = sess.remaining_probes
            rem_sec_before = sess.remaining_sec(now)

        timeout = float(req.timeout_sec if req.timeout_sec is not None else sess.tool_timeout_sec)
        if rem_sec_before > 0.0:
            timeout = min(timeout, max(0.5, rem_sec_before))

        t0 = time.perf_counter()
        handler = RED_TOOL_REGISTRY.get(tool_name)
        try:
            exec_res: ToolExecResult = handler(sess, req.arguments, timeout)
        except Exception as e:  # noqa: BLE001
            exec_res = ToolExecResult(False, "", f"{type(e).__name__}: {e}"[:500])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        now_after = time.monotonic()

        base_w = TOOL_COST_WEIGHTS.get(tool_name, 0.25)
        step_cost = round(base_w + 0.05 * (elapsed_ms / 1000.0), 6)
        with self._lock:
            sess.total_tool_cost += step_cost
            timing = self._timing_kwargs(sess, now_after)
            sess.tool_trace.append({
                "step": step_idx,
                "tool_name": tool_name,
                "ok": exec_res.ok,
                "elapsed_ms": round(elapsed_ms, 2),
                "elapsed_sec": timing["elapsed_sec"],
                "remaining_sec": timing["remaining_sec"],
                "tool_cost": step_cost,
                "error": exec_res.error[:200] if exec_res.error else None,
            })

        out_str, truncated = _truncate(exec_res.output)
        return P.RedToolCallResponse(
            session_id=sess.session_id,
            tool_name=tool_name,
            ok=exec_res.ok,
            output=out_str,
            error=exec_res.error,
            elapsed_ms=elapsed_ms,
            step_index=step_idx,
            remaining_steps=rem_steps,
            remaining_probes=rem_probes,
            tool_cost=step_cost,
            truncated=truncated,
            metadata=exec_res.metadata,
            **timing,
        )

    def submit_session(self, req: P.SubmitRedSessionRequest) -> P.VerifyDeobfuscationResponse:
        self.sweep_expired()
        with self._lock:
            sess = self._sessions.pop(req.session_id, None)
            if sess is None or sess.closed:
                raise KeyError(f"Unknown or expired Red session: {req.session_id!r}")
            sess.closed = True

        now = time.monotonic()
        elapsed = round(sess.elapsed_sec(now), 4)
        remaining = round(sess.remaining_sec(now), 3)
        in_grace = sess.is_in_submit_grace(now)
        try:
            if sess.is_submit_expired(now):
                raise ValueError(
                    f"Red session {sess.session_id!r} exceeded wall-clock time_budget "
                    f"({sess.time_budget_sec:.1f}s) + submit grace window ({sess.submit_grace_sec:.1f}s); "
                    f"elapsed={elapsed:.1f}s"
                )
            sub = P.DeobfuscationSubmission(
                task_id=sess.task.task_id,
                episode_id=req.episode_id or sess.episode_id,
                model_id=req.model_id or sess.model_id,
                c_code=req.recovered_c_code,
                obfuscated_disassembly_sha256=sess.disasm_sha256,
                obfuscated_metrics=sess.obf_metrics,
                raw_response=req.raw_response,
                reasoning_trace=req.reasoning_trace,
                tool_steps=sess.step_index,
                tool_cost=round(sess.total_tool_cost, 6),
                tool_trace=list(sess.tool_trace),
                difficulty_tier=sess.difficulty_tier,
                time_budget_sec=round(sess.time_budget_sec, 3),
                elapsed_sec=elapsed,
                compaction_count=req.compaction_count,
                plugin_params=dict(req.plugin_params),
                metadata={
                    **req.metadata,
                    "agentic_session": True,
                    "session_id": sess.session_id,
                    "difficulty_tier": sess.difficulty_tier,
                    "time_budget_sec": round(sess.time_budget_sec, 3),
                    "elapsed_sec": elapsed,
                    "remaining_sec": remaining,
                    "in_grace_window": in_grace,
                    "auto_submitted": req.auto_submitted,
                },
            )
            vreq = P.VerifyDeobfuscationRequest(
                task=sess.task,
                submission=sub,
                blue_verification=sess.blue_verification,
                enable_sanitizers=sess.enable_sanitizers,
                timeout_sec=max(5.0, sess.tool_timeout_sec),
                plugin_params=dict(req.plugin_params),
            )
            return scoring.get_verifier().verify_deobfuscation(vreq, obf_text_bytes=sess.obf_text_bytes)
        finally:
            sess.cleanup()


_RED_SANDBOX: RedReToolSandbox | None = None


def get_red_sandbox() -> RedReToolSandbox:
    global _RED_SANDBOX
    if _RED_SANDBOX is None:
        _RED_SANDBOX = RedReToolSandbox()
    return _RED_SANDBOX


__all__ = [
    "DEFAULT_CHECK_VISIBLE_VECTORS",
    "DEFAULT_SESSION_TTL_SEC",
    "MAX_VECTORS_PER_PROBE",
    "RedReToolSandbox",
    "RedSession",
    "ToolExecResult",
    "TOOL_COST_WEIGHTS",
    "available_tools_report",
    "build_py_seccomp_helper",
    "get_red_sandbox",
]
