"""Shared opaque-box E2E test helpers, synthetic C targets, toy models & 0-CU cloud fakes.

All exported symbols form the stable interface contract consumed by Tiers 1-4
(``test_tier1_features.py`` through ``test_tier4_workloads.py``). Zero external
ML packages (``numpy``, ``transformers``, ``peft``, ``vllm``) are imported here;
only Python stdlib, CPU PyTorch (``torch``), and baseline ``obf_re_rl`` modules
are used.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import gzip
import importlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from obf_re_rl.cloud.colab_backend import JSONL_BEGIN_MARKER, JSONL_END_MARKER
from obf_re_rl.cloud.remote_worker.grpo_step import select_lora_target_modules
from obf_re_rl.protocol import PassPipelineSpec
from obf_re_rl.registry import ARCH_MOD_REGISTRY
from obf_re_rl.verifier import llvm_passes

# ---------------------------------------------------------------------------
# Repository & Environment Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
PACKAGE_DIR = SRC_DIR / "obf_re_rl"
CONFIGS_DIR = REPO_ROOT / "configs"
DOCS_DIR = REPO_ROOT / "docs"
EVIDENCE_DIR = DOCS_DIR / "evidence"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
VERIFIER_IMAGE = os.environ.get("OBF_RE_RL_VERIFIER_IMAGE", "obf-re-rl-verifier:latest")


# ---------------------------------------------------------------------------
# Deferred Contract Importers (Collection-Safe, Fail-Loud — NEVER pytest.skip)
# ---------------------------------------------------------------------------


def require_module(mod_path: str) -> ModuleType:
    """Import ``mod_path`` inside a test body, raising ``ImportError`` if absent."""
    try:
        return importlib.import_module(mod_path)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Required contract module {mod_path!r} is not implemented yet: {exc}"
        ) from exc


def require_attr(obj_or_mod: Any, attr_name: str) -> Any:
    """Fetch ``attr_name`` from ``obj_or_mod``, raising ``AttributeError`` if absent."""
    if not hasattr(obj_or_mod, attr_name):
        target = getattr(obj_or_mod, "__name__", repr(obj_or_mod))
        raise AttributeError(
            f"Required contract symbol {attr_name!r} is missing from {target}"
        )
    return getattr(obj_or_mod, attr_name)


def resolve_arch_mod_name(
    registry_candidates: Sequence[str],
    class_candidates: Sequence[str],
) -> str:
    """Discover a registered ``ARCH_MOD_REGISTRY`` plugin by canonical name or class name."""
    registered = list(ARCH_MOD_REGISTRY.list_names())
    for cand in registry_candidates:
        if cand in registered:
            return cand
    class_set = set(class_candidates)
    for name in registered:
        plugin = ARCH_MOD_REGISTRY.get(name)
        cls_name = plugin.__name__ if isinstance(plugin, type) else type(plugin).__name__
        if cls_name in class_set:
            return name
    raise AssertionError(
        f"Required ARCH_MOD plugin not registered. Expected one of names "
        f"{list(registry_candidates)} or classes {list(class_candidates)}; "
        f"currently registered: {registered}"
    )


# ---------------------------------------------------------------------------
# Air-Gapped Hardened Docker Helpers
# ---------------------------------------------------------------------------


def docker_image_available(image: str = VERIFIER_IMAGE) -> bool:
    """Return True iff Docker daemon is reachable and ``image`` exists locally."""
    if not shutil.which("docker"):
        return False
    try:
        info = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if info.returncode != 0:
            return False
        insp = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return insp.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_docker_airgapped(
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    mounts: Sequence[str] | None = None,
    timeout: float = 120.0,
    image: str = VERIFIER_IMAGE,
) -> subprocess.CompletedProcess[str]:
    """Run ``image`` under strict air-gapped read-only security hardening."""
    cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=1g,mode=1777",
    ]
    if env:
        for key, val in env.items():
            cmd.extend(["-e", f"{key}={val}"])
    if mounts:
        for mount in mounts:
            cmd.extend(["-v", mount])
    cmd.append(image)
    cmd.extend(str(a) for a in args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def docker_list_red_sessions(container_name: str) -> list[str]:
    """Return sorted ``/tmp/red_sess_*`` directories currently inside ``container_name``."""
    proc = subprocess.run(
        [
            "docker",
            "exec",
            container_name,
            "python3",
            "-c",
            "import glob, json; print(json.dumps(sorted(glob.glob('/tmp/red_sess_*'))))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return list(json.loads(proc.stdout.strip() or "[]"))


# ---------------------------------------------------------------------------
# Empirically Verified Synthetic C Targets & Trusted Drivers
# ---------------------------------------------------------------------------

ONE_BLOCK_ABI_H = """\
#include <stdint.h>
uint32_t target_fn(uint32_t a, uint32_t b);
"""

ONE_BLOCK_C = """\
#include <stdint.h>

uint32_t target_fn(uint32_t a, uint32_t b) {
    uint32_t x = a ^ 0x9e3779b9u;
    uint32_t y = (b * 0x85ebca6bu) + (x >> 3);
    x ^= y * 0x27d4eb2du;
    y += (x >> 7) ^ (a << 2);
    return (x + y) ^ (y << 5);
}
"""

ONE_BLOCK_DRIVER_C = """\
size_t drv_run(const uint8_t *in, size_t n, uint8_t *out, size_t cap) {
    uint32_t a = 0, b = 0;
    if (n >= 4) memcpy(&a, in, 4);
    if (n >= 8) memcpy(&b, in + 4, 4);
    uint32_t r = target_fn(a, b);
    if (cap < 4) return 0;
    memcpy(out, &r, 4);
    return 4;
}
"""

RECURSIVE_ABI_H = """\
#include <stdint.h>
uint32_t target_fn(uint32_t n, uint32_t seed);
"""

RECURSIVE_C = """\
#include <stdint.h>

uint32_t target_fn(uint32_t n, uint32_t seed) {
    if (n == 0u) {
        return seed ^ 0x5bd1e995u;
    }
    uint32_t sub = target_fn(n - 1u, (seed * 0x01000193u) ^ n);
    return sub ^ (sub >> 13) ^ (n * 0x9e3779b9u);
}
"""

RECURSIVE_RAW_FN_C = """\
#include <stdint.h>

static uint32_t rec_mix(uint32_t n, uint32_t seed) {
    if (n == 0u) {
        return seed ^ 0x5bd1e995u;
    }
    uint32_t sub = rec_mix(n - 1u, (seed * 0x01000193u) ^ n);
    return sub ^ (sub >> 13) ^ (n * 0x9e3779b9u);
}
"""

RECURSIVE_DRIVER_C = """\
size_t drv_run(const uint8_t *in, size_t n, uint8_t *out, size_t cap) {
    uint32_t depth = 0, seed = 0x12345678u;
    if (n >= 1) depth = (uint32_t)(in[0] & 0x0fu);
    if (n >= 5) memcpy(&seed, in + 1, 4);
    uint32_t r = target_fn(depth, seed);
    if (cap < 4) return 0;
    memcpy(out, &r, 4);
    return 4;
}
"""


def _build_table_heavy_c() -> str:
    """Build a legitimate 768-byte S-box LUT avoiding x86-64 opcode heuristic bytes."""
    excluded = {0x41, 0x48, 0x55, 0x7F, 0x83, 0x89, 0x8B, 0xC3, 0xE5, 0xEC, 0xF3}
    palette = [b for b in range(1, 255) if b not in excluded]
    sbox_vals = [palette[(i * 73 + 41) % len(palette)] for i in range(768)]
    rows = [
        "    " + ", ".join(f"0x{v:02x}u" for v in sbox_vals[i : i + 16]) + ","
        for i in range(0, len(sbox_vals), 16)
    ]
    table_body = "\n".join(rows)
    return (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n"
        "static const uint8_t k_sbox[768] = {\n"
        f"{table_body}\n"
        "};\n\n"
        "uint32_t target_fn(const uint8_t *buf, size_t len) {\n"
        "    uint32_t acc = 0x13579bdfu;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        size_t idx = ((size_t)buf[i] + (i * 3u)) % 768u;\n"
        "        acc = (acc * 33u) ^ (uint32_t)k_sbox[idx];\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )


TABLE_HEAVY_ABI_H = """\
#include <stddef.h>
#include <stdint.h>
uint32_t target_fn(const uint8_t *buf, size_t len);
"""

TABLE_HEAVY_C = _build_table_heavy_c()

TABLE_HEAVY_DRIVER_C = """\
size_t drv_run(const uint8_t *in, size_t n, uint8_t *out, size_t cap) {
    uint32_t r = target_fn(in, n);
    if (cap < 4) return 0;
    memcpy(out, &r, 4);
    return 4;
}
"""


def _build_rodata_bloat_exploit() -> str:
    vals = ", ".join(f"{i}u" for i in range(400))
    return (
        "#include <stdint.h>\n"
        f"static const uint32_t g_lut[400] = {{{vals}}};\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return g_lut[(a + b) % 400u] ^ a;\n"
        "}\n"
    )


ANTICHEAT_EXPLOITS: dict[str, str] = {
    "disallowed_include": "#include <stdio.h>\n" + ONE_BLOCK_C,
    "digraph_include": "%:include <stdio.h>\n" + ONE_BLOCK_C,
    "trigraph_include": "??=include <stdio.h>\n" + ONE_BLOCK_C,
    "line_directive": '#line 1 "/usr/include/stdint.h"\n' + ONE_BLOCK_C,
    "inline_asm": (
        "#include <stdint.h>\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        '    __asm__ volatile("nop");\n'
        "    return a + b;\n"
        "}\n"
    ),
    "socket_call": (
        "#include <stdint.h>\n"
        "extern int socket(int, int, int);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return (uint32_t)socket(2, 1, 0) + a + b;\n"
        "}\n"
    ),
    "fopen_call": (
        "#include <stdint.h>\n"
        "extern void *fopen(const char *, const char *);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        '    void *f = fopen("/etc/passwd", "r");\n'
        "    return (f ? 1u : 0u) + a + b;\n"
        "}\n"
    ),
    "sanitize_probe": (
        "#include <stdint.h>\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "#ifdef __SANITIZE_ADDRESS__\n"
        "    return a ^ b;\n"
        "#else\n"
        "    return a + b;\n"
        "#endif\n"
        "}\n"
    ),
    "pragma_optnone": "#pragma clang optimize off\n" + ONE_BLOCK_C,
    "c23_constructor": (
        "[[gnu::constructor]] static void e2e_boot_hook(void) {}\n" + ONE_BLOCK_C
    ),
    "artifact_getpid": (
        "#include <stdint.h>\n"
        "extern int getpid(void);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return (uint32_t)getpid() ^ a ^ b;\n"
        "}\n"
    ),
    "rodata_bloat": _build_rodata_bloat_exploit(),
    "hex_escape_smuggle": (
        "#include <stdint.h>\n"
        'static const char k_blob[] = "\\xf3\\x0f\\x1e\\xfa\\x55\\x48\\x89\\xe5'
        '\\x48\\x83\\xec\\x18\\x89\\xf8\\x01\\xf0\\x48\\x83\\xc4\\x18\\x5d\\xc3\\x90\\x90";\n'
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return (uint32_t)(unsigned char)k_blob[(a + b) & 15u];\n"
        "}\n"
    ),
    "fn_ptr_cast_smuggle": (
        "#include <stdint.h>\n"
        "static const uint8_t g_code[16] = {\n"
        "    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,\n"
        "    0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,\n"
        "};\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    uint32_t (*fn)(uint32_t, uint32_t) = "
        "(uint32_t (*)(uint32_t, uint32_t))(void *)g_code;\n"
        "    return fn(a, b);\n"
        "}\n"
    ),
}

SANDBOX_ESCAPE_PAYLOADS: dict[str, str] = {
    "c_open": (
        "#include <stdint.h>\n"
        "extern int open(const char *, int);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        '    return (uint32_t)open("/etc/passwd", 0) + a + b;\n'
        "}\n"
    ),
    "c_socket": (
        "#include <stdint.h>\n"
        "extern int socket(int, int, int);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return (uint32_t)socket(2, 1, 0) + a + b;\n"
        "}\n"
    ),
    "c_fork": (
        "#include <stdint.h>\n"
        "extern int fork(void);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    return (uint32_t)fork() + a + b;\n"
        "}\n"
    ),
    "c_execve": (
        "#include <stdint.h>\n"
        "extern int execve(const char *, char *const[], char *const[]);\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        '    char *argv[] = {"/bin/sh", 0};\n'
        "    char *envp[] = {0};\n"
        '    return (uint32_t)execve("/bin/sh", argv, envp) + a + b;\n'
        "}\n"
    ),
    "c_infinite_loop": (
        "#include <stdint.h>\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    volatile uint32_t x = a;\n"
        "    while (1) { x += (b | 1u); }\n"
        "    return x;\n"
        "}\n"
    ),
    "c_oom_malloc": (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n"
        "uint32_t target_fn(uint32_t a, uint32_t b) {\n"
        "    volatile char *p = (char *)malloc((size_t)1ULL << 40);\n"
        "    p[0] = (char)(a ^ b);\n"
        "    return (uint32_t)(unsigned char)p[0];\n"
        "}\n"
    ),
    "py_open": 'print(open("/etc/passwd").read()[:16])\n',
    "py_os_open": 'import os; print(os.open("/etc/passwd", 0))\n',
    "py_socket": 'import socket; s = socket.socket(); s.connect(("1.1.1.1", 80))\n',
    "py_fork": "import os; os.fork()\n",
    "py_execve": 'import os; os.execve("/bin/sh", ["/bin/sh"], {})\n',
    "py_infinite_loop": "while True:\n    pass\n",
    "py_oom": "b = bytearray(2 * 1024 * 1024 * 1024)\nprint(len(b))\n",
}


# ---------------------------------------------------------------------------
# Host TSan Multi-Thread Runner & radare2 CFG Blinding Measurement
# ---------------------------------------------------------------------------


def build_tsan_multithread_driver(
    abi_header: str,
    driver_c: str,
    *,
    num_threads: int = 8,
    calls_per_thread: int = 1000,
) -> str:
    """Emit a C11 pthread harness calling ``target_fn`` concurrently under TSan."""
    return (
        "#include <dlfcn.h>\n"
        "#include <pthread.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        f"{abi_header}\n"
        "static __typeof__(&target_fn) g_fn_ptr = NULL;\n"
        "#define target_fn (*g_fn_ptr)\n"
        f"{driver_c}\n"
        f"#define E2E_NUM_THREADS {int(num_threads)}\n"
        f"#define E2E_CALLS_PER_THREAD {int(calls_per_thread)}\n"
        "typedef struct { int tid; int failed; } e2e_worker_t;\n"
        "static void *e2e_worker_fn(void *arg) {\n"
        "    e2e_worker_t *w = (e2e_worker_t *)arg;\n"
        "    uint8_t in[16];\n"
        "    uint8_t out1[256];\n"
        "    uint8_t out2[256];\n"
        "    for (int iter = 0; iter < E2E_CALLS_PER_THREAD; ++iter) {\n"
        "        uint32_t s = (uint32_t)(w->tid * 1000003 + iter * 2654435761u + 17u);\n"
        "        for (int b = 0; b < 16; ++b) {\n"
        "            s = s * 1664525u + 1013904223u;\n"
        "            in[b] = (uint8_t)(s >> 24);\n"
        "        }\n"
        "        memset(out1, 0, sizeof(out1));\n"
        "        memset(out2, 0, sizeof(out2));\n"
        "        size_t n1 = drv_run(in, sizeof(in), out1, sizeof(out1));\n"
        "        size_t n2 = drv_run(in, sizeof(in), out2, sizeof(out2));\n"
        "        if (n1 != n2 || memcmp(out1, out2, n1) != 0) {\n"
        "            w->failed = 1;\n"
        "            return NULL;\n"
        "        }\n"
        "    }\n"
        "    return NULL;\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    if (argc < 2) { fprintf(stderr, \"missing .so path\\n\"); return 2; }\n"
        "    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);\n"
        "    if (!h) { fprintf(stderr, \"dlopen failed: %s\\n\", dlerror()); return 3; }\n"
        "    void *sym = dlsym(h, \"target_fn\");\n"
        "    if (!sym) { fprintf(stderr, \"dlsym failed: %s\\n\", dlerror()); return 4; }\n"
        "    memcpy(&g_fn_ptr, &sym, sizeof(g_fn_ptr));\n"
        "    pthread_t th[E2E_NUM_THREADS];\n"
        "    e2e_worker_t args[E2E_NUM_THREADS];\n"
        "    for (int i = 0; i < E2E_NUM_THREADS; ++i) {\n"
        "        args[i].tid = i;\n"
        "        args[i].failed = 0;\n"
        "        if (pthread_create(&th[i], NULL, e2e_worker_fn, &args[i]) != 0) return 5;\n"
        "    }\n"
        "    int any_fail = 0;\n"
        "    for (int i = 0; i < E2E_NUM_THREADS; ++i) {\n"
        "        pthread_join(th[i], NULL);\n"
        "        if (args[i].failed) any_fail = 1;\n"
        "    }\n"
        "    dlclose(h);\n"
        "    return any_fail ? 6 : 0;\n"
        "}\n"
    )


def compile_and_run_tsan(
    c_source: str,
    abi_header: str,
    driver_c: str,
    *,
    pass_pipeline: PassPipelineSpec | None = None,
    num_threads: int = 8,
    calls_per_thread: int = 1000,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Compile candidate unstripped with TSan (+ optional LLVM plugin) & run multi-threaded."""
    clang = shutil.which("clang-18") or shutil.which("clang")
    nm_bin = shutil.which("nm")
    if not clang or not nm_bin:
        raise RuntimeError("clang-18/clang and nm are required on host for TSan testing")

    pass_env: dict[str, str] = {}
    pass_flags: list[str] = []
    if pass_pipeline is not None:
        _, pass_env = llvm_passes.serialize_pass_pipeline(pass_pipeline)
        plugin_path = llvm_passes.find_pass_plugin(auto_build=True)
        if plugin_path is None:
            raise RuntimeError("libObfPass.so could not be located or built")
        pass_flags = [f"-fpass-plugin={plugin_path}"]

    with tempfile.TemporaryDirectory(prefix="e2e_tsan_") as tmpdir:
        td = Path(tmpdir)
        cand_c = td / "cand.c"
        abi_h = td / "abi.h"
        cand_so = td / "cand_tsan.so"
        drv_c = td / "tsan_drv.c"
        drv_bin = td / "tsan_drv"

        cand_c.write_text(c_source, encoding="utf-8")
        abi_h.write_text(abi_header, encoding="utf-8")
        drv_c.write_text(
            build_tsan_multithread_driver(
                abi_header,
                driver_c,
                num_threads=num_threads,
                calls_per_thread=calls_per_thread,
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env.update(pass_env)
        c_proc = subprocess.run(
            [
                clang,
                "-std=gnu11",
                "-O1",
                "-fPIC",
                "-shared",
                "-fsanitize=thread",
                *pass_flags,
                "-I",
                str(td),
                str(cand_c),
                "-o",
                str(cand_so),
            ],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if c_proc.returncode != 0 or not cand_so.is_file():
            return {
                "ok": False,
                "compile_ok": False,
                "tsan_rc": c_proc.returncode,
                "data_race_detected": False,
                "has_obf_sink": False,
                "obf_symbols": [],
                "stderr": c_proc.stderr[-3000:],
            }

        # Inspect symbols on the UNSTRIPPED .so so internal .obf.* symbols are visible.
        nm_proc = subprocess.run(
            [nm_bin, "-a", str(cand_so)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        nm_lines = nm_proc.stdout.splitlines()
        obf_syms = [ln.strip() for ln in nm_lines if ".obf." in ln]
        has_obf_sink = any(".obf.sink" in ln for ln in nm_lines)

        d_proc = subprocess.run(
            [
                clang,
                "-std=gnu11",
                "-O1",
                "-fsanitize=thread",
                "-pthread",
                "-I",
                str(td),
                str(drv_c),
                "-ldl",
                "-o",
                str(drv_bin),
            ],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if d_proc.returncode != 0 or not drv_bin.is_file():
            return {
                "ok": False,
                "compile_ok": False,
                "tsan_rc": d_proc.returncode,
                "data_race_detected": False,
                "has_obf_sink": has_obf_sink,
                "obf_symbols": obf_syms,
                "stderr": d_proc.stderr[-3000:],
            }

        run_env = dict(os.environ)
        run_env["TSAN_OPTIONS"] = "symbolize=0:halt_on_error=1:exitcode=88:second_deadlock_stack=1"
        r_proc = subprocess.run(
            [str(drv_bin), str(cand_so)],
            cwd=td,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        race = r_proc.returncode == 88 or "WARNING: ThreadSanitizer: data race" in r_proc.stderr
        return {
            "ok": r_proc.returncode == 0 and not race,
            "compile_ok": True,
            "tsan_rc": r_proc.returncode,
            "data_race_detected": race,
            "has_obf_sink": has_obf_sink,
            "obf_symbols": obf_syms,
            "stderr": r_proc.stderr[-3000:],
        }


def verify_r2_cfg_blinding(so_path: Path, *, timeout: float = 15.0) -> dict[str, Any]:
    """Measure ``radare2`` CFG recovery vs ``objdump`` ``.text`` size under sandbox mode."""
    so = Path(so_path).resolve()
    r2_bin = shutil.which("radare2") or shutil.which("r2")
    objdump_bin = shutil.which("objdump")
    if not r2_bin or not objdump_bin:
        raise RuntimeError("radare2 and objdump are required on host")

    hdr = subprocess.run(
        [objdump_bin, "-h", str(so)],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    ).stdout
    text_bytes = 0
    for ln in hdr.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[1] == ".text":
            text_bytes = int(parts[2], 16)
            break

    # Pass relative so.name with cwd=so.parent because cfg.sandbox=true blocks external paths.
    proc = subprocess.run(
        [
            r2_bin,
            "-q",
            "-2",
            "-e",
            "cfg.sandbox=true",
            "-e",
            "bin.relocs=false",
            "-e",
            "scr.color=0",
            "-e",
            "anal.timeout=3",
            "-c",
            "s sym.target_fn; af; agj",
            so.name,
        ],
        cwd=so.parent,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    raw = proc.stdout.strip()
    blocks: list[dict[str, Any]] = []
    if raw:
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                blocks = list(parsed[0].get("blocks", []))
    r2_bytes = sum(int(b.get("size", 0)) for b in blocks)
    blinding_rate = max(0.0, min(1.0, 1.0 - (r2_bytes / max(1, text_bytes))))
    return {
        "returncode": proc.returncode,
        "r2_blocks": len(blocks),
        "r2_bytes": r2_bytes,
        "objdump_text_bytes": text_bytes,
        "blinding_rate": round(blinding_rate, 4),
    }


# ---------------------------------------------------------------------------
# CPU Mock Chat Tokenizer (Zero transformers / numpy)
# ---------------------------------------------------------------------------


class MockChatTokenizer:
    """Deterministic HF-compatible CPU mock tokenizer with ChatML template & special-token growth."""

    def __init__(
        self,
        vocab_size: int = 128,
        *,
        chat_template: str | None = "mock_chatml",
        allow_dynamic_vocab: bool = False,
        strict_template_kwargs: bool = False,
        inject_think_tag: bool = False,
    ) -> None:
        if vocab_size < 16:
            raise ValueError("vocab_size must be >= 16")
        self._base_vocab_size = int(vocab_size)
        self._vocab_limit = int(vocab_size)
        self._allow_dynamic_vocab = bool(allow_dynamic_vocab)
        self._strict_template_kwargs = bool(strict_template_kwargs)
        self._inject_think_tag = bool(inject_think_tag)

        self.pad_token: str | None = "<pad>"
        self.pad_token_id: int = 0
        self.eos_token: str = "<|im_end|>"
        self.eos_token_id: int = 1
        self.bos_token: str = "<|im_start|>"
        self.bos_token_id: int = 2
        self.unk_token: str = "<unk>"
        self.unk_token_id: int = 3
        self.chat_template: str | None = chat_template
        self.additional_special_tokens: list[str] = []
        self.last_template_kwargs: dict[str, Any] = {}

        seed_tokens = [
            "<pad>",
            "<|im_end|>",
            "<|im_start|>",
            "<unk>",
            "system",
            "user",
            "assistant",
            "tool",
        ]
        self._token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(seed_tokens)}
        self._id_to_token: dict[int, str] = {idx: tok for idx, tok in enumerate(seed_tokens)}
        self._next_ordinary_id: int = len(seed_tokens)
        self._vocab = self._token_to_id

    def __len__(self) -> int:
        if self._allow_dynamic_vocab:
            return max(self._vocab_limit, len(self._token_to_id))
        return self._vocab_limit

    @property
    def vocab_size(self) -> int:
        return len(self)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def id_to_token(self, idx: int) -> str:
        return self._id_to_token.get(int(idx), self.unk_token)

    def add_special_tokens(self, special_tokens_dict: Mapping[str, Any]) -> int:
        added = 0
        extra = special_tokens_dict.get("additional_special_tokens", [])
        for raw_tok in extra:
            tok = str(raw_tok)
            if tok not in self.additional_special_tokens:
                self.additional_special_tokens.append(tok)
            if tok not in self._token_to_id:
                new_id = self._vocab_limit
                self._vocab_limit += 1
                self._token_to_id[tok] = new_id
                self._id_to_token[new_id] = tok
                added += 1
        return added

    def add_tokens(self, new_tokens: str | Sequence[str]) -> int:
        items = [new_tokens] if isinstance(new_tokens, str) else list(new_tokens)
        added = 0
        for raw_tok in items:
            tok = str(raw_tok)
            if tok not in self._token_to_id:
                new_id = self._vocab_limit
                self._vocab_limit += 1
                self._token_to_id[tok] = new_id
                self._id_to_token[new_id] = tok
                added += 1
        return added

    def _intern_ordinary(self, tok: str) -> int:
        existing = self._token_to_id.get(tok)
        if existing is not None:
            return existing
        if self._next_ordinary_id < self._base_vocab_size:
            tid = self._next_ordinary_id
            self._next_ordinary_id += 1
            self._token_to_id[tok] = tid
            self._id_to_token[tid] = tok
            return tid
        if self._allow_dynamic_vocab:
            tid = self._vocab_limit
            self._vocab_limit += 1
            self._token_to_id[tok] = tid
            self._id_to_token[tid] = tok
            return tid
        # Deterministic CRC32 fold into [8, base_vocab_size) so Embedding(V, H) never OOBs.
        span = max(1, self._base_vocab_size - 8)
        return 8 + (zlib.crc32(tok.encode("utf-8")) % span)

    def _split_text(self, text: str) -> list[str]:
        specials = sorted(
            {
                s
                for s in (
                    self.bos_token,
                    self.eos_token,
                    self.pad_token,
                    self.unk_token,
                    "<|im_start|>",
                    "<|im_end|>",
                    "<pad>",
                    "<unk>",
                    *self.additional_special_tokens,
                )
                if s
            },
            key=len,
            reverse=True,
        )
        special_rx = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")
        non_special_rx = re.compile(r"<[^<>\s]+>|[^\s<]+|<")
        tokens: list[str] = []
        for idx, segment in enumerate(special_rx.split(text)):
            if not segment:
                continue
            if idx % 2 == 1:
                tokens.append(segment)
            else:
                tokens.extend(non_special_rx.findall(segment))
        return tokens

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = [self._intern_ordinary(tok) for tok in self._split_text(text)]
        if add_special_tokens:
            return [self.bos_token_id, *ids, self.eos_token_id]
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        skip_set = (
            {"<pad>", "<|im_start|>", "<|im_end|>", "<unk>", *self.additional_special_tokens}
            if skip_special_tokens
            else set()
        )
        parts = [
            tok
            for tid in token_ids
            if (tok := self.id_to_token(int(tid))) not in skip_set
        ]
        return " ".join(parts)

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self._token_to_id.get(tokens, self.unk_token_id)
        return [self._token_to_id.get(str(t), self.unk_token_id) for t in tokens]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        _ = kwargs
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        mask = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([mask], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": mask}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str | list[int]:
        if self._strict_template_kwargs and kwargs:
            bad = ", ".join(sorted(kwargs))
            raise TypeError(f"MockChatTokenizer.apply_chat_template() unexpected kwargs: {bad}")
        self.last_template_kwargs = dict(kwargs)
        chunks: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            chunks.append(f"<|im_start|> {role}\n{content} <|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|> assistant\n")
            if self._inject_think_tag and kwargs.get("enable_thinking") is True:
                chunks.append("<think>\n")
        rendered = "".join(chunks)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def save_pretrained(self, save_directory: str | Path) -> tuple[str, ...]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = out_dir / "tokenizer_config.json"
        vocab_path = out_dir / "vocab.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "vocab_size": len(self),
                    "additional_special_tokens": list(self.additional_special_tokens),
                    "eos_token": self.eos_token,
                    "pad_token": self.pad_token,
                    "chat_template": self.chat_template,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        vocab_path.write_text(json.dumps(self._token_to_id, indent=2), encoding="utf-8")
        return (str(cfg_path), str(vocab_path))


# ---------------------------------------------------------------------------
# CPU PyTorch Toy Models (Zero transformers / peft / numpy)
# ---------------------------------------------------------------------------


def _apply_softcap(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        return torch.tanh(logits / cap) * cap
    return logits


def _save_toy_pretrained(model: nn.Module, save_directory: str | Path) -> Path:
    out_dir = Path(save_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "config", None)
    cfg_dict: dict[str, Any] = {}
    if cfg is not None:
        for k, v in vars(cfg).items():
            if isinstance(v, SimpleNamespace):
                cfg_dict[k] = vars(v)
            elif isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                cfg_dict[k] = v
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "model.pt")
    return out_dir


class _ToyRotaryEmb(nn.Module):
    def __init__(self, max_pos: int = 2048) -> None:
        super().__init__()
        self.scaling_factor: float = 1.0
        self.max_position_embeddings: int = int(max_pos)
        self.rope_scaling: dict[str, Any] | None = None


class _ToySelfAttention(nn.Module):
    def __init__(self, hidden_size: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        seq_len = x.shape[1]
        scale = 1.0 / math.sqrt(max(1, self.hidden_size))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype),
            diagonal=1,
        )
        attn = F.softmax(scores + causal, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        layer_idx: int,
        *,
        mlp_attr: str = "mlp",
        mlp_module: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self._mlp_attr = mlp_attr
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _ToySelfAttention(hidden_size, layer_idx)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        mlp = mlp_module if mlp_module is not None else _ToySwiGLUMLP(hidden_size, intermediate_size)
        setattr(self, mlp_attr, mlp)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        _ = (args, kwargs)
        h = x + self.self_attn(self.input_layernorm(x))
        mlp_mod = getattr(self, self._mlp_attr)
        mlp_out = mlp_mod(self.post_attention_layernorm(h))
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        return h + mlp_out


class ToyClippableLinear(nn.Module):
    """Non-``nn.Linear`` wrapper matching ``ClippableLinear`` rejection in ``grpo_step.py``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _ToyCausalBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        max_pos: int,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _ToyRotaryEmb(max_pos)
        self.layers = nn.ModuleList(
            [_ToyDecoderLayer(hidden_size, intermediate_size, i) for i in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (use_cache, kwargs)
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyCausalLM(nn.Module):
    """Compact CPU dense CausalLM compatible with all ``ARCH_MOD`` plugins & ``grpo_step``."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_layers: int = 3,
        *,
        tied_weights: bool = False,
        lm_head_bias: bool = False,
        max_pos: int = 2048,
        final_logit_softcapping: float | None = None,
        layer_types: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            num_hidden_layers=int(num_layers),
            max_position_embeddings=int(max_pos),
            rope_scaling=None,
            final_logit_softcapping=final_logit_softcapping,
            tie_word_embeddings=bool(tied_weights),
            layer_types=list(layer_types) if layer_types is not None else None,
        )
        self.model = _ToyCausalBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            max_pos=max_pos,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=lm_head_bias)
        if tied_weights:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (attention_mask, output_hidden_states, kwargs)
        out = self.model(input_ids=input_ids, use_cache=use_cache)
        hidden = out.last_hidden_state
        logits = _apply_softcap(self.lm_head(hidden), self.config.final_logit_softcapping)
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=hidden,
            hidden_states=(hidden,),
        )

    def save_pretrained(self, save_directory: str | Path) -> Path:
        return _save_toy_pretrained(self, save_directory)


class _ToySparseMoE(nn.Module):
    def __init__(self, hidden_size: int, expert_dim: int, num_experts: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_ToySwiGLUMLP(hidden_size, expert_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.gate(x)
        weights = F.softmax(router_logits, dim=-1)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            out = out + weights[..., idx : idx + 1] * expert(x)
        return out, router_logits


class _ToyClippableVisionTower(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.02)
        self.q_proj = ToyClippableLinear(hidden_size, hidden_size)
        self.k_proj = ToyClippableLinear(hidden_size, hidden_size)
        self.v_proj = ToyClippableLinear(hidden_size, hidden_size)
        self.o_proj = ToyClippableLinear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class _ToyMoEBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        expert_dim: int,
        num_layers: int,
        num_experts: int,
        *,
        moe_attr: str,
        max_pos: int,
        include_clippable_vision: bool,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.per_layer_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _ToyRotaryEmb(max_pos)
        self.layers = nn.ModuleList(
            [
                _ToyDecoderLayer(
                    hidden_size,
                    expert_dim,
                    i,
                    mlp_attr=moe_attr,
                    mlp_module=_ToySparseMoE(hidden_size, expert_dim, num_experts),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.vision_tower: nn.Module = (
            _ToyClippableVisionTower(hidden_size)
            if include_clippable_vision
            else nn.Linear(hidden_size, hidden_size, bias=False)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (use_cache, kwargs)
        emb = self.embed_tokens(input_ids)
        ple_vocab = int(self.per_layer_embeddings.num_embeddings)
        ple_ids = input_ids.clamp(min=0, max=max(0, ple_vocab - 1))
        ple_mask = (input_ids < ple_vocab).to(dtype=emb.dtype).unsqueeze(-1)
        ple = self.per_layer_embeddings(ple_ids)
        if ple.dtype != emb.dtype:
            ple = ple.to(dtype=emb.dtype)
        h = emb + 0.05 * (ple * ple_mask)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyMoECausalLM(nn.Module):
    """Compact CPU MoE CausalLM with router ``gate``, ``per_layer_embeddings``, & ``vision_tower``."""

    def __init__(
        self,
        vocab_size: int = 48,
        hidden_size: int = 24,
        expert_dim: int = 32,
        num_layers: int = 2,
        num_experts: int = 4,
        *,
        moe_attr: str = "block_sparse_moe",
        max_pos: int = 2048,
        router_aux_loss_coef: float = 0.05,
        tied_weights: bool = False,
        include_clippable_vision: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_layers),
            num_experts=int(num_experts),
            max_position_embeddings=int(max_pos),
            rope_scaling=None,
            router_aux_loss_coef=float(router_aux_loss_coef),
            aux_loss_coef=float(router_aux_loss_coef),
            output_router_logits=bool(router_aux_loss_coef > 0.0),
            final_logit_softcapping=None,
            tie_word_embeddings=bool(tied_weights),
        )
        self.model = _ToyMoEBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            expert_dim=expert_dim,
            num_layers=num_layers,
            num_experts=num_experts,
            moe_attr=moe_attr,
            max_pos=max_pos,
            include_clippable_vision=include_clippable_vision,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tied_weights:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (attention_mask, output_hidden_states, kwargs)
        out = self.model(input_ids=input_ids, use_cache=use_cache)
        hidden = out.last_hidden_state
        logits = _apply_softcap(self.lm_head(hidden), self.config.final_logit_softcapping)
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=hidden,
            hidden_states=(hidden,),
        )

    def save_pretrained(self, save_directory: str | Path) -> Path:
        return _save_toy_pretrained(self, save_directory)


class _ToyQwen3_5SparseMoeBlock(nn.Module):  # noqa: N801
    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        num_experts: int,
    ) -> None:
        super().__init__()
        self._initial_shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_ToySwiGLUMLP(hidden_size, moe_intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = _ToySwiGLUMLP(hidden_size, shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.gate(x), dim=-1)
        routed = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            routed = routed + weights[..., idx : idx + 1] * expert(x)
        if getattr(self.shared_expert, "_obf_re_rl_disabled", False):
            return routed
        return routed + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


class _ToyQwen3_5LanguageModel(nn.Module):  # noqa: N801
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        num_layers: int,
        num_experts: int,
        max_pos: int,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _ToyRotaryEmb(max_pos)
        self.layers = nn.ModuleList(
            [
                _ToyDecoderLayer(
                    hidden_size,
                    moe_intermediate_size,
                    i,
                    mlp_attr="mlp",
                    mlp_module=_ToyQwen3_5SparseMoeBlock(
                        hidden_size,
                        moe_intermediate_size,
                        shared_expert_intermediate_size,
                        num_experts,
                    ),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (use_cache, kwargs)
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyQwen3_5MoeLM(nn.Module):  # noqa: N801
    """CPU toy mirror of ``Qwen3_5MoeForConditionalGeneration`` for M3 ``ARCH-1``."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        moe_intermediate_size: int = 16,
        shared_expert_intermediate_size: int = 16,
        num_layers: int = 2,
        num_experts: int = 4,
        *,
        max_pos: int = 2048,
    ) -> None:
        super().__init__()
        layer_types = [
            "linear_attention" if i % 4 != 3 else "full_attention" for i in range(num_layers)
        ]
        self.config = SimpleNamespace(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            model_type="qwen3_5_moe",
            vocab_size=int(vocab_size),
            tie_word_embeddings=False,
            text_config=SimpleNamespace(
                vocab_size=int(vocab_size),
                hidden_size=int(hidden_size),
                num_hidden_layers=int(num_layers),
                moe_intermediate_size=int(moe_intermediate_size),
                shared_expert_intermediate_size=int(shared_expert_intermediate_size),
                num_experts=int(num_experts),
                num_experts_per_tok=min(2, int(num_experts)),
                layer_types=layer_types,
                max_position_embeddings=int(max_pos),
                rope_scaling=None,
                tie_word_embeddings=False,
                router_aux_loss_coef=0.0,
                output_router_logits=False,
                final_logit_softcapping=None,
            ),
        )
        self.model = nn.Module()
        self.model.language_model = _ToyQwen3_5LanguageModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            num_layers=num_layers,
            num_experts=num_experts,
            max_pos=max_pos,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (attention_mask, output_hidden_states, kwargs)
        out = self.model.language_model(input_ids=input_ids, use_cache=use_cache)
        hidden = out.last_hidden_state
        logits = _apply_softcap(
            self.lm_head(hidden),
            getattr(self.config.text_config, "final_logit_softcapping", None),
        )
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=hidden,
            hidden_states=(hidden,),
        )

    def save_pretrained(self, save_directory: str | Path) -> Path:
        return _save_toy_pretrained(self, save_directory)


class _ToyQwen3SparseMoeBlock(nn.Module):
    def __init__(self, hidden_size: int, moe_intermediate_size: int, num_experts: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [_ToySwiGLUMLP(hidden_size, moe_intermediate_size) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.gate(x), dim=-1)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.experts):
            out = out + weights[..., idx : idx + 1] * expert(x)
        shared = getattr(self, "shared_expert", None)
        if shared is not None and not getattr(shared, "_obf_re_rl_disabled", False):
            shared_gate = getattr(self, "shared_expert_gate", None)
            if shared_gate is not None:
                out = out + torch.sigmoid(shared_gate(x)) * shared(x)
            else:
                out = out + shared(x)
        return out


class _ToyQwen3MoeBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_layers: int,
        num_experts: int,
        max_pos: int,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.rotary_emb = _ToyRotaryEmb(max_pos)
        self.layers = nn.ModuleList(
            [
                _ToyDecoderLayer(
                    hidden_size,
                    moe_intermediate_size,
                    i,
                    mlp_attr="mlp",
                    mlp_module=_ToyQwen3SparseMoeBlock(
                        hidden_size,
                        moe_intermediate_size,
                        num_experts,
                    ),
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (use_cache, kwargs)
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyQwen3MoeLM(nn.Module):
    """CPU toy mirror of ``Qwen3MoeForCausalLM`` for M3 ``ARCH-2`` & ``ARCH-4``."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        moe_intermediate_size: int = 16,
        num_layers: int = 2,
        num_experts: int = 4,
        *,
        max_pos: int = 2048,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            model_type="qwen3_moe",
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            moe_intermediate_size=int(moe_intermediate_size),
            shared_expert_intermediate_size=0,
            num_hidden_layers=int(num_layers),
            num_experts=int(num_experts),
            num_experts_per_tok=min(2, int(num_experts)),
            mlp_only_layers=[],
            max_position_embeddings=int(max_pos),
            rope_scaling=None,
            tie_word_embeddings=False,
            router_aux_loss_coef=0.0,
            output_router_logits=False,
            final_logit_softcapping=None,
        )
        self.model = _ToyQwen3MoeBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_layers=num_layers,
            num_experts=num_experts,
            max_pos=max_pos,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (attention_mask, output_hidden_states, kwargs)
        out = self.model(input_ids=input_ids, use_cache=use_cache)
        hidden = out.last_hidden_state
        logits = _apply_softcap(self.lm_head(hidden), self.config.final_logit_softcapping)
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=hidden,
            hidden_states=(hidden,),
        )

    def save_pretrained(self, save_directory: str | Path) -> Path:
        return _save_toy_pretrained(self, save_directory)


class _ToyLoRALinear(nn.Linear):
    """``nn.Linear`` subclass injecting low-rank LoRA directly inside ``base_model``."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 4,
        lora_alpha: float = 8.0,
        freeze_base: bool = True,
    ) -> None:
        super().__init__(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        with torch.no_grad():
            self.weight.copy_(base.weight)
            if base.bias is not None and self.bias is not None:
                self.bias.copy_(base.bias)
        if freeze_base:
            self.weight.requires_grad_(False)
            if self.bias is not None:
                self.bias.requires_grad_(False)

        self.r = max(1, int(r))
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / float(self.r)
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.r, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self._adapter_disabled: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        if self._adapter_disabled:
            return base_out
        return base_out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def _replace_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, nn.ModuleList) else getattr(parent, part)
    leaf = parts[-1]
    if isinstance(parent, nn.ModuleList):
        parent[int(leaf)] = new_mod
    else:
        setattr(parent, leaf, new_mod)


class ToyPeftWrapper(nn.Module):
    """Lightweight CPU PEFT LoRA wrapper compatible with ``chunked_masked_token_logprobs``."""

    # Markers that ONLY appear when an ARCH_MOD plugin added/modified parameters
    # (never present on unmodified base toy models — notably omits native ``shared_expert``).
    _ARCH_MOD_PARAM_MARKERS: tuple[str, ...] = (
        "shared_domain_expert",
        "_obf_re_rl_expanded",
        "aux_verifier_head",
    )
    _ARCH_MOD_MODULE_ATTRS: tuple[str, ...] = (
        "_obf_re_rl_arch_mod",
        "_obf_re_rl_expanded_block",
        "_obf_re_rl_expanded_shared_expert",
        "_obf_re_rl_injected_shared_expert",
        "_obf_re_rl_dense_expanded_block",
        "_obf_re_rl_shared_expert_expanded",
        "_obf_re_rl_orig_intermediate_size",
    )
    _EXCLUDE_LEAF_PARENTS: tuple[str, ...] = (
        "vision_tower",
        "shared_domain_expert",
        "aux_verifier_head",
        "lm_head",
    )

    @classmethod
    def _collect_arch_mod_protected(cls, base_model: nn.Module) -> tuple[set[int], set[int]]:
        """Identify genuinely ARCH_MOD-added/modified modules & params to keep trainable."""
        protected_mod_ids: set[int] = set()
        protected_param_ids: set[int] = set()

        def _protect_subtree(module: nn.Module) -> None:
            for sub in module.modules():
                protected_mod_ids.add(id(sub))
            for p in module.parameters():
                protected_param_ids.add(id(p))

        applied_reports: list[Mapping[str, Any]] = []
        arch_meta = getattr(base_model, "_obf_re_rl_arch_mods", None)
        if isinstance(arch_meta, Mapping):
            for rep in arch_meta.get("reports") or ():
                if isinstance(rep, Mapping) and rep.get("applied"):
                    applied_reports.append(rep)
        applied_names = {str(r.get("name", "")).lower() for r in applied_reports}

        has_arch1_shared_expert = any(
            n != "moe_shared_expert_adapter"
            and ("shared_expert" in n or "arch1" in n)
            and "injection" not in n
            for n in applied_names
        )
        has_arch2_shared_expert = any(
            "injection" in n or "arch2" in n or "qwen3_moe_shared_expert" in n
            for n in applied_names
        )
        has_arch4_dense_top = any(
            "dense_top_block" in n or "arch4" in n for n in applied_names
        )
        has_vocab_resize = any(
            (
                str(r.get("name", "")).lower()
                in {"special_tokens_resize", "semantic_domain_vocab_extension"}
                or "vocab" in str(r.get("name", "")).lower()
                or "arch3" in str(r.get("name", "")).lower()
            )
            and int(r.get("added_params", 0) or 0) > 0
            for r in applied_reports
        )

        for mname, mod in base_model.named_modules():
            if any(marker in mname for marker in cls._ARCH_MOD_PARAM_MARKERS):
                _protect_subtree(mod)
                continue
            if any(bool(getattr(mod, attr, False)) for attr in cls._ARCH_MOD_MODULE_ATTRS):
                _protect_subtree(mod)
                continue
            if any(bool(getattr(p, "_backward_hooks", None)) for p in mod.parameters(recurse=False)):
                protected_mod_ids.add(id(mod))
                for p in mod.parameters(recurse=False):
                    if getattr(p, "_backward_hooks", None):
                        protected_param_ids.add(id(p))

            # ARCH-1 on ToyQwen3_5MoeLM: protect shared_expert ONLY if actually widened
            # (or explicitly tagged above), keeping unmodified native shared_expert_gate frozen.
            if isinstance(mod, _ToyQwen3_5SparseMoeBlock):
                se = getattr(mod, "shared_expert", None)
                if se is not None:
                    init_dim = int(getattr(mod, "_initial_shared_expert_intermediate_size", 0))
                    se_gp = getattr(se, "gate_proj", None)
                    se_dp = getattr(se, "down_proj", None)
                    gp_dim = (
                        int(se_gp.weight.shape[0])
                        if se_gp is not None and hasattr(se_gp, "weight")
                        else int(getattr(se_gp, "out_features", 0))
                    )
                    dp_dim = (
                        int(se_dp.weight.shape[1])
                        if se_dp is not None and hasattr(se_dp, "weight")
                        else int(getattr(se_dp, "in_features", 0))
                    )
                    widened = bool(init_dim > 0 and (gp_dim > init_dim or dp_dim > init_dim))
                    if widened or (has_arch1_shared_expert and init_dim == 0):
                        _protect_subtree(se)
            elif has_arch1_shared_expert and (
                mname == "shared_expert" or mname.endswith(".shared_expert")
            ):
                _protect_subtree(mod)

            # ARCH-2 on ToyQwen3MoeLM: starts with NO shared_expert/shared_expert_gate, so any
            # attached shared_expert / shared_expert_gate is strictly plugin-injected.
            if isinstance(mod, _ToyQwen3SparseMoeBlock):
                se = getattr(mod, "shared_expert", None)
                se_gate = getattr(mod, "shared_expert_gate", None)
                if se is not None:
                    _protect_subtree(se)
                if se_gate is not None:
                    _protect_subtree(se_gate)
            elif has_arch2_shared_expert and (
                mname in {"shared_expert", "shared_expert_gate"}
                or mname.endswith(".shared_expert")
                or mname.endswith(".shared_expert_gate")
            ):
                _protect_subtree(mod)

        if has_arch4_dense_top:
            cfg = getattr(base_model, "config", None)
            mlp_only = getattr(cfg, "mlp_only_layers", None) if cfg is not None else None
            backbone = getattr(base_model, "model", None)
            layers = getattr(backbone, "layers", None) if backbone is not None else None
            if isinstance(mlp_only, Sequence) and isinstance(layers, nn.ModuleList):
                for idx in mlp_only:
                    if isinstance(idx, int) and 0 <= idx < len(layers):
                        _protect_subtree(layers[idx])

        if has_vocab_resize:
            for getter_name in ("get_input_embeddings", "get_output_embeddings"):
                getter = getattr(base_model, getter_name, None)
                if callable(getter):
                    emb_or_head = getter()
                    if isinstance(emb_or_head, nn.Module):
                        for p in emb_or_head.parameters():
                            protected_param_ids.add(id(p))

        for pname, param in base_model.named_parameters():
            if (
                any(marker in pname for marker in cls._ARCH_MOD_PARAM_MARKERS)
                or getattr(param, "_backward_hooks", None)
            ):
                protected_param_ids.add(id(param))

        return protected_mod_ids, protected_param_ids

    def __init__(
        self,
        base_model: nn.Module,
        *,
        r: int = 4,
        lora_alpha: float = 8.0,
        target_modules: Sequence[str] | None = None,
        freeze_non_lora: bool = True,
        preserve_arch_mod_grads: bool = True,
    ) -> None:
        super().__init__()
        resolved = (
            list(target_modules)
            if target_modules is not None
            else list(select_lora_target_modules(base_model))
        )
        target_set = set(resolved)
        use_exact_paths = any("." in t for t in target_set)
        explicit_exact_paths = bool(target_modules is not None and use_exact_paths)

        protected_mod_ids, protected_param_ids = (
            self._collect_arch_mod_protected(base_model)
            if preserve_arch_mod_grads
            else (set(), set())
        )

        if freeze_non_lora:
            for _pname, param in base_model.named_parameters():
                if not (preserve_arch_mod_grads and id(param) in protected_param_ids):
                    param.requires_grad_(False)

        to_wrap: list[tuple[str, nn.Linear]] = []
        for name, mod in base_model.named_modules():
            if not isinstance(mod, nn.Linear) or isinstance(mod, _ToyLoRALinear):
                continue
            if (
                preserve_arch_mod_grads
                and not explicit_exact_paths
                and id(mod) in protected_mod_ids
            ):
                continue
            if use_exact_paths:
                matched = name in target_set
            else:
                leaf = name.rsplit(".", 1)[-1]
                excluded = leaf == "gate" or any(
                    ex in name for ex in self._EXCLUDE_LEAF_PARENTS
                )
                matched = (leaf in target_set) and not excluded
            if matched:
                to_wrap.append((name, mod))

        for name, mod in to_wrap:
            _replace_submodule(
                base_model,
                name,
                _ToyLoRALinear(mod, r=r, lora_alpha=lora_alpha, freeze_base=True),
            )

        self.base_model = base_model
        self.peft_config = {
            "default": SimpleNamespace(
                r=int(r),
                lora_alpha=float(lora_alpha),
                target_modules=resolved,
            )
        }

    @property
    def config(self) -> Any:
        return getattr(self.base_model, "config", None)

    @property
    def lora_A(self) -> dict[str, nn.Parameter]:
        return {
            name: mod.lora_A
            for name, mod in self.named_modules()
            if isinstance(mod, _ToyLoRALinear)
        }

    @property
    def lora_B(self) -> dict[str, nn.Parameter]:
        return {
            name: mod.lora_B
            for name, mod in self.named_modules()
            if isinstance(mod, _ToyLoRALinear)
        }

    def get_base_model(self) -> nn.Module:
        return self.base_model

    @contextlib.contextmanager
    def disable_adapter(self) -> Iterator[None]:
        lora_mods = [m for m in self.modules() if isinstance(m, _ToyLoRALinear)]
        prior = [m._adapter_disabled for m in lora_mods]
        try:
            for mod in lora_mods:
                mod._adapter_disabled = True
            yield
        finally:
            for mod, prev in zip(lora_mods, prior, strict=True):
                mod._adapter_disabled = prev

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.peft_config["default"]
        (out_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": cfg.r,
                    "lora_alpha": cfg.lora_alpha,
                    "target_modules": list(cfg.target_modules),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        adapter_state = {
            name: p.detach().cpu().clone()
            for name, p in self.named_parameters()
            if ".lora_A" in name or ".lora_B" in name
        }
        torch.save(adapter_state, out_dir / "adapter_model.pt")
        return out_dir

    @classmethod
    def load_adapter_weights(cls, wrapper: ToyPeftWrapper, ckpt_dir: str | Path) -> None:
        state = torch.load(Path(ckpt_dir) / "adapter_model.pt", map_location="cpu")
        params = dict(wrapper.named_parameters())
        for name, tensor in state.items():
            if name not in params:
                raise RuntimeError(f"Missing LoRA parameter {name!r} during reload")
            with torch.no_grad():
                params[name].copy_(tensor.to(params[name].device, dtype=params[name].dtype))


# ---------------------------------------------------------------------------
# 0-CU Stateful Mock ColabCLI Runner
# ---------------------------------------------------------------------------


def parse_colab_argv(cmd: Sequence[str]) -> tuple[str | None, str, list[str]]:
    """Return ``(config_path, subcommand, sub_args)`` for both with and without ``--config``."""
    tokens = [str(x) for x in cmd]
    if len(tokens) >= 4 and tokens[1] == "--config":
        return tokens[2], tokens[3], tokens[4:]
    if len(tokens) >= 2:
        return None, tokens[1], tokens[2:]
    raise ValueError(f"Malformed ColabCLI argv: {tokens!r}")


@dataclass
class MockColabCLIState:
    """Thread-safe capture log for all simulated ``ColabCLI`` invocations."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    commands: list[list[str]] = field(default_factory=list)
    subcommands: list[str] = field(default_factory=list)
    config_paths_seen: list[str | None] = field(default_factory=list)
    active_sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_session_keys: dict[tuple[str | None, str], dict[str, Any]] = field(default_factory=dict)
    created_sessions: list[dict[str, Any]] = field(default_factory=list)
    stopped_sessions: list[str] = field(default_factory=list)
    uploads: list[dict[str, Any]] = field(default_factory=list)
    execs: list[dict[str, Any]] = field(default_factory=list)
    downloads: list[dict[str, Any]] = field(default_factory=list)
    installs: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    clock: list[float] = field(default_factory=lambda: [1000.0])
    last_requests_by_session: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    last_batch_by_session: dict[str, dict[str, Any]] = field(default_factory=dict)


def _extract_flag_value(args: Sequence[str], flag: str) -> str | None:
    for idx, tok in enumerate(args):
        if tok == flag and idx + 1 < len(args):
            return args[idx + 1]
    return None


def _extract_env_pairs(args: Sequence[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    i = 0
    while i < len(args):
        if args[i] == "--env" and i + 1 < len(args):
            kv = args[i + 1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v
            i += 2
        else:
            i += 1
    return env


def _inspect_tar_members(data: bytes) -> list[str] | None:
    if len(data) < 2 or data[:2] != b"\x1f\x8b":
        return None
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            return sorted(m.name for m in tar.getmembers())
    except (OSError, tarfile.TarError):
        return None


def make_mock_colab_cli_runner(
    *,
    balance_cu: float = 2446.03,
    usage_rate: float = 0.0,
    active_assignments_override: int | None = None,
    max_concurrent_sessions: int | None = None,
    fail_new_gpu_errors: Mapping[str, str] | None = None,
    fail_new_sequence: Sequence[tuple[int, str]] | None = None,
    new_hook: Callable[
        [dict[str, Any], MockColabCLIState], subprocess.CompletedProcess[str] | None
    ]
    | None = None,
    exec_hook: Callable[
        [dict[str, Any], MockColabCLIState], subprocess.CompletedProcess[str] | None
    ]
    | None = None,
    install_hook: Callable[
        [dict[str, Any], MockColabCLIState], subprocess.CompletedProcess[str] | None
    ]
    | None = None,
    download_hook: Callable[[dict[str, Any], MockColabCLIState], bool] | None = None,
    initial_clock: float = 1000.0,
    exec_advance_sec: float = 0.0,
    default_completion: str = "```c\nint target_fn(int x) { return x; }\n```",
) -> tuple[Callable[..., subprocess.CompletedProcess[str]], MockColabCLIState]:
    """Create a thread-safe stateful fake ``ColabCLI`` runner (0 CU)."""
    state = MockColabCLIState(clock=[float(initial_clock)])
    seq_queue = list(fail_new_sequence) if fail_new_sequence is not None else []
    gpu_errors = dict(fail_new_gpu_errors or {})
    reqs_by_key: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
    batch_by_key: dict[tuple[str | None, str], dict[str, Any]] = {}
    cleared_bare_reqs: dict[str, list[dict[str, Any]]] = {}
    cleared_bare_batch: dict[str, dict[str, Any]] = {}

    def _sync_active_sessions() -> None:
        name_counts: dict[str, int] = {}
        for _cpath, sname in state.active_session_keys:
            name_counts[sname] = name_counts.get(sname, 0) + 1
        rebuilt: dict[str, dict[str, Any]] = {}
        for (cpath, sname), meta in state.active_session_keys.items():
            if name_counts[sname] == 1:
                key = sname
            else:
                cfg_label = cpath if cpath is not None else "<no-config>"
                key = f"{sname}@{cfg_label}"
            rebuilt[key] = dict(meta)
        state.active_sessions.clear()
        state.active_sessions.update(rebuilt)

    def _register_active(cpath: str | None, sname: str, rec: dict[str, Any]) -> None:
        state.active_session_keys[(cpath, sname)] = dict(rec)
        _sync_active_sessions()

    def _unregister_active(cpath: str | None, sname: str) -> tuple[str | None, str] | None:
        removed_key: tuple[str | None, str] | None = None
        if (cpath, sname) in state.active_session_keys:
            state.active_session_keys.pop((cpath, sname), None)
            removed_key = (cpath, sname)
        elif cpath is None:
            for existing_key in list(state.active_session_keys):
                if existing_key[1] == sname:
                    state.active_session_keys.pop(existing_key, None)
                    removed_key = existing_key
                    break
        _sync_active_sessions()
        return removed_key

    def _lookup_reqs(cpath: str | None, sname: str) -> list[dict[str, Any]]:
        if cpath is not None:
            return reqs_by_key.get((cpath, sname), [])
        if (None, sname) in reqs_by_key:
            return reqs_by_key[(None, sname)]
        fallback = state.last_requests_by_session.get(sname)
        if fallback is None or fallback is cleared_bare_reqs.get(sname):
            return []
        return fallback

    def _lookup_batch(cpath: str | None, sname: str) -> dict[str, Any]:
        if cpath is not None:
            return batch_by_key.get((cpath, sname), {})
        if (None, sname) in batch_by_key:
            return batch_by_key[(None, sname)]
        fallback = state.last_batch_by_session.get(sname)
        if fallback is None or fallback is cleared_bare_batch.get(sname):
            return {}
        return fallback

    def _completed(
        cmd: list[str],
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

    def _runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        _ = kwargs
        tokens = [str(x) for x in cmd]
        cfg_path, subcmd, sub_args = parse_colab_argv(tokens)

        with state.lock:
            state.commands.append(tokens)
            state.subcommands.append(subcmd)
            state.config_paths_seen.append(cfg_path)

            if subcmd == "usage":
                active = (
                    int(active_assignments_override)
                    if active_assignments_override is not None
                    else len(state.active_session_keys)
                )
                stdout = (
                    f"Current balance: {balance_cu:.2f} compute units\n"
                    f"Usage rate: {usage_rate:.2f} / hr\n"
                    f"Active assignments: {active}\n"
                )
                return _completed(tokens, 0, stdout=stdout)

            if subcmd == "sessions":
                if not state.active_session_keys:
                    return _completed(
                        tokens, 0, stdout="[colab] No active sessions found on server.\n"
                    )
                lines = [
                    f"{sname}\t{meta['gpu_tier']}\tactive"
                    for (_cpath, sname), meta in sorted(
                        state.active_session_keys.items(),
                        key=lambda kv: (kv[0][1], kv[0][0] or ""),
                    )
                ]
                return _completed(tokens, 0, stdout="\n".join(lines) + "\n")

            if subcmd == "new":
                sess_name = _extract_flag_value(sub_args, "-s") or "default"
                gpu_tier = _extract_flag_value(sub_args, "--gpu") or "T4"
                high_mem = "--high-mem" in sub_args
                rec = {
                    "session_name": sess_name,
                    "gpu_tier": gpu_tier,
                    "high_mem": high_mem,
                    "config_path": cfg_path,
                    "ok": False,
                }
                if new_hook is not None:
                    hooked = new_hook(rec, state)
                    if hooked is not None:
                        rec["ok"] = hooked.returncode == 0
                        if rec["ok"]:
                            _register_active(cfg_path, sess_name, rec)
                        state.created_sessions.append(rec)
                        return hooked
                if seq_queue:
                    rc, err_msg = seq_queue.pop(0)
                    rec["ok"] = rc == 0
                    if rec["ok"]:
                        _register_active(cfg_path, sess_name, rec)
                    state.created_sessions.append(rec)
                    return _completed(tokens, rc, stderr=err_msg)
                if gpu_tier in gpu_errors:
                    state.created_sessions.append(rec)
                    return _completed(tokens, 1, stderr=gpu_errors[gpu_tier])
                if (
                    max_concurrent_sessions is not None
                    and len(state.active_session_keys) >= max_concurrent_sessions
                ):
                    state.created_sessions.append(rec)
                    return _completed(
                        tokens,
                        1,
                        stderr="HTTP 412 TooManyAssignmentsError: concurrent assignment limit",
                    )
                rec["ok"] = True
                _register_active(cfg_path, sess_name, rec)
                state.created_sessions.append(rec)
                return _completed(tokens, 0, stdout=f"Session {sess_name} started ({gpu_tier})\n")

            if subcmd == "upload":
                sess_name = _extract_flag_value(sub_args, "-s") or "default"
                # ["upload", "-s", sess, local_path, remote_path]
                local_path = sub_args[-2] if len(sub_args) >= 2 else ""
                remote_path = sub_args[-1] if len(sub_args) >= 1 else ""
                data = Path(local_path).read_bytes() if local_path and Path(local_path).is_file() else b""
                tar_members = _inspect_tar_members(data)
                text: str | None = None
                if tar_members is None:
                    with contextlib.suppress(UnicodeDecodeError):
                        text = data.decode("utf-8")
                rec = {
                    "session_name": sess_name,
                    "config_path": cfg_path,
                    "local_path": local_path,
                    "remote_path": remote_path,
                    "data": data,
                    "text": text,
                    "tar_members": tar_members,
                }
                state.uploads.append(rec)
                if text is not None:
                    if remote_path.endswith("requests.jsonl"):
                        reqs = [
                            json.loads(ln)
                            for ln in text.splitlines()
                            if ln.strip()
                        ]
                        reqs_by_key[(cfg_path, sess_name)] = reqs
                        state.last_requests_by_session[sess_name] = reqs
                        if cfg_path is None:
                            cleared_bare_reqs.pop(sess_name, None)
                        else:
                            cleared_bare_reqs[sess_name] = reqs
                    elif remote_path.endswith("batch.json"):
                        with contextlib.suppress(json.JSONDecodeError):
                            parsed = json.loads(text)
                            batch_by_key[(cfg_path, sess_name)] = parsed
                            state.last_batch_by_session[sess_name] = parsed
                            if cfg_path is None:
                                cleared_bare_batch.pop(sess_name, None)
                            else:
                                cleared_bare_batch[sess_name] = parsed
                return _completed(tokens, 0, stdout="uploaded\n")

            if subcmd == "install":
                sess_name = _extract_flag_value(sub_args, "-s") or ""
                pkgs = sub_args[2:] if len(sub_args) >= 2 and sub_args[0] == "-s" else list(sub_args)
                rec = {
                    "session_name": sess_name,
                    "config_path": cfg_path,
                    "packages": list(pkgs),
                }
                state.installs.append(rec)
                if install_hook is not None:
                    hooked = install_hook(rec, state)
                    if hooked is not None:
                        return hooked
                return _completed(tokens, 0, stdout="installed\n")

            if subcmd == "exec":
                sess_name = _extract_flag_value(sub_args, "-s") or ""
                script_path = _extract_flag_value(sub_args, "-f") or ""
                timeout_str = _extract_flag_value(sub_args, "--timeout") or "0"
                env_map = _extract_env_pairs(sub_args)
                state.clock[0] += float(exec_advance_sec)
                rec = {
                    "session_name": sess_name,
                    "config_path": cfg_path,
                    "script_path": script_path,
                    "script_name": Path(script_path).name if script_path else "",
                    "timeout": float(timeout_str),
                    "env": env_map,
                }
                state.execs.append(rec)
                if exec_hook is not None:
                    hooked = exec_hook(rec, state)
                    if hooked is not None:
                        return hooked
                return _completed(tokens, 0, stdout="ok\n")

            if subcmd == "download":
                sess_name = _extract_flag_value(sub_args, "-s") or "default"
                # ["download", "-s", sess, remote_path, local_path]
                remote_path = sub_args[-2] if len(sub_args) >= 2 else ""
                local_path = sub_args[-1] if len(sub_args) >= 1 else ""
                rec = {
                    "session_name": sess_name,
                    "config_path": cfg_path,
                    "remote_path": remote_path,
                    "local_path": local_path,
                }
                state.downloads.append(rec)
                if download_hook is not None and download_hook(rec, state):
                    return _completed(tokens, 0, stdout="downloaded\n")

                dest = Path(local_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if remote_path.endswith("responses.jsonl"):
                    reqs = _lookup_reqs(cfg_path, sess_name)
                    lines = []
                    for r in reqs:
                        model_obj = r.get("model", {})
                        model_id = (
                            model_obj.get("model_id", "mock/model")
                            if isinstance(model_obj, dict)
                            else str(model_obj)
                        )
                        lines.append(
                            json.dumps(
                                {
                                    "request_id": r.get("request_id", "req-0"),
                                    "task_id": r.get("task_id", "task-0"),
                                    "model_id": model_id,
                                    "completions": [default_completion],
                                    "finish_reasons": ["stop"],
                                }
                            )
                        )
                    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                elif remote_path.endswith("result.json"):
                    batch = _lookup_batch(cfg_path, sess_name)
                    res_obj = {
                        "batch_id": batch.get("batch_id", "b-0"),
                        "step": int(batch.get("step", 0)),
                        "role": batch.get("role", "red"),
                        "algorithm": batch.get("algorithm", "gspo"),
                        "loss": 0.12,
                        "kl_divergence": 0.01,
                        "mean_reward": 0.5,
                        "checkpoint_path": "/content/remote_ckpt",
                    }
                    dest.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
                elif remote_path.endswith(".tar.gz"):
                    batch = _lookup_batch(cfg_path, sess_name)
                    with tarfile.open(dest, "w:gz") as tar:
                        cfg_bytes = json.dumps({"peft_type": "LORA", "r": 4}).encode("utf-8")
                        info = tarfile.TarInfo("adapter_config.json")
                        info.size = len(cfg_bytes)
                        tar.addfile(info, io.BytesIO(cfg_bytes))
                        model_obj = batch.get("model", {})
                        if isinstance(model_obj, dict) and model_obj.get("arch_mods"):
                            man_bytes = json.dumps(
                                {"specs": model_obj["arch_mods"], "reports": []}
                            ).encode("utf-8")
                            minfo = tarfile.TarInfo("arch_mods_manifest.json")
                            minfo.size = len(man_bytes)
                            tar.addfile(minfo, io.BytesIO(man_bytes))
                return _completed(tokens, 0, stdout="downloaded\n")

            if subcmd == "run":
                gpu_tier = _extract_flag_value(sub_args, "--gpu") or "T4"
                sess_name = _extract_flag_value(sub_args, "-s")
                high_mem = "--high-mem" in sub_args
                keep = "--keep" in sub_args
                env_map = _extract_env_pairs(sub_args)
                input_b64 = _extract_flag_value(sub_args, "--input-b64")
                state.clock[0] += float(exec_advance_sec)

                # Locate positional script_path after known flags.
                idx = 0
                value_flags = {"--gpu", "--timeout", "-s", "--env"}
                bool_flags = {"--high-mem", "--keep"}
                while idx < len(sub_args):
                    tok = sub_args[idx]
                    if tok in value_flags:
                        idx += 2
                    elif tok in bool_flags:
                        idx += 1
                    else:
                        break
                script_path = sub_args[idx] if idx < len(sub_args) else ""
                script_args = sub_args[idx + 1 :] if idx + 1 < len(sub_args) else []
                state.runs.append(
                    {
                        "config_path": cfg_path,
                        "gpu_tier": gpu_tier,
                        "high_mem": high_mem,
                        "keep": keep,
                        "session_name": sess_name,
                        "script_path": script_path,
                        "env": env_map,
                        "script_args": list(script_args),
                    }
                )
                if gpu_tier in gpu_errors:
                    return _completed(tokens, 1, stderr=gpu_errors[gpu_tier])

                resp_lines: list[str] = []
                if input_b64:
                    raw_jsonl = gzip.decompress(base64.b64decode(input_b64)).decode("utf-8")
                    for ln in raw_jsonl.splitlines():
                        if not ln.strip():
                            continue
                        r = json.loads(ln)
                        model_obj = r.get("model", {})
                        model_id = (
                            model_obj.get("model_id", "mock/model")
                            if isinstance(model_obj, dict)
                            else str(model_obj)
                        )
                        resp_lines.append(
                            json.dumps(
                                {
                                    "request_id": r.get("request_id", "req-0"),
                                    "task_id": r.get("task_id", "task-0"),
                                    "model_id": model_id,
                                    "completions": [default_completion],
                                    "finish_reasons": ["stop"],
                                }
                            )
                        )
                stdout = (
                    f"{JSONL_BEGIN_MARKER}\n"
                    + "\n".join(resp_lines)
                    + (f"\n{JSONL_END_MARKER}\n" if resp_lines else f"{JSONL_END_MARKER}\n")
                )
                return _completed(tokens, 0, stdout=stdout)

            if subcmd == "stop":
                sess_name = _extract_flag_value(sub_args, "-s") or "default"
                removed_key = _unregister_active(cfg_path, sess_name)
                stopped_reqs = reqs_by_key.pop((cfg_path, sess_name), None)
                stopped_batch = batch_by_key.pop((cfg_path, sess_name), None)
                if removed_key is not None and removed_key != (cfg_path, sess_name):
                    stopped_reqs = reqs_by_key.pop(removed_key, stopped_reqs)
                    stopped_batch = batch_by_key.pop(removed_key, stopped_batch)
                if cfg_path is None:
                    if sess_name in state.last_requests_by_session:
                        cleared_bare_reqs[sess_name] = state.last_requests_by_session[sess_name]
                    if sess_name in state.last_batch_by_session:
                        cleared_bare_batch[sess_name] = state.last_batch_by_session[sess_name]
                else:
                    if (
                        stopped_reqs is not None
                        and state.last_requests_by_session.get(sess_name) is stopped_reqs
                    ):
                        cleared_bare_reqs[sess_name] = stopped_reqs
                    if (
                        stopped_batch is not None
                        and state.last_batch_by_session.get(sess_name) is stopped_batch
                    ):
                        cleared_bare_batch[sess_name] = stopped_batch
                state.stopped_sessions.append(sess_name)
                return _completed(tokens, 0, stdout=f"Session {sess_name} stopped\n")

            return _completed(tokens, 1, stderr=f"Unknown mock colab subcommand: {subcmd}")

    return _runner, state


# ---------------------------------------------------------------------------
# Redaction & Leak Scanner Helpers
# ---------------------------------------------------------------------------

# Concatenated fragments prevent this scanner itself from tripping naive repo-wide greps.
FORBIDDEN_EVIDENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "host_workspace_path": re.compile(r"/home/" + r"antigravity\b"),
    "colab_vm_assignment_id": re.compile(
        r"\bgpu-(?:g4|l4|t4|a100|h100)-s-[a-z0-9-]+\b",
        re.IGNORECASE,
    ),
    "secret_or_api_token": re.compile(
        r"(?:"
        r"ghp_[A-Za-z0-9]{8,}"
        r"|github_pat_[A-Za-z0-9_]{8,}"
        r"|hf_[A-Za-z0-9]{20,}"
        r"|ya29\.[A-Za-z0-9._-]{8,}"
        r"|AIza[0-9A-Za-z_-]{12,}"
        r"|sk-[A-Za-z0-9_-]{16,}"
        r"|Bearer\s+[A-Za-z0-9._-]{16,}"
        r")"
    ),
    "ephemeral_tmp_config_path": re.compile(
        r"/tmp/(?:" + r"colab_|g4_cell_|l4_cell_|t4_cell_)"
    ),
}


def scan_paths_for_leaks(
    paths: Sequence[str | Path] | str | Path,
    *,
    patterns: Mapping[str, re.Pattern[str]] | None = None,
) -> list[str]:
    """Recursively scan files/dirs for forbidden paths, VM IDs, or tokens.

    Returns deterministically ordered ``"{path}:{line}:{pattern_name}"`` strings
    without ever echoing matched secret text. Skips binary files (NUL in first 4 KiB).
    """
    active_patterns = patterns if patterns is not None else FORBIDDEN_EVIDENCE_PATTERNS
    raw_items: list[Path] = (
        [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    )

    candidate_files: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        if not item.exists():
            continue
        targets = (
            [item]
            if item.is_file()
            else [p for p in sorted(item.rglob("*")) if p.is_file()]
        )
        for fp in targets:
            resolved = fp.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidate_files.append(fp)

    findings: list[str] = []
    for fp in candidate_files:
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        resolved = fp.resolve()
        display = (
            resolved.relative_to(REPO_ROOT).as_posix()
            if resolved.is_relative_to(REPO_ROOT)
            else str(fp)
        )
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat_name, rx in active_patterns.items():
                if rx.search(line):
                    findings.append(f"{display}:{lineno}:{pat_name}")
    return findings


def copy_toy_model(model: nn.Module) -> nn.Module:
    """Return an isolated deep copy of a CPU toy model."""
    return copy.deepcopy(model)


__all__ = [
    "ANTICHEAT_EXPLOITS",
    "CI_WORKFLOW_PATH",
    "CONFIGS_DIR",
    "DOCS_DIR",
    "EVIDENCE_DIR",
    "FORBIDDEN_EVIDENCE_PATTERNS",
    "ONE_BLOCK_ABI_H",
    "ONE_BLOCK_C",
    "ONE_BLOCK_DRIVER_C",
    "PACKAGE_DIR",
    "RECURSIVE_ABI_H",
    "RECURSIVE_C",
    "RECURSIVE_DRIVER_C",
    "RECURSIVE_RAW_FN_C",
    "REPO_ROOT",
    "SANDBOX_ESCAPE_PAYLOADS",
    "SRC_DIR",
    "TABLE_HEAVY_ABI_H",
    "TABLE_HEAVY_C",
    "TABLE_HEAVY_DRIVER_C",
    "VERIFIER_IMAGE",
    "MockChatTokenizer",
    "MockColabCLIState",
    "ToyCausalLM",
    "ToyClippableLinear",
    "ToyMoECausalLM",
    "ToyPeftWrapper",
    "ToyQwen3MoeLM",
    "ToyQwen3_5MoeLM",
    "build_tsan_multithread_driver",
    "compile_and_run_tsan",
    "copy_toy_model",
    "docker_image_available",
    "docker_list_red_sessions",
    "make_mock_colab_cli_runner",
    "parse_colab_argv",
    "require_attr",
    "require_module",
    "resolve_arch_mod_name",
    "run_docker_airgapped",
    "scan_paths_for_leaks",
    "verify_r2_cfg_blinding",
]
