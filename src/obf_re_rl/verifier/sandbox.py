"""Strict offline sandbox for untrusted candidate shared objects.

Architecture
------------
For every task a tiny *trusted* runner executable is generated: the task's ABI
header + trusted ``driver_c_code`` + the generic ``RUNNER_MAIN_C`` below. The
runner ``dlopen``s exactly ONE candidate ``.so`` (the parent never gives it
``liborig.so`` or any source), and communicates only through stdin/stdout pipes:

    parent -> runner : frames  [u32 len][bytes] ... [0xFFFFFFFF]
    runner -> parent : frames  [u32 outlen][bytes] per input (+ timing frame in bench mode)

Hardening applied *inside* the runner, in order, before candidate code can run
any function (``.so`` constructors / init arrays are statically banned by the
scorer, and a stage-1 deny filter is active while ``dlopen`` runs):

1. drop privileges (setuid/setgid ``nobody`` when started as root), ``PR_SET_NO_NEW_PRIVS``
2. ``rlimit``: CPU time, address space, ``FSIZE=0`` (no file writes), ``NPROC=0`` (no fork),
   ``NOFILE`` small, ``CORE=0``
3. seccomp-bpf stage 1 (deny-list: network, exec, fork, ptrace, mount, ...) while ``dlopen`` resolves
   symbols with ``RTLD_NOW``
4. seccomp-bpf stage 2 (strict allow-list; any other syscall -> SIGSYS kill, including ``open``/
   ``openat``/``socket``/``execve``) installed after ``dlopen``, before the first call into
   ``target_fn``.

Seccomp filters need no privileges or user namespaces (only ``no_new_privs``), so
this works inside default (unprivileged) Docker containers. Sanitizer builds
(ASan/UBSan) cannot run under a strict allow-list, so they use the deny-list only
and are executed *after* the strict pass has already proven the artifact benign.

The sandbox is a pluggable backend registered in ``SANDBOX_REGISTRY``
(``seccomp_rlimit``); Unicorn/QEMU/Z3 style backends can register alongside it.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import struct
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..registry import SANDBOX_REGISTRY
from . import compiler as cc

RUNNER_MAIN_C = r"""
/* ---- generic runner main (trusted) ---- */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <grp.h>
#include <time.h>

#ifndef SECCOMP_RET_KILL_PROCESS
#define SECCOMP_RET_KILL_PROCESS 0x80000000U
#endif
#ifndef CLONE_THREAD
#define CLONE_THREAD 0x00010000U
#endif
#define OUT_CAP 65536
#define MAX_FRAMES 100000

#define BPF_ALLOW() BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
#define BPF_KILL() BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS)
#define BPF_ERRNO(e) BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ((e) & SECCOMP_RET_DATA))

static int install_filter(const int *nrs, int n, int allowlist, int allow_threads) {
    struct sock_filter f[256];
    int k = 0;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0);
    f[k++] = (struct sock_filter)BPF_KILL();
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1); /* x32 ABI */
    f[k++] = (struct sock_filter)BPF_KILL();
    if (!allowlist) {
#ifdef SYS_clone3
        if (allow_threads) {
            /* Force glibc clone3 -> clone fallback so clone flags are inspected below */
            f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone3, 0, 1);
            f[k++] = (struct sock_filter)BPF_ERRNO(ENOSYS);
        } else {
            f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone3, 0, 1);
            f[k++] = (struct sock_filter)BPF_KILL();
        }
#endif
        if (allow_threads) {
            /* Allow clone ONLY when CLONE_THREAD is set; kill process fork attempts */
            f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 4);
            f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0]));
            f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_THREAD, 1, 0);
            f[k++] = (struct sock_filter)BPF_KILL();
            f[k++] = (struct sock_filter)BPF_ALLOW();
        } else {
            f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 1);
            f[k++] = (struct sock_filter)BPF_KILL();
        }
    }
    for (int i = 0; i < n; i++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)nrs[i], 0, 1);
        f[k++] = allowlist ? (struct sock_filter)BPF_ALLOW() : (struct sock_filter)BPF_KILL();
    }
    f[k++] = allowlist ? (struct sock_filter)BPF_KILL() : (struct sock_filter)BPF_ALLOW();
    struct sock_fprog prog = {.len = (unsigned short)k, .filter = f};
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog);
}

static const int DENY_SYSCALLS[] = {
    SYS_socket, SYS_connect, SYS_accept, SYS_accept4, SYS_bind, SYS_listen, SYS_sendto, SYS_recvfrom,
    SYS_sendmsg, SYS_recvmsg, SYS_socketpair, SYS_execve, SYS_execveat, SYS_fork, SYS_vfork,
    SYS_ptrace, SYS_mount, SYS_umount2, SYS_chroot, SYS_pivot_root, SYS_unlink, SYS_unlinkat,
    SYS_rename, SYS_renameat, SYS_mkdir, SYS_rmdir, SYS_chmod, SYS_fchmod, SYS_chown, SYS_symlink,
    SYS_link, SYS_kill, SYS_tkill, SYS_tgkill, SYS_setuid, SYS_setgid, SYS_keyctl, SYS_bpf,
    SYS_perf_event_open, SYS_process_vm_readv, SYS_process_vm_writev, SYS_unshare, SYS_setns,
    SYS_reboot, SYS_init_module, SYS_finit_module, SYS_kexec_load, SYS_userfaultfd,
};

static const int ALLOW_SYSCALLS[] = {
    SYS_read, SYS_write, SYS_close, SYS_mmap, SYS_munmap, SYS_mremap, SYS_brk, SYS_mprotect,
    SYS_madvise, SYS_futex, SYS_clock_gettime, SYS_gettimeofday, SYS_exit, SYS_exit_group,
    SYS_rt_sigreturn, SYS_sched_yield, SYS_getrandom, SYS_rt_sigprocmask, SYS_nanosleep,
#ifdef SYS_rseq
    SYS_rseq,
#endif
};

static void die(int code, const char *msg) {
    ssize_t r = write(2, msg, strlen(msg));
    (void)r;
    _exit(code);
}

static int read_full(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}
static int write_full(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n) {
        ssize_t r = write(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void set_rl(int res, rlim_t v) {
    struct rlimit rl = {v, v};
    if (setrlimit(res, &rl) != 0) die(97, "runner: setrlimit failed\n");
}

typedef struct {
    int tid;
    int nframes;
    int reps;
    int apply_stage2;
    uint8_t **frames;
    const uint32_t *lens;
    pthread_barrier_t *barrier;
    uint8_t **out_bufs;
    uint32_t *out_lens;
    int alloc_err;
    int mismatch;
} mt_worker_arg_t;

static void *mt_worker(void *vp) {
    mt_worker_arg_t *a = (mt_worker_arg_t *)vp;
    uint8_t *scratch = (uint8_t *)calloc(1, OUT_CAP);
    if (!scratch) a->alloc_err = 1;
    if (a->apply_stage2 &&
        install_filter(ALLOW_SYSCALLS, (int)(sizeof(ALLOW_SYSCALLS) / sizeof(int)), 1, 0) != 0) {
        die(95, "runner: seccomp stage2 unavailable in worker\n");
    }
    pthread_barrier_wait(a->barrier);
    if (a->alloc_err) return NULL;
    size_t prev_ol = 0;
    for (int r = 0; r < a->reps; r++) {
        for (int i = 0; i < a->nframes; i++) {
            int idx = (i + a->tid) % a->nframes;
            if (prev_ol) memset(scratch, 0, prev_ol);
            size_t ol = drv_run(a->frames[idx], a->lens[idx], scratch, OUT_CAP);
            if (ol > OUT_CAP) ol = OUT_CAP;
            prev_ol = ol;
            if (r == 0) {
                uint8_t *copy = (uint8_t *)malloc(ol ? ol : 1);
                if (!copy) {
                    a->alloc_err = 1;
                    free(scratch);
                    return NULL;
                }
                if (ol) memcpy(copy, scratch, ol);
                a->out_bufs[idx] = copy;
                a->out_lens[idx] = (uint32_t)ol;
            } else {
                if ((uint32_t)ol != a->out_lens[idx] ||
                    (ol && memcmp(a->out_bufs[idx], scratch, ol) != 0)) {
                    a->mismatch = 1;
                }
            }
        }
    }
    free(scratch);
    return NULL;
}

int main(int argc, char **argv) {
    const char *so = NULL;
    int san = 0, no_seccomp = 0, bench = 0, threads = 1, reps = 1;
    long cpu = 5, mem_mb = 512;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--san")) san = 1;
        else if (!strcmp(argv[i], "--no-seccomp")) no_seccomp = 1;
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atol(argv[++i]);
        else if (!strcmp(argv[i], "--mem") && i + 1 < argc) mem_mb = atol(argv[++i]);
        else so = argv[i];
    }
    if (!so) die(99, "runner: missing so path\n");
    if (threads < 1) threads = 1;
    if (threads > 16) threads = 16;
    if (reps < 1) reps = 1;
    if (reps > 1000) reps = 1000;
    int mt = (threads > 1 && bench == 0);

    /* read every input frame BEFORE locking down */
    uint8_t **frames = (uint8_t **)calloc(MAX_FRAMES, sizeof(uint8_t *));
    uint32_t *lens = (uint32_t *)calloc(MAX_FRAMES, sizeof(uint32_t));
    int nframes = 0;
    for (;;) {
        uint32_t len;
        if (read_full(0, &len, 4) != 0) die(96, "runner: truncated input\n");
        if (len == 0xFFFFFFFFu) break;
        if (nframes >= MAX_FRAMES || len > (1u << 24)) die(96, "runner: bad frame\n");
        frames[nframes] = (uint8_t *)malloc(len ? len : 1);
        if (len && read_full(0, frames[nframes], len) != 0) die(96, "runner: truncated frame\n");
        lens[nframes++] = len;
    }

    if (geteuid() == 0) {
        if (setgroups(0, NULL) != 0 || setgid(65534) != 0 || setuid(65534) != 0) die(98, "runner: cannot drop privileges\n");
    }
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    set_rl(RLIMIT_CORE, 0);
    set_rl(RLIMIT_FSIZE, 0);
    if (!mt) set_rl(RLIMIT_NPROC, 0);
    {
        struct rlimit cl = {(rlim_t)cpu, (rlim_t)cpu + 1};
        setrlimit(RLIMIT_CPU, &cl);
    }
    if (!san) {
        set_rl(RLIMIT_AS, (rlim_t)mem_mb << 20);
        set_rl(RLIMIT_NOFILE, 16);
    }
    if (!no_seccomp && install_filter(DENY_SYSCALLS, (int)(sizeof(DENY_SYSCALLS) / sizeof(int)), 0, mt) != 0)
        die(95, "runner: seccomp stage1 unavailable\n");

    void *h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { const char *e = dlerror(); die(94, e ? e : "dlopen failed\n"); }
    void *sym = dlsym(h, "target_fn");
    if (!sym) die(93, "runner: target_fn missing\n");
    g_fn_ptr = (__typeof__(g_fn_ptr))sym;

    if (!mt && !san && !no_seccomp &&
        install_filter(ALLOW_SYSCALLS, (int)(sizeof(ALLOW_SYSCALLS) / sizeof(int)), 1, 0) != 0)
        die(95, "runner: seccomp stage2 unavailable\n");

    if (mt) {
        if (nframes == 0) _exit(0);
        pthread_t tids[16];
        mt_worker_arg_t args[16];
        pthread_barrier_t barrier;
        if (pthread_barrier_init(&barrier, NULL, (unsigned)threads) != 0)
            die(91, "runner: pthread_barrier_init failed\n");
        for (int t = 0; t < threads; t++) {
            memset(&args[t], 0, sizeof(args[t]));
            args[t].tid = t;
            args[t].nframes = nframes;
            args[t].reps = reps;
            args[t].apply_stage2 = (!san && !no_seccomp);
            args[t].frames = frames;
            args[t].lens = lens;
            args[t].barrier = &barrier;
            args[t].out_bufs = (uint8_t **)calloc((size_t)nframes, sizeof(uint8_t *));
            args[t].out_lens = (uint32_t *)calloc((size_t)nframes, sizeof(uint32_t));
            if (!args[t].out_bufs || !args[t].out_lens) die(92, "runner: out of memory\n");
        }
        for (int t = 0; t < threads; t++) {
            if (pthread_create(&tids[t], NULL, mt_worker, &args[t]) != 0)
                die(91, "runner: pthread_create failed\n");
        }
        for (int t = 0; t < threads; t++) pthread_join(tids[t], NULL);
        for (int t = 0; t < threads; t++) {
            if (args[t].alloc_err) die(92, "runner: worker allocation failed\n");
            if (args[t].mismatch) die(89, "runner: multi-threaded non-deterministic output across reps\n");
        }
        for (int t = 1; t < threads; t++) {
            for (int i = 0; i < nframes; i++) {
                if (args[t].out_lens[i] != args[0].out_lens[i] ||
                    (args[0].out_lens[i] && memcmp(args[t].out_bufs[i], args[0].out_bufs[i], args[0].out_lens[i]) != 0)) {
                    die(89, "runner: multi-threaded non-deterministic output across threads\n");
                }
            }
        }
        for (int i = 0; i < nframes; i++) {
            uint32_t l32 = args[0].out_lens[i];
            if (write_full(1, &l32, 4) != 0 || (l32 && write_full(1, args[0].out_bufs[i], l32) != 0)) _exit(92);
        }
        _exit(0);
    }

    uint8_t *out = (uint8_t *)malloc(OUT_CAP);
    memset(out, 0, OUT_CAP);
    if (bench > 0) {
        /* warm up once, then time `bench` passes over all vectors */
        for (int i = 0; i < nframes; i++) (void)drv_run(frames[i], lens[i], out, OUT_CAP);
        uint64_t t0 = now_ns();
        for (int r = 0; r < bench; r++)
            for (int i = 0; i < nframes; i++) (void)drv_run(frames[i], lens[i], out, OUT_CAP);
        uint64_t dt = now_ns() - t0;
        uint32_t tag = 8;
        write_full(1, &tag, 4);
        write_full(1, &dt, 8);
        _exit(0);
    }
    if (reps == 1) {
        for (int i = 0; i < nframes; i++) {
            size_t ol = drv_run(frames[i], lens[i], out, OUT_CAP);
            if (ol > OUT_CAP) ol = OUT_CAP;
            uint32_t l32 = (uint32_t)ol;
            if (write_full(1, &l32, 4) != 0 || write_full(1, out, ol) != 0) _exit(92);
        }
        _exit(0);
    }
    if (nframes == 0) _exit(0);
    uint8_t **st_bufs = (uint8_t **)calloc((size_t)nframes, sizeof(uint8_t *));
    uint32_t *st_lens = (uint32_t *)calloc((size_t)nframes, sizeof(uint32_t));
    if (!st_bufs || !st_lens) die(92, "runner: out of memory\n");
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < nframes; i++) {
            memset(out, 0, OUT_CAP);
            size_t ol = drv_run(frames[i], lens[i], out, OUT_CAP);
            if (ol > OUT_CAP) ol = OUT_CAP;
            if (r == 0) {
                uint8_t *copy = (uint8_t *)malloc(ol ? ol : 1);
                if (!copy) die(92, "runner: out of memory\n");
                if (ol) memcpy(copy, out, ol);
                st_bufs[i] = copy;
                st_lens[i] = (uint32_t)ol;
            } else if ((uint32_t)ol != st_lens[i] || (ol && memcmp(st_bufs[i], out, ol) != 0)) {
                die(89, "runner: non-deterministic output across reps\n");
            }
        }
    }
    for (int i = 0; i < nframes; i++) {
        uint32_t l32 = st_lens[i];
        if (write_full(1, &l32, 4) != 0 || (l32 && write_full(1, st_bufs[i], l32) != 0)) _exit(92);
    }
    _exit(0);
}
"""

RUNNER_PRELUDE = r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
"""


def runner_source(abi_header: str, driver_c: str) -> str:
    """Compose the trusted runner translation unit."""
    return (
        RUNNER_PRELUDE
        + "\n/* ---- task ABI ---- */\n"
        + abi_header
        + "\n/* calls into the candidate go through a dlsym'd pointer */\n"
        + "static __typeof__(&target_fn) g_fn_ptr;\n#define target_fn (*g_fn_ptr)\n"
        + "\n/* ---- trusted task driver ---- */\n"
        + driver_c
        + "\n"
        + RUNNER_MAIN_C
    )


def build_runner(
    abi_header: str,
    driver_c: str,
    *,
    sanitize: bool = False,
    sanitizer: str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Compile (or fetch from cache) the runner executable for a task driver."""
    mode = sanitizer if sanitizer is not None else ("asan_ubsan" if sanitize else "none")
    if not isinstance(mode, str) or mode not in ("none", "asan_ubsan", "tsan"):
        raise ValueError(
            f"unsupported sanitizer mode: {mode!r} (expected 'none', 'asan_ubsan', or 'tsan')"
        )
    src = runner_source(abi_header, driver_c)
    cache_tag = {"none": "plain", "asan_ubsan": "san", "tsan": "tsan"}[mode]
    key = cc.sha256_text("runner-v4", src, cache_tag)
    hit = cc.cache_lookup(key, "runner")
    if hit:
        return hit
    clang = cc.find_tool("clang", "OBF_RE_RL_CLANG")
    with tempfile.TemporaryDirectory(prefix="runner_") as td:
        d = Path(td)
        (d / "runner.c").write_text(src, encoding="utf-8")
        flags = ["-O1", "-w", "-std=gnu11", "-fno-stack-protector"]
        if mode == "asan_ubsan":
            flags += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        elif mode == "tsan":
            flags += ["-fsanitize=thread", "-fno-omit-frame-pointer"]
        out = d / "runner"
        p = cc.run_tool(
            [clang, *flags, "-o", str(out), str(d / "runner.c"), "-ldl", "-lpthread"],
            cwd=d,
            timeout=timeout,
            mem_mb=4096,
        )
        if p.returncode != 0:
            raise cc.ToolError(f"runner build failed: {p.stderr[-2000:]}")
        return cc.cache_store(key, "runner", out)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class SandboxResult:
    status: str  # ok | timeout | crash | sandbox_violation | load_error | internal_error | sandbox_unavailable
    outputs: list[bytes] = field(default_factory=list)
    detail: str = ""
    returncode: int | None = None
    signal: int | None = None
    wall_ms: float = 0.0
    bench_ns: int | None = None
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _sig_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return str(sig)


class SandboxBackend(ABC):
    """Pluggable execution backend for untrusted candidate artifacts."""

    name = "abstract"

    @abstractmethod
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
    ) -> SandboxResult: ...

    def describe(self) -> str:
        return self.name


@SANDBOX_REGISTRY.register("seccomp_rlimit", overwrite=True)
class SeccompRlimitSandbox(SandboxBackend):
    name = "seccomp_rlimit"

    def __init__(self) -> None:
        # Explicit, auditable opt-out for exotic hosts (e.g. qemu-user without seccomp).
        self.no_seccomp = os.environ.get("OBF_RE_RL_SANDBOX_NO_SECCOMP") == "1"

    def describe(self) -> str:
        return "seccomp_rlimit" + ("(DEGRADED: seccomp disabled)" if self.no_seccomp else "")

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
    ) -> SandboxResult:
        eff_threads = max(1, min(16, int(threads)))
        eff_reps = max(1, min(1000, int(reps)))
        cpu_limit = (
            max(1, int(timeout) + 1)
            if eff_threads <= 1
            else max(1, int(timeout * eff_threads) + 2)
        )
        payload = b"".join(struct.pack("<I", len(b)) + b for b in inputs) + struct.pack("<I", 0xFFFFFFFF)
        # fresh private dir; the candidate .so is copied in so only ITS path is ever visible
        with tempfile.TemporaryDirectory(prefix="sbx_") as td:
            d = Path(td)
            d.chmod(0o755)
            cand = d / "libcand.so"
            shutil.copy2(so_path, cand)
            cand.chmod(0o755)
            cmd = [str(runner), "--cpu", str(cpu_limit), "--mem", str(mem_mb)]
            if sanitize or tsan:
                cmd.append("--san")
            if self.no_seccomp:
                cmd.append("--no-seccomp")
            if bench_reps:
                cmd += ["--bench", str(bench_reps)]
            if eff_threads > 1:
                cmd += ["--threads", str(eff_threads)]
            if eff_reps > 1:
                cmd += ["--reps", str(eff_reps)]
            cmd.append(str(cand))
            env: dict[str, str] = {"LC_ALL": "C"}
            if tsan:
                env["TSAN_OPTIONS"] = "halt_on_error=1:exitcode=88:second_deadlock_stack=1:symbolize=0"
            else:
                env["ASAN_OPTIONS"] = (
                    "detect_leaks=0:abort_on_error=0:exitcode=86:allocator_may_return_null=1:"
                    "hard_rss_limit_mb=1536:symbolize=0:handle_segv=1:detect_stack_use_after_return=0"
                )
                env["UBSAN_OPTIONS"] = "print_stacktrace=0:halt_on_error=1:exitcode=87"
                env["TSAN_OPTIONS"] = "halt_on_error=1:exitcode=88:second_deadlock_stack=1:symbolize=0"
            t0 = time.perf_counter()
            try:
                proc = subprocess.Popen(
                    cmd, cwd=d, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    close_fds=True, start_new_session=True,
                )
            except OSError as e:
                return SandboxResult("internal_error", detail=f"cannot start runner: {e}")
            try:
                out, err = proc.communicate(payload, timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                out, err = proc.communicate()
            except BrokenPipeError:
                out, err = proc.communicate()
                timed_out = False
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            wall = (time.perf_counter() - t0) * 1000
        rc = proc.returncode
        err_s = err.decode("utf-8", "replace")[-4000:]
        outputs, bench_ns, pos = [], None, 0
        while pos + 4 <= len(out):
            (ln,) = struct.unpack_from("<I", out, pos)
            if bench_reps and ln == 8 and pos + 12 <= len(out):
                (bench_ns,) = struct.unpack_from("<Q", out, pos + 4)
                pos += 12
                continue
            if pos + 4 + ln > len(out):
                break
            outputs.append(out[pos + 4 : pos + 4 + ln])
            pos += 4 + ln
        res = SandboxResult("ok", outputs=outputs, returncode=rc, wall_ms=wall, bench_ns=bench_ns, stderr=err_s)
        done = len(outputs)
        if timed_out or (rc is not None and rc < 0 and -rc in (signal.SIGKILL, signal.SIGXCPU)):
            res.status = "timeout"
            res.signal = None if rc is None else -rc
            res.detail = f"candidate exceeded CPU/wall limit after {done}/{len(inputs)} vectors"
            return res
        if rc is not None and rc < 0:
            res.signal = -rc
            if -rc == signal.SIGSYS:
                res.status = "sandbox_violation"
                res.detail = f"forbidden syscall blocked by seccomp (vector {done})"
            else:
                res.status = "crash"
                res.detail = f"candidate died with {_sig_name(-rc)} on vector {done}"
            return res
        if rc in (86, 87):
            res.status = "crash"
            res.detail = f"sanitizer abort on vector {done}"
            return res
        if rc == 88:
            res.status = "crash"
            res.detail = "ThreadSanitizer abort (data race or deadlock)"
            return res
        if rc == 89:
            res.status = "crash"
            res.detail = "non-deterministic output across threads/reps"
            return res
        if rc in (91, 92, 93, 94, 95, 96, 97, 98, 99):
            msgs = {
                91: "thread creation failed",
                92: "runner out of memory"
                if ("out of memory" in err_s or "allocation failed" in err_s)
                else "output pipe closed",
                93: "target_fn missing",
                94: "dlopen failed",
                95: "seccomp unavailable",
                96: "bad input framing",
                97: "setrlimit failed",
                98: "cannot drop privileges",
                99: "runner usage",
            }
            res.status = "sandbox_unavailable" if rc in (95, 97, 98) else ("load_error" if rc in (93, 94) else "internal_error")
            res.detail = f"{msgs[rc]}: {err_s.strip()[:300]}"
            return res
        if rc != 0:
            res.status = "crash"
            res.detail = f"runner exit code {rc} on vector {done}"
            return res
        if not bench_reps and done != len(inputs):
            res.status = "crash"
            res.detail = f"only {done}/{len(inputs)} outputs produced"
        return res


def get_sandbox(name: str = "seccomp_rlimit") -> SandboxBackend:
    sbx: SandboxBackend = SANDBOX_REGISTRY.create(name)
    return sbx


def sanitizer_summary(stderr: str, limit: int = 600) -> str:
    """Keep only sanitizer diagnostics so candidate stdout/stderr can't exfiltrate data."""
    keep = [
        ln
        for ln in stderr.splitlines()
        if "ERROR: AddressSanitizer" in ln
        or "WARNING: ThreadSanitizer" in ln
        or "ERROR: ThreadSanitizer" in ln
        or "runtime error" in ln
        or ln.startswith("SUMMARY:")
    ]
    return "\n".join(keep)[:limit]
