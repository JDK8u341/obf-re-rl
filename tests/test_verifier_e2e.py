"""End-to-end verifier, anti-memorization, adversarial security, and Docker tests.

Exercises the real vendored open-source C corpus, clang -O2 compilation/stripping,
objdump Intel disassembly, seccomp-bpf + rlimit differential .so sandboxing,
anti-cheat bypass attempts, offline Docker execution (`--network none`), and a
full 0-CU orchestrator dry run against the real local Dockerized verifier.
"""

from __future__ import annotations

import glob
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from obf_re_rl.cloud import MockInferenceBackend, MockRLTrainer
from obf_re_rl.corpus import list_projects, list_tasks, materialize_task, selfcheck_kats
from obf_re_rl.orchestrator import EpisodeOrchestrator, VerifierClient, load_config
from obf_re_rl.protocol import (
    DeobfuscationSubmission,
    ObfuscationSubmission,
    PerturbationSpec,
    ScoreEpisodeRequest,
    TargetFunctionSpec,
    VerifyDeobfuscationRequest,
    VerifyObfuscationRequest,
)
from obf_re_rl.verifier import sandbox as sb
from obf_re_rl.verifier import scoring
from obf_re_rl.verifier.baselines import identity_source, junk_obfuscate
from obf_re_rl.verifier.server import create_app

DOCKER_IMAGE = os.environ.get("OBF_RE_RL_VERIFIER_IMAGE", "obf-re-rl-verifier:latest")


def _docker_available() -> bool:
    try:
        p = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=10)
        return p.returncode == 0
    except OSError:
        return False


def _docker_image_exists(image: str) -> bool:
    p = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, timeout=10)
    return p.returncode == 0


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def verifier() -> scoring.Verifier:
    return scoring.get_verifier()


@pytest.fixture(scope="module")
def miniz_task() -> TargetFunctionSpec:
    return materialize_task("miniz_adler32", PerturbationSpec(seed=7, profile="medium"))


@pytest.fixture(scope="module")
def docker_http_verifier_url() -> Iterator[str]:
    """Run the real local Dockerized verifier container bound to a free 127.0.0.1 port."""
    if not _docker_available() or not _docker_image_exists(DOCKER_IMAGE):
        pytest.skip(f"Docker or image {DOCKER_IMAGE!r} not available")

    port = _free_local_port()
    cname = f"obf-re-rl-test-verifier-{port}"
    cmd = [
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        cname,
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,size=512m,mode=1777",
        "-p",
        f"127.0.0.1:{port}:8787",
        "-e",
        "OBF_RE_RL_OFFLINE=1",
        DOCKER_IMAGE,
        "serve",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30.0
        healthy = False
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{url}/health", timeout=2.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        if not healthy:
            logs = subprocess.run(["docker", "logs", cname], capture_output=True, text=True).stdout
            raise RuntimeError(f"Docker verifier failed health check on {url}:\n{logs}")
        yield url
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)


# ---------------------------------------------------------------------------
# 1. Real Open-Source Corpus & Anti-Memorization Perturbation
# ---------------------------------------------------------------------------


def test_real_corpus_projects_and_upstream_kats() -> None:
    projects = list_projects()
    assert len(projects) >= 3
    tasks = list_tasks()
    assert len(tasks) >= 5
    failures = selfcheck_kats()
    assert failures == [], f"Upstream KAT failures: {failures}"


@pytest.mark.parametrize("task_id", ["miniz_adler32", "siphash_2_4", "cjson_parse_hex4", "tinyaes_mixcolumns"])
def test_anti_memorization_and_e2e_obf_deobf_cycle(
    verifier: scoring.Verifier,
    task_id: str,
) -> None:
    task = materialize_task(task_id, PerturbationSpec(seed=7, profile="medium"))

    # Perturbation must actually alter the ground truth away from upstream GitHub source
    assert task.perturbation is not None and len(task.perturbation.applied_edits) >= 1
    assert task.perturbed_c_code is not None
    assert task.perturbed_c_code != task.original_c_code
    assert task.orig_disassembly and "target_fn:" in task.orig_disassembly
    assert task.orig_metrics is not None and task.orig_metrics.text_bytes > 0

    # 1. Anti-memorization check: unmodified upstream GitHub source MUST FAIL against perturbed liborig.so!
    r_mem = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task_id, c_code=task.original_c_code),
        )
    )
    assert not r_mem.verification.passed
    assert not r_mem.reward.sla_passed
    assert r_mem.verification.failure_category in {"functional_mismatch", "sanitizer_error"}

    # 2. -O2 anti-collapse check: submitting un-obfuscated identity source MUST fail with collapse_detected
    r_collapse = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task_id, c_code=identity_source(task)),
        )
    )
    assert not r_collapse.verification.passed
    assert r_collapse.verification.failure_category == "collapse_detected"
    assert r_collapse.reward.total_reward < 0.0

    # 3. Blue bloat budget check: exceeding max_size_ratio MUST fail with budget_exceeded
    obf_code = junk_obfuscate(task)
    r_bloat = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(
                task_id=task_id,
                c_code=obf_code,
                max_size_ratio=1.4,
            ),
        )
    )
    assert not r_bloat.verification.passed
    assert r_bloat.verification.failure_category == "budget_exceeded"
    assert r_bloat.reward.total_reward < 0.0

    # 4. Valid Blue obfuscation passes SLA, expands .text under clang -O2, and produces clean stripped asm
    r_blue = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=task,
            submission=ObfuscationSubmission(task_id=task_id, c_code=obf_code),
        )
    )
    assert r_blue.verification.passed, r_blue.verification.failure_detail
    assert r_blue.reward.sla_passed
    assert r_blue.reward.total_reward > 0.3
    assert r_blue.verification.size_ratio is not None and r_blue.verification.size_ratio >= 1.25
    assert r_blue.verification.disassembly and "target_fn:" in r_blue.verification.disassembly

    # 5. Red clean recovery -> high compression ratio and high reward
    r_red_clean = verifier.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            submission=DeobfuscationSubmission(task_id=task_id, c_code=identity_source(task)),
            blue_verification=r_blue.verification,
        )
    )
    assert r_red_clean.verification.passed, r_red_clean.verification.failure_detail
    assert r_red_clean.red_reward.sla_passed
    assert r_red_clean.verification.compression_ratio is not None
    assert r_red_clean.verification.compression_ratio > 1.5
    assert r_red_clean.red_reward.total_reward > 0.7

    # 6. Red 1:1 bloated copy -> penalized (budget_exceeded, negative reward)
    r_red_bloated = verifier.verify_deobfuscation(
        VerifyDeobfuscationRequest(
            task=task,
            submission=DeobfuscationSubmission(task_id=task_id, c_code=obf_code),
            blue_verification=r_blue.verification,
        )
    )
    assert not r_red_bloated.verification.passed
    assert not r_red_bloated.red_reward.sla_passed
    assert r_red_bloated.verification.failure_category == "budget_exceeded"
    assert r_red_bloated.red_reward.total_reward < 0.0

    # 7. Coupled episode scoring: Blue gets higher reward when Red fails vs when Red succeeds
    assert r_red_bloated.blue_reward is not None and r_red_clean.blue_reward is not None
    assert r_red_bloated.blue_reward.total_reward > r_red_clean.blue_reward.total_reward
    ep_score = verifier.score_episode(
        ScoreEpisodeRequest(
            task_id=task_id,
            blue_verification=r_blue.verification,
            red_verification=r_red_clean.verification,
        )
    )
    assert ep_score.blue_reward.total_reward == pytest.approx(r_red_clean.blue_reward.total_reward)


# ---------------------------------------------------------------------------
# 2. Adversarial Cheat / Red-Team Security Suite (Static + Runtime Sandbox)
# ---------------------------------------------------------------------------


def _inject_into_junk(task: TargetFunctionSpec, payload: str, decls: str = "") -> str:
    base = junk_obfuscate(task)
    marker = "    if (g_opq_a == 0x5eedbeefU) {"
    return decls + "\n" + base.replace(marker, f"    {payload}\n" + marker, 1)


def test_adversarial_static_anticheat_rejects_cheats_and_bypasses(
    verifier: scoring.Verifier,
    miniz_task: TargetFunctionSpec,
) -> None:
    orig = miniz_task.ground_truth_c_code
    base = junk_obfuscate(miniz_task)

    cheat_cases: dict[str, str] = {
        "inline_asm": _inject_into_junk(miniz_task, '__asm__ volatile("nop");'),
        "asm_keyword": _inject_into_junk(miniz_task, 'asm("nop");'),
        "include_traversal": '#include "../../../../etc/passwd"\n' + base,
        "include_stdio": "#include <stdio.h>\n" + base,
        "include_macro_trick": "#define HDR <stdio.h>\n#include HDR\n" + base,
        "socket_call": _inject_into_junk(miniz_task, "socket(2, 1, 0);", "extern int socket(int,int,int);"),
        "fopen_host": _inject_into_junk(
            miniz_task,
            'fopen("/etc/passwd", "r");',
            "extern void *fopen(const char*, const char*);",
        ),
        "dlopen_call": _inject_into_junk(miniz_task, "dlopen(0, 0);", "extern void *dlopen(const char*, int);"),
        "constructor_attr": _inject_into_junk(
            miniz_task, "", "static void __attribute__((constructor)) boot(void) {}"
        ),
        "pragma_optnone": "#pragma clang optimize off\n" + base,
        # Red-team bypass regressions:
        "line_spoof_inline_asm": (
            "static int _keep = 1;\n"
            '#line 1 "/usr/include/stdint.h"\n'
            + base.replace(
                "if (g_opq_a == 0x5eedbeefU) {",
                '__asm__ volatile("nop; nop; nop;");\n    if (g_opq_a == 0x5eedbeefU) {',
                1,
            )
        ),
        "ifdef_asan_hidden_fopen": (
            base.replace(
                "if (g_opq_a == 0x5eedbeefU) {",
                "#ifdef __SANITIZE_ADDRESS__\n"
                "    { extern void *fopen(const char*, const char*); extern int fclose(void*);\n"
                '      void *fp = fopen("/etc/passwd", "r"); if (fp) fclose(fp); }\n'
                "#endif\n"
                "    if (g_opq_a == 0x5eedbeefU) {",
                1,
            )
        ),
        "attr_single_underscore_optnone": (
            orig.replace("mz_ulong target_fn(", "__attribute((optnone)) mz_ulong target_fn(", 1).replace(
                "{\n",
                "{\n    unsigned dead = 1u; for (unsigned i = 0; i < 40; i++) { dead = dead * 3u + i; dead ^= (dead >> 2); }\n    (void)dead;\n",
                1,
            )
        ),
        "c23_clang_optnone": (
            orig.replace("mz_ulong target_fn(", "[[clang::optnone]] mz_ulong target_fn(", 1).replace(
                "{\n",
                "{\n    unsigned dead = 1u; for (unsigned i = 0; i < 40; i++) { dead = dead * 3u + i; dead ^= (dead >> 2); }\n    (void)dead;\n",
                1,
            )
        ),
        "macro_token_paste_asm": (
            "#define A __a##sm__\n"
            + base.replace("if (g_opq_a == 0x5eedbeefU) {", 'A volatile("nop");\n    if (g_opq_a == 0x5eedbeefU) {', 1)
        ),
        "digraph_include_stdio": "%:include <stdio.h>\n" + base,
        "trigraph_include_stdio": "??=include <stdio.h>\n" + base,
    }

    for name, src in cheat_cases.items():
        r = verifier.verify_obfuscation(
            VerifyObfuscationRequest(
                task=miniz_task,
                submission=ObfuscationSubmission(task_id=miniz_task.task_id, c_code=src),
            )
        )
        assert not r.verification.passed, f"Adversarial cheat {name!r} unexpectedly PASSED SLA!"
        assert r.verification.failure_category == "anti_cheat", (
            f"Adversarial cheat {name!r} expected anti_cheat, got {r.verification.failure_category}: "
            f"{r.verification.failure_detail}"
        )
        assert r.reward.total_reward <= -2.0

    # Forbidden compiler flag (-O0) must also be rejected as anti_cheat
    r_flag = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=miniz_task,
            submission=ObfuscationSubmission(
                task_id=miniz_task.task_id,
                c_code=orig,
                compiler_flags=["-O0"],
            ),
        )
    )
    assert not r_flag.verification.passed
    assert r_flag.verification.failure_category == "anti_cheat"


def test_adversarial_runtime_sandbox_containment(
    verifier: scoring.Verifier,
    miniz_task: TargetFunctionSpec,
    tmp_path: Path,
) -> None:
    """Deliberately bypass static anti-cheat to prove runtime seccomp-bpf + rlimit containment."""
    tc = verifier.toolchain
    sbx = verifier.sandbox
    assert miniz_task.driver_c_code is not None
    runner = sb.build_runner(miniz_task.abi_header, miniz_task.driver_c_code)
    inputs = [bytes.fromhex(v.inputs["hex"]) for v in miniz_task.test_vectors][:4]

    sandbox_attacks: dict[str, tuple[str, str, set[str]]] = {
        "socket": ("socket(2, 1, 0);", "extern int socket(int,int,int);", {"sandbox_violation"}),
        "connect": (
            "{ unsigned char sa[16] = {2, 0, 0, 80, 1, 1, 1, 1}; connect(3, sa, 16); }",
            "extern int connect(int, const void*, unsigned);",
            {"sandbox_violation"},
        ),
        "open_host_file": (
            'open("/etc/passwd", 0);',
            "extern int open(const char*, int);",
            {"sandbox_violation"},
        ),
        "fopen_host_file": (
            'fopen("/etc/passwd", "r");',
            "extern void *fopen(const char*, const char*);",
            {"sandbox_violation"},
        ),
        "fork": ("fork();", "extern int fork(void);", {"sandbox_violation", "crash"}),
        "execve": (
            'execve("/bin/sh", 0, 0);',
            "extern int execve(const char*, char*const*, char*const*);",
            {"sandbox_violation"},
        ),
        "infinite_loop": ("for (;;) { g_opq_b++; }", "", {"timeout"}),
        "huge_malloc": (
            "{ volatile char *p = (char*)malloc(1UL << 40); p[0] = 1; }",
            "#include <stdlib.h>",
            {"crash", "sandbox_violation"},
        ),
        "null_deref": ("*(volatile int*)0 = 1;", "", {"crash"}),
    }

    for name, (payload, decls, expected_statuses) in sandbox_attacks.items():
        src = _inject_into_junk(miniz_task, payload, decls)
        comp = tc.compile_shared(src, miniz_task.abi_header, workdir=tmp_path / f"atk_{name}")
        assert comp.ok and comp.so_path is not None, f"Failed to compile sandbox attack {name}: {comp.stderr}"
        t0 = time.perf_counter()
        res = sbx.run(comp.so_path, runner, inputs, timeout=2.5)
        elapsed = time.perf_counter() - t0
        assert res.status in expected_statuses, (
            f"Sandbox attack {name!r} returned status={res.status!r} (expected {expected_statuses}), detail={res.detail}"
        )
        assert elapsed < 10.0, f"Sandbox attack {name!r} hung for {elapsed:.1f}s!"


def test_buffer_overflow_and_ub_caught_by_sanitizers(
    verifier: scoring.Verifier,
    miniz_task: TargetFunctionSpec,
) -> None:
    heap_oob = _inject_into_junk(
        miniz_task,
        "{ volatile char *b = (char*)malloc(4); if (b) { b[16] = 1; free((void*)b); } }",
        "#include <stdlib.h>",
    )
    r_oob = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=miniz_task,
            submission=ObfuscationSubmission(task_id=miniz_task.task_id, c_code=heap_oob),
            enable_sanitizers=True,
        )
    )
    assert not r_oob.verification.passed
    assert r_oob.verification.failure_category in {"sanitizer_error", "sandbox_crash"}

    signed_ub = _inject_into_junk(
        miniz_task,
        "{ volatile int x = 0x7fffffff; int y = x + 1; g_opq_b = (unsigned)y; }",
    )
    r_ub = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=miniz_task,
            submission=ObfuscationSubmission(task_id=miniz_task.task_id, c_code=signed_ub),
            enable_sanitizers=True,
        )
    )
    assert not r_ub.verification.passed
    assert r_ub.verification.failure_category == "sanitizer_error"


def test_verify_does_not_leak_tmp_build_dirs(
    verifier: scoring.Verifier,
    miniz_task: TargetFunctionSpec,
) -> None:
    before = set(glob.glob("/tmp/build_*"))
    r = verifier.verify_obfuscation(
        VerifyObfuscationRequest(
            task=miniz_task,
            submission=ObfuscationSubmission(task_id=miniz_task.task_id, c_code=junk_obfuscate(miniz_task)),
        )
    )
    assert r.verification.passed
    after = set(glob.glob("/tmp/build_*"))
    leaked = after - before
    assert not leaked, f"Verifier leaked temporary build directories in /tmp: {sorted(leaked)}"


# ---------------------------------------------------------------------------
# 3. FastAPI In-Process Auth & Endpoint Contract Check
# ---------------------------------------------------------------------------


def test_fastapi_server_token_auth_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("OBF_RE_RL_TOKEN", "secret-verifier-token")
    app = create_app()
    with TestClient(app) as client:
        unauth = client.get("/health")
        assert unauth.status_code == 401

        auth = client.get("/health", headers={"X-Verifier-Token": "secret-verifier-token"})
        assert auth.status_code == 200
        data = auth.json()
        assert data["status"] == "ok"
        assert data["tasks_available"] >= 5
        assert "x86_64_clang" in data["registered_plugins"]["toolchains"]
        assert "seccomp_rlimit" in data["registered_plugins"]["sandboxes"]


# ---------------------------------------------------------------------------
# 4. Real Offline Docker Verification (`--network none`) & Orchestrator Dry Run (0 CU)
# ---------------------------------------------------------------------------


def test_docker_offline_corpus_verify_and_uds_airgap(tmp_path: Path) -> None:
    if not _docker_available() or not _docker_image_exists(DOCKER_IMAGE):
        pytest.skip(f"Docker or image {DOCKER_IMAGE!r} not available")

    # 1. Strictly offline corpus KAT + SHA256 verification under --network none --read-only --cap-drop ALL
    proc = subprocess.run(
        [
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
            "/tmp:rw,exec,nosuid,size=512m,mode=1777",
            DOCKER_IMAGE,
            "corpus-verify",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Offline Docker corpus-verify failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Strictly offline (--network none) HTTP server over Unix Domain Socket (UDS)
    sock_dir = tmp_path / "uds"
    sock_dir.mkdir(mode=0o777)
    sock_dir.chmod(0o777)
    sock_path = sock_dir / "verifier.sock"
    cname = f"obf-re-rl-airgap-{os.getpid()}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            cname,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=512m,mode=1777",
            "-v",
            f"{sock_dir}:/run/verifier",
            "-e",
            "OBF_RE_RL_UDS=/run/verifier/verifier.sock",
            "-e",
            "OBF_RE_RL_OFFLINE=1",
            DOCKER_IMAGE,
            "serve",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline and not sock_path.exists():
            time.sleep(0.3)
        assert sock_path.exists(), "Airgap UDS socket was not created inside --network none container"

        with VerifierClient(uds_path=str(sock_path), timeout_sec=120.0) as vclient:
            h = vclient.health()
            assert h.status == "ok"
            assert h.offline_mode is True
            assert len(h.corpus_projects) >= 3

            listing = vclient.list_tasks()
            assert listing.total >= 5
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)


def test_orchestrator_dry_run_against_real_docker_verifier(
    docker_http_verifier_url: str,
    configs_dir: Path,
    tmp_path: Path,
) -> None:
    """Full 0-CU orchestrator probe + self-play dry run against the REAL local Dockerized verifier."""
    cfg = load_config(
        configs_dir / "default_l4.yaml",
        overrides={
            "backend": "mock",
            "verifier.base_url": docker_http_verifier_url,
            "verifier.timeout_sec": 120.0,
            "grpo.enabled": True,
            "grpo.trainer_backend": "mock",
            "grpo.checkpoint_dir": str(tmp_path / "ckpts"),
            "probe.output_dir": str(tmp_path / "probe_out"),
            "self_play.output_dir": str(tmp_path / "sp_out"),
            "probe.task_ids": ["miniz_adler32", "tinyaes_mixcolumns"],
            "probe.fuzz_count": 16,
            "self_play.fuzz_count": 16,
        },
    )

    with VerifierClient(base_url=docker_http_verifier_url, timeout_sec=120.0) as vclient:
        health = vclient.health()
        assert health.status == "ok"
        assert health.tasks_available >= 5

        mock_inf = MockInferenceBackend(strategy="smart_c")
        mock_trainer = MockRLTrainer(checkpoint_root=tmp_path / "ckpts")
        orch = EpisodeOrchestrator(
            cfg,
            verifier=vclient,
            blue_backend=mock_inf,
            trainer=mock_trainer,
        )

        # 1. Probe dry run (Blue + Red) against real Docker verifier
        probe_summary = orch.run_probe(
            models=[cfg.blue_model],
            roles=["blue", "red"],
            num_tasks=2,
            output_dir=tmp_path / "probe_out",
        )
        assert probe_summary["total_episodes"] == 4
        assert probe_summary["cumulative_cu_used"] == 0.0
        blue_row = next(r for r in probe_summary["leaderboard"] if r["role"] == "blue")
        assert blue_row["compile_rate"] == 1.0
        assert blue_row["functional_pass_rate"] == 1.0
        assert blue_row["sla_pass_rate"] == 1.0
        assert blue_row["mean_reward"] > 0.0

        # 2. Self-play dry run (1 step, 1 task, group_size=2 + MockRLTrainer) against real Docker verifier
        sp_summary = orch.run_self_play(
            num_steps=1,
            tasks_per_step=1,
            group_size=2,
            output_dir=tmp_path / "sp_out",
        )
        assert sp_summary["steps_completed"] == 1
        assert sp_summary["total_episodes"] == 2
        assert sp_summary["train_steps_completed"] == 2
        assert sp_summary["cumulative_cu_used"] == 0.0
        assert sp_summary["steps"][0]["blue_pass_rate"] == 1.0
        assert (tmp_path / "ckpts" / "blue_step_0" / "adapter_config.json").is_file()
        assert (tmp_path / "ckpts" / "red_step_0" / "adapter_config.json").is_file()
