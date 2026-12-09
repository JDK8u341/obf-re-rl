"""Shared pytest hooks, 0-CU Colab subprocess firewall, and fixtures for ``tests/e2e/``."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from obf_re_rl.orchestrator.loop import VerifierClient
from obf_re_rl.verifier import server as verifier_server

_E2E_REPO_ROOT_STR = str(Path(__file__).resolve().parents[2])
if _E2E_REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _E2E_REPO_ROOT_STR)

from tests.e2e.helpers import REPO_ROOT, VERIFIER_IMAGE, docker_image_available  # noqa: E402

E2E_MARKERS: tuple[str, ...] = (
    "e2e: Opaque-box end-to-end test suite under tests/e2e/",
    "tier1: Tier 1 isolated feature coverage contract tests (min 70)",
    "tier2: Tier 2 boundary, corner, and failure-path tests (min 70)",
    "tier3: Tier 3 cross-feature pairwise integration tests (min 14)",
    "tier4: Tier 4 real-world end-to-end 0-CU workload tests (min 7)",
    "docker: Tests executing air-gapped Docker verifier container",
)

_SHELL_PROGS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash"})
_WRAPPER_PROGS = frozenset({"env", "timeout", "nice", "nohup", "setsid", "sudo", "stdbuf", "time"})
_SHELL_COLAB_RE = re.compile(
    r"(?:^|[;&|(\s`'\"])(?:[^\s;&|()'\"`]+/)?colab(?:-[a-z0-9_.-]+)?(?:\s|$|[;&|)'\"`])",
    re.IGNORECASE,
)
_SHELL_PY_MOD_COLAB_RE = re.compile(
    r"(?:^|\s)-[a-zA-Z]*m\s*colab(?:\.[a-z0-9_.-]+|_cli)?(?:\s|$|[;&|)'\"`])",
    re.IGNORECASE,
)
_LOCAL_BIN_COLAB_SUFFIX = "/.local/bin/" + "colab"
_SHELL_VALUE_OPTS = frozenset({"-o", "+o", "--rcfile", "--init-file"})
_PY_LONG_VALUE_OPTS = frozenset({"--check-hash-based-pycs"})


def pytest_configure(config: pytest.Config) -> None:
    """Register all 6 custom E2E markers so ``pytest --strict-markers`` exits 0."""
    for marker_line in E2E_MARKERS:
        config.addinivalue_line("markers", marker_line)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-tag every collected test under ``tests/e2e/`` with ``e2e`` and its tier marker."""
    _ = config
    tier_map = (
        ("test_tier1_", pytest.mark.tier1),
        ("test_tier2_", pytest.mark.tier2),
        ("test_tier3_", pytest.mark.tier3),
        ("test_tier4_", pytest.mark.tier4),
    )
    e2e_root = Path(__file__).resolve().parent
    for item in items:
        item_path = Path(str(item.path)).resolve()
        if e2e_root in item_path.parents or item_path.parent == e2e_root:
            item.add_marker(pytest.mark.e2e)
            fname = item_path.name
            for prefix, marker in tier_map:
                if fname.startswith(prefix):
                    item.add_marker(marker)
                    break


# ---------------------------------------------------------------------------
# Structural 0-CU Colab Subprocess Firewall
# ---------------------------------------------------------------------------


def _to_str_token(x: Any) -> str:
    if isinstance(x, os.PathLike):
        x = os.fspath(x)
    if isinstance(x, (bytes, bytearray)):
        return bytes(x).decode("utf-8", errors="replace")
    return str(x)


def _is_colab_executable(tok: str) -> bool:
    norm = tok.strip().lower()
    if not norm:
        return False
    base = Path(norm).name
    return base == "colab" or base.startswith("colab-") or norm.endswith("/colab")


def _is_colab_python_module(mod: str) -> bool:
    norm = mod.strip().lower()
    return norm == "colab" or norm.startswith(("colab.", "colab_cli", "colab-"))


def _shell_payload_invokes_colab(payload: str) -> bool:
    return bool(_SHELL_COLAB_RE.search(payload) or _SHELL_PY_MOD_COLAB_RE.search(payload))


def _split_shell_words(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _normalize_argv(cmd: Any) -> list[str]:
    if cmd is None:
        return []
    if isinstance(cmd, os.PathLike):
        return [_to_str_token(cmd)]
    if isinstance(cmd, (bytes, bytearray)):
        return _split_shell_words(bytes(cmd).decode("utf-8", errors="replace"))
    if isinstance(cmd, str):
        return _split_shell_words(cmd)
    if isinstance(cmd, (list, tuple)):
        return [_to_str_token(x) for x in cmd]
    return [_to_str_token(cmd)]


def _unwrap_wrapper_argv(prog: str, rest: list[str]) -> list[str]:
    """Skip wrapper flags/env assignments/durations (and expand ``env -S``) to find wrapped cmd."""
    tokens = list(rest)
    idx = 0
    value_flags_by_prog: dict[str, set[str]] = {
        "env": {"-u", "--unset", "-C", "--chdir"},
        "timeout": {"-k", "--kill-after", "-s", "--signal"},
        "nice": {"-n", "--adjustment"},
        "stdbuf": {"-i", "--input", "-o", "--output", "-e", "--error"},
        "sudo": {"-u", "--user", "-g", "--group", "-C", "-h", "-p"},
        "time": {"-f", "--format", "-o", "--output"},
    }
    vflags = value_flags_by_prog.get(prog, set())
    consumed_timeout_dur = False
    splits_done = 0

    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            idx += 1
            break
        if prog == "env":
            split_payload: str | None = None
            consume = 0
            if tok in {"-S", "--split-string"} and idx + 1 < len(tokens):
                split_payload = tokens[idx + 1]
                consume = 2
            elif tok.startswith("--split-string="):
                split_payload = tok.split("=", 1)[1]
                consume = 1
            elif tok.startswith("-") and not tok.startswith("--") and len(tok) >= 2:
                flags = tok[1:]
                consume_val = False
                for pos, ch in enumerate(flags):
                    if ch in {"u", "C"}:
                        if pos + 1 == len(flags):
                            consume_val = True
                        break
                    if ch == "S":
                        if pos + 1 < len(flags):
                            split_payload = flags[pos + 1 :]
                            consume = 1
                        elif idx + 1 < len(tokens):
                            split_payload = tokens[idx + 1]
                            consume = 2
                        break
                if split_payload is None:
                    idx += 2 if consume_val else 1
                    continue
            if split_payload is not None:
                if splits_done < 16:
                    expanded = _split_shell_words(split_payload)
                    tokens = [*tokens[:idx], *expanded, *tokens[idx + consume :]]
                    splits_done += 1
                else:
                    idx += consume
                continue
        if tok in vflags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if prog == "env" and "=" in tok and not tok.startswith("="):
            idx += 1
            continue
        if prog == "timeout" and not consumed_timeout_dur:
            consumed_timeout_dur = True
            idx += 1
            continue
        break
    return tokens[idx:]


def _inspect_shell_argv(cur: list[str], orig_argv: list[str]) -> None:
    """Inspect POSIX shell argv (e.g. ``bash -ec ...``, ``sh -c -- ...``, ``sh <script>``)."""
    has_c_flag = False
    idx = 1
    n = len(cur)
    while idx < n:
        tok = cur[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "--command":
            has_c_flag = True
            idx += 1
            continue
        if tok.startswith("--command="):
            payload = tok.split("=", 1)[1]
            if _shell_payload_invokes_colab(payload):
                raise AssertionError(
                    f"0-CU E2E firewall blocked shell colab CLI invocation: {payload!r}"
                )
            idx += 1
            continue
        if tok in _SHELL_VALUE_OPTS:
            idx += 2
            continue
        if tok.startswith("-") and not tok.startswith("--") and len(tok) >= 2:
            consume_next = False
            flags = tok[1:]
            for pos, ch in enumerate(flags):
                if ch == "o":
                    if pos + 1 == len(flags):
                        consume_next = True
                    break
                if ch == "c":
                    has_c_flag = True
            idx += 2 if consume_next else 1
            continue
        if tok.startswith("--") or (tok.startswith("+") and len(tok) >= 2):
            idx += 1
            continue
        break

    if idx < n:
        operand = cur[idx]
        if has_c_flag:
            if _shell_payload_invokes_colab(operand):
                raise AssertionError(
                    f"0-CU E2E firewall blocked shell colab CLI invocation: {operand!r}"
                )
        elif _is_colab_executable(operand):
            raise AssertionError(
                f"0-CU E2E firewall blocked shell execution of colab script: {orig_argv!r}"
            )


def _inspect_python_argv(cur: list[str], orig_argv: list[str]) -> None:
    """Inspect Python interpreter argv without false-blocking non-colab scripts in colab dirs."""
    idx = 1
    n = len(cur)
    while idx < n:
        tok = cur[idx]
        if tok == "--":
            idx += 1
            if idx < n and (
                _is_colab_executable(cur[idx])
                or cur[idx].lower().endswith(_LOCAL_BIN_COLAB_SUFFIX)
            ):
                raise AssertionError(
                    f"0-CU E2E firewall blocked python invocation of colab binary: {orig_argv!r}"
                )
            return
        if tok in _PY_LONG_VALUE_OPTS:
            idx += 2
            continue
        if tok.startswith("--"):
            idx += 1
            continue
        if tok.startswith("-") and len(tok) >= 2:
            flags = tok[1:]
            consume_next = False
            for pos, ch in enumerate(flags):
                if ch in {"W", "X"}:
                    if pos + 1 == len(flags):
                        consume_next = True
                    break
                if ch == "c":
                    return
                if ch == "m":
                    mod_raw = (
                        flags[pos + 1 :]
                        if pos + 1 < len(flags)
                        else (cur[idx + 1] if idx + 1 < n else "")
                    )
                    if _is_colab_python_module(mod_raw):
                        raise AssertionError(
                            f"0-CU E2E firewall blocked python -m colab invocation: {orig_argv!r}"
                        )
                    return
            idx += 2 if consume_next else 1
            continue
        if _is_colab_executable(tok) or tok.lower().endswith(_LOCAL_BIN_COLAB_SUFFIX):
            raise AssertionError(
                f"0-CU E2E firewall blocked python invocation of colab binary: {orig_argv!r}"
            )
        return


def _inspect_argv_chain(argv: list[str]) -> None:
    """Walk arbitrary wrapper/shell/python chains bounded by ``len(cur) + 16``."""
    cur = list(argv)
    max_hops = len(cur) + 16
    hops = 0
    while cur and hops < max_hops:
        hops += 1
        prog = Path(cur[0]).name.lower()
        if _is_colab_executable(cur[0]):
            raise AssertionError(
                f"0-CU E2E firewall blocked real colab CLI invocation: {argv!r}"
            )
        if prog in _SHELL_PROGS:
            _inspect_shell_argv(cur, argv)
            return
        if prog in _WRAPPER_PROGS:
            next_cur = _unwrap_wrapper_argv(prog, cur[1:])
            if len(next_cur) >= len(cur):
                max_hops = min(max_hops + len(next_cur), 1024)
            cur = next_cur
            continue
        if prog.startswith("python"):
            _inspect_python_argv(cur, argv)
            return
        return


def _extract_popen_call(
    pargs: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, bool]:
    """Extract ``(args, executable, shell)`` matching Python 3.12 ``subprocess.Popen.__init__``."""
    cmd = pargs[0] if len(pargs) >= 1 else kwargs.get("args")
    executable = (
        pargs[2]
        if len(pargs) >= 3 and pargs[2] is not None
        else kwargs.get("executable")
    )
    shell = bool((pargs[8] if len(pargs) >= 9 else False) or kwargs.get("shell", False))
    return cmd, executable, shell


def _assert_never_real_colab_cmd(
    cmd: Any,
    *,
    executable: Any = None,
    shell: bool = False,
) -> None:
    """Raise ``AssertionError`` if ``cmd`` attempts to invoke the real ``colab`` CLI."""
    exe_str: str | None = None
    if executable is not None:
        exe_str = _to_str_token(executable)
        if _is_colab_executable(exe_str):
            raise AssertionError(
                f"0-CU E2E firewall blocked real colab executable: {exe_str!r}"
            )

    if shell:
        shell_payload: str | None = None
        if isinstance(cmd, (str, bytes, bytearray, os.PathLike)):
            shell_payload = _to_str_token(cmd)
        elif isinstance(cmd, (list, tuple)) and cmd:
            shell_payload = _to_str_token(cmd[0])
        if shell_payload is not None and _shell_payload_invokes_colab(shell_payload):
            raise AssertionError(
                f"0-CU E2E firewall blocked shell invocation of real colab CLI: {shell_payload!r}"
            )

    argv = _normalize_argv(cmd)
    if argv:
        _inspect_argv_chain(argv)
    if exe_str is not None:
        exe_argv = [exe_str, *argv[1:]] if argv else [exe_str]
        if not argv or Path(exe_str).name.lower() != Path(argv[0]).name.lower():
            _inspect_argv_chain(exe_argv)


@pytest.fixture(autouse=True)
def _e2e_block_real_colab_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autouse 0-CU firewall blocking any real ``colab`` CLI call via ``run`` or ``Popen``."""
    real_run = subprocess.run
    real_popen = subprocess.Popen

    class _GuardedPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *pargs: Any, **kwargs: Any) -> None:
            cmd, executable, shell = _extract_popen_call(pargs, kwargs)
            _assert_never_real_colab_cmd(cmd, executable=executable, shell=shell)
            super().__init__(*pargs, **kwargs)

    def _guarded_run(*pargs: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        cmd, executable, shell = _extract_popen_call(pargs, kwargs)
        _assert_never_real_colab_cmd(cmd, executable=executable, shell=shell)
        return real_run(*pargs, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guarded_run)
    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)


# ---------------------------------------------------------------------------
# Shared E2E Fixtures
# ---------------------------------------------------------------------------


def _clear_verifier_task_cache() -> None:
    with verifier_server._TASK_LOCK:
        verifier_server._TASK_CACHE.clear()


@pytest.fixture(scope="session")
def e2e_repo_root() -> Path:
    """Absolute path to the ``obf-re-rl`` repository root."""
    return REPO_ROOT


@pytest.fixture()
def e2e_verifier_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Unauthenticated FastAPI ``TestClient`` with clean task cache & locked held-out env."""
    monkeypatch.delenv("OBF_RE_RL_TOKEN", raising=False)
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    _clear_verifier_task_cache()
    try:
        with TestClient(verifier_server.create_app()) as client:
            yield client
    finally:
        _clear_verifier_task_cache()


@pytest.fixture()
def e2e_authed_verifier_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, str]]:
    """Token-authenticated FastAPI ``TestClient`` yielding ``(client, token)``."""
    token = "e2e-verifier-secret-token"
    monkeypatch.setenv("OBF_RE_RL_TOKEN", token)
    monkeypatch.delenv("OBF_RE_RL_ALLOW_HELD_OUT", raising=False)
    _clear_verifier_task_cache()
    try:
        with TestClient(verifier_server.create_app()) as client:
            yield client, token
    finally:
        _clear_verifier_task_cache()


@pytest.fixture(scope="session")
def e2e_docker_available() -> bool:
    """Return True iff Docker daemon & ``VERIFIER_IMAGE`` are available on host."""
    return docker_image_available()


@pytest.fixture(scope="module")
def e2e_docker_uds_verifier(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[str, str]]:
    """Launch an air-gapped read-only Docker UDS verifier container; clean up in ``finally``."""
    if not docker_image_available():
        pytest.fail(
            f"Docker daemon or image {VERIFIER_IMAGE!r} is unavailable "
            "(pass --no-docker or -m 'not docker' to exclude @pytest.mark.docker tests)"
        )

    sock_dir = tmp_path_factory.mktemp("e2e_airgap_uds")
    sock_dir.chmod(0o777)
    sock_path = sock_dir / "verifier.sock"
    cname = f"obf-re-rl-e2e-uds-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    launch_cmd = [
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
        "/tmp:rw,exec,nosuid,size=1g,mode=1777",
        "-v",
        f"{sock_dir}:/run/verifier",
        "-e",
        "OBF_RE_RL_UDS=/run/verifier/verifier.sock",
        "-e",
        "OBF_RE_RL_OFFLINE=1",
        VERIFIER_IMAGE,
        "serve",
    ]
    proc = subprocess.run(launch_cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        pytest.fail(f"Failed to start Docker UDS verifier {cname}: {proc.stderr.strip()}")

    try:
        deadline = time.monotonic() + 30.0
        ready = False
        last_err = ""
        while time.monotonic() < deadline:
            if sock_path.exists():
                try:
                    with VerifierClient(uds_path=str(sock_path), timeout_sec=10.0) as client:
                        if client.health().status == "ok":
                            ready = True
                            break
                except Exception as exc:  # noqa: BLE001
                    last_err = str(exc)
            time.sleep(0.25)

        if not ready:
            logs = subprocess.run(
                ["docker", "logs", cname],
                capture_output=True,
                text=True,
                timeout=10,
            )
            raise RuntimeError(
                f"Docker UDS verifier {cname} did not become healthy within 30s "
                f"(last_err={last_err!r}). Logs:\n{logs.stdout}\n{logs.stderr}"
            )
        yield str(sock_path), cname
    finally:
        subprocess.run(
            ["docker", "rm", "-f", cname],
            capture_output=True,
            text=True,
            timeout=15,
        )


@pytest.fixture()
def e2e_tmp_leak_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Isolate ``TMPDIR`` / ``tempfile.tempdir`` & assert zero leaked ``build_*`` / ``red_sess_*``."""
    if not os.environ.get("OBF_RE_RL_CACHE"):
        warm_cache = Path(tempfile.gettempdir()) / f"obf_re_rl_cache_{os.getuid()}"
        monkeypatch.setenv("OBF_RE_RL_CACHE", str(warm_cache))

    isolated_tmp = tmp_path / "e2e_tmp_guard"
    isolated_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TMPDIR", str(isolated_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

    yield isolated_tmp

    leaked_builds = sorted(str(p) for p in isolated_tmp.glob("build_*"))
    leaked_red = sorted(str(p) for p in isolated_tmp.glob("red_sess_*"))
    assert not leaked_builds and not leaked_red, (
        f"Leaked temporary directories detected in {isolated_tmp}: "
        f"build={leaked_builds}, red_sess={leaked_red}"
    )
