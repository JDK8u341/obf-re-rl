"""Fetch / verify the pinned real open-source C corpus (cache once, run offline).

Usage::

    python -m obf_re_rl.corpus.fetch_corpus              # fetch missing files + verify
    python -m obf_re_rl.corpus.fetch_corpus --verify     # offline: hash + lockfile + KAT + TSan gate
    python -m obf_re_rl.corpus.fetch_corpus --warm-cache # bounded cache warming (train+val only)
    python -m obf_re_rl.corpus.fetch_corpus --update-hashes  # (maintainers) pin sha256 + held_out_lock.json

Sources are vendored under ``corpus/vendor/<project>/`` (override with
``OBF_RE_RL_CORPUS_DIR``). When the vendored copies are present and their
sha256 matches the manifest, no network access is ever attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, TypeGuard

import yaml

CORPUS_PKG_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = CORPUS_PKG_DIR / "manifest.yaml"
HELD_OUT_MANIFEST_PATH = CORPUS_PKG_DIR / "held_out_manifest.yaml"
HELD_OUT_LOCK_PATH = CORPUS_PKG_DIR / "held_out_lock.json"
HELD_OUT_ENV_VAR = "OBF_RE_RL_ALLOW_HELD_OUT"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_valid_sha256(value: Any) -> TypeGuard[str]:
    """Return True iff ``value`` is a canonical 64-char lowercase ASCII hex SHA-256 digest."""
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _sha256_matches(actual: str, expected: Any) -> bool:
    """Constant-time SHA-256 comparison that never raises TypeError on non-ASCII/non-str inputs."""
    return _is_valid_sha256(actual) and _is_valid_sha256(expected) and hmac.compare_digest(actual, expected)


def vendor_root() -> Path:
    env_dir = os.environ.get("OBF_RE_RL_CORPUS_DIR")
    return Path(env_dir) if env_dir else CORPUS_PKG_DIR / "vendor"


def held_out_allowed() -> bool:
    """Live opt-in check for ``final_held_out`` evaluation (strictly ``== '1'``)."""
    return os.environ.get(HELD_OUT_ENV_VAR) == "1"


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else MANIFEST_PATH
    with open(target, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"manifest {target} did not decode to a mapping")
    return data


def raw_url(project: dict[str, Any], relpath: str) -> str:
    repo = project.get("repo")
    commit = project.get("commit")
    if not isinstance(repo, str):
        raise ValueError(f"unsupported repo url {repo!r}")
    m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", repo)
    if not m:
        raise ValueError(f"unsupported repo url {repo}")
    if not isinstance(commit, str) or not commit:
        raise ValueError(f"unsupported commit {commit!r}")
    return f"https://raw.githubusercontent.com/{m.group(1)}/{commit}/{relpath}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "obf-re-rl-corpus/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (pinned https)
        return resp.read()


def project_dir(name: str, *, vendor_dir: Path | None = None) -> Path:
    root = Path(vendor_dir) if vendor_dir is not None else vendor_root()
    return root / name


def fetch(
    manifest: dict[str, Any],
    *,
    force: bool = False,
    update_hashes: bool = False,
    vendor_dir: Path | None = None,
) -> dict[str, str]:
    """Download any missing/mismatching vendored file. Returns {relpath: status}."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a mapping")
    projects = manifest.get("projects", [])
    if not isinstance(projects, list):
        raise ValueError("manifest 'projects' must be a list")
    status: dict[str, str] = {}
    for proj in projects:
        if not isinstance(proj, dict) or not isinstance(proj.get("name"), str) or not proj["name"]:
            raise ValueError(f"malformed project entry: {proj!r}")
        pname = proj["name"]
        pfiles = proj.get("files", [])
        if not isinstance(pfiles, list):
            raise ValueError(f"project {pname!r} 'files' must be a list")
        pdir = project_dir(pname, vendor_dir=vendor_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for f in pfiles:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not f["path"]:
                raise ValueError(f"malformed file entry in project {pname!r}: {f!r}")
            rel = f["path"]
            dest = pdir / rel
            key = f"{pname}/{rel}"
            raw_want = f.get("sha256")
            has_want = raw_want is not None and raw_want != ""
            if (
                dest.is_file()
                and not force
                and (not has_want or _sha256_matches(sha256_file(dest), raw_want))
            ):
                status[key] = "cached"
                continue
            data = _download(raw_url(proj, rel))
            got = hashlib.sha256(data).hexdigest()
            if not update_hashes and has_want and not _sha256_matches(got, raw_want):
                raise RuntimeError(f"sha256 mismatch for {key}: expected {raw_want!r}, got {got}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            status[key] = "downloaded"
    return status


def verify(manifest: dict[str, Any], *, vendor_dir: Path | None = None) -> list[str]:
    """Offline integrity check. Returns a list of problems (empty == OK)."""
    problems: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a mapping"]
    projects = manifest.get("projects", [])
    if not isinstance(projects, list):
        return ["manifest 'projects' must be a list"]
    for proj in projects:
        if not isinstance(proj, dict) or not isinstance(proj.get("name"), str) or not proj["name"]:
            problems.append(f"malformed project entry: {proj!r}")
            continue
        pname = proj["name"]
        pfiles = proj.get("files", [])
        if not isinstance(pfiles, list):
            problems.append(f"project {pname!r} 'files' must be a list")
            continue
        for f in pfiles:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not f["path"]:
                problems.append(f"malformed file entry in project {pname!r}: {f!r}")
                continue
            rel = f["path"]
            key = f"{pname}/{rel}"
            p = project_dir(pname, vendor_dir=vendor_dir) / rel
            try:
                if not p.exists():
                    problems.append(f"missing {key}")
                    continue
                if not p.is_file():
                    problems.append(f"not a regular file {key}")
                    continue
                raw_want = f.get("sha256")
                if raw_want is None or raw_want == "":
                    problems.append(f"unpinned sha256 {key}")
                elif not _is_valid_sha256(raw_want):
                    problems.append(f"malformed sha256 {key}")
                elif not hmac.compare_digest(sha256_file(p), raw_want):
                    problems.append(f"sha256 mismatch {key}")
            except (OSError, ValueError) as exc:
                problems.append(f"failed to read {key}: {exc}")
    return problems


def pin_hashes(manifest_path: Path | None = None, *, vendor_dir: Path | None = None) -> None:
    """Rewrite ``sha256: "..."`` fields in a manifest file in place (keeps comments)."""
    target = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    manifest = load_manifest(target)
    text = target.read_text(encoding="utf-8")
    for proj in manifest.get("projects", []):
        for f in proj.get("files", []):
            digest = sha256_file(project_dir(proj["name"], vendor_dir=vendor_dir) / f["path"])
            esc_path = re.escape(f["path"])
            pat = re.compile(rf'(\{{path:\s*"?{esc_path}"?,\s*sha256:\s*)"[0-9a-f]*"(\}})')
            # restrict replacement to this project's block
            start = text.index(f"name: {proj['name']}\n")
            nxt = text.find("\n  - name:", start + 1)
            if nxt != -1:
                end = nxt
            else:
                tasks_idx = text.find("\ntasks:", start + 1)
                end = tasks_idx if tasks_idx != -1 else len(text)
            block = pat.sub(rf'\g<1>"{digest}"\g<2>', text[start:end], count=1)
            text = text[:start] + block + text[end:]
    target.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Held-out manifest & SHA-256 lockfile verification
# ---------------------------------------------------------------------------


def build_held_out_lock_data(
    manifest_path: Path | None = None,
    *,
    vendor_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute canonical ``held_out_lock.json`` contents for a held-out manifest."""
    mpath = Path(manifest_path) if manifest_path is not None else HELD_OUT_MANIFEST_PATH
    vroot = Path(vendor_dir) if vendor_dir is not None else vendor_root()
    manifest = load_manifest(mpath)

    tasks = manifest.get("tasks", [])
    if not isinstance(tasks, list):
        raise ValueError(f"held-out manifest {mpath} tasks must be a list")
    task_ids: list[str] = []
    for t in tasks:
        if not isinstance(t, dict) or not isinstance(t.get("id"), str) or not t["id"]:
            raise ValueError(f"malformed task entry in {mpath}: {t!r}")
        if t.get("split") != "final_held_out":
            raise ValueError(
                f"held-out manifest task {t['id']!r} must have split='final_held_out', got {t.get('split')!r}"
            )
        task_ids.append(t["id"])
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"held-out manifest {mpath} contains duplicate task_ids")

    projects = manifest.get("projects", [])
    if not isinstance(projects, list):
        raise ValueError(f"held-out manifest {mpath} projects must be a list")
    vendor_files: dict[str, str] = {}
    for proj in projects:
        if not isinstance(proj, dict) or not isinstance(proj.get("name"), str) or not proj["name"]:
            raise ValueError(f"malformed project entry in {mpath}: {proj!r}")
        pname = proj["name"]
        pfiles = proj.get("files", [])
        if not isinstance(pfiles, list):
            raise ValueError(f"held-out project {pname!r} 'files' must be a list")
        for f in pfiles:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not f["path"]:
                raise ValueError(f"malformed file entry in project {pname!r}: {f!r}")
            rel = f["path"]
            key = f"{pname}/{rel}"
            if key in vendor_files:
                raise ValueError(f"duplicate held-out vendor file entry: {key}")
            fpath = vroot / pname / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"missing held-out vendor file: {fpath}")
            digest = sha256_file(fpath)
            raw_want = f.get("sha256")
            if raw_want is not None and raw_want != "":
                if not _is_valid_sha256(raw_want):
                    raise ValueError(f"held-out vendor malformed sha256 for {key}: {raw_want!r}")
                if not hmac.compare_digest(digest, raw_want):
                    raise ValueError(f"held-out vendor sha256 mismatch for {key}: manifest={raw_want}, disk={digest}")
            vendor_files[key] = digest

    return {
        "schema_version": 1,
        "manifest_file": mpath.name,
        "manifest_sha256": sha256_file(mpath),
        "vendor_files": dict(sorted(vendor_files.items())),
        "task_ids": task_ids,
    }


def write_held_out_lock(
    manifest_path: Path | None = None,
    lock_path: Path | None = None,
    *,
    vendor_dir: Path | None = None,
) -> Path:
    """Generate and write ``held_out_lock.json``."""
    lpath = Path(lock_path) if lock_path is not None else HELD_OUT_LOCK_PATH
    data = build_held_out_lock_data(manifest_path, vendor_dir=vendor_dir)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    lpath.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return lpath


def verify_held_out_lock(
    manifest_path: Path | None = None,
    lock_path: Path | None = None,
    *,
    vendor_dir: Path | None = None,
) -> list[str]:
    """Verify ``held_out_manifest.yaml`` and its vendored files against ``held_out_lock.json``.

    Returns an empty list when valid (or when neither default file exists prior to M2b1).
    Returns a non-empty list of error descriptions on any missing half, explicit missing
    path, schema violation, SHA-256 mismatch, split violation, or task/file mismatch.
    """
    explicit = (manifest_path is not None) or (lock_path is not None)
    mpath = Path(manifest_path) if manifest_path is not None else HELD_OUT_MANIFEST_PATH
    lpath = Path(lock_path) if lock_path is not None else HELD_OUT_LOCK_PATH
    vroot = Path(vendor_dir) if vendor_dir is not None else vendor_root()

    m_exists = mpath.exists()
    l_exists = lpath.exists()
    if not m_exists and not l_exists:
        if not explicit:
            return []
        return [f"missing held-out manifest: {mpath}", f"missing held-out lockfile: {lpath}"]
    if m_exists and not l_exists:
        return [f"missing held-out lockfile: {lpath}"]
    if not m_exists and l_exists:
        return [f"missing held-out manifest: {mpath}"]

    problems: list[str] = []
    try:
        lock = json.loads(lpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"invalid held-out lockfile JSON ({lpath}): {exc}"]

    if not isinstance(lock, dict):
        return [f"held-out lockfile {lpath} must be a JSON object"]

    sv = lock.get("schema_version")
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != 1:
        problems.append(f"unsupported held-out lock schema_version: {sv!r}")
    if lock.get("manifest_file") != mpath.name:
        problems.append(
            f"held-out lock manifest_file mismatch: expected {mpath.name!r}, got {lock.get('manifest_file')!r}"
        )

    expected_msha = lock.get("manifest_sha256")
    if not _is_valid_sha256(expected_msha):
        problems.append("held-out lock manifest_sha256 missing or malformed")
    else:
        try:
            if not mpath.is_file():
                raise OSError(f"{mpath} is not a regular file")
            actual_msha = sha256_file(mpath)
        except OSError as exc:
            problems.append(f"failed to read held-out manifest ({mpath}): {exc}")
        else:
            if not hmac.compare_digest(actual_msha, expected_msha):
                problems.append(
                    f"held-out manifest sha256 mismatch: expected {expected_msha}, got {actual_msha}"
                )

    try:
        manifest = load_manifest(mpath)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        problems.append(f"failed to load held-out manifest ({mpath}): {exc}")
        return problems

    tasks = manifest.get("tasks")
    if not isinstance(tasks, list):
        problems.append("held-out manifest 'tasks' must be a list")
        tasks = []

    manifest_tids: list[str] = []
    for t in tasks:
        if not isinstance(t, dict) or not isinstance(t.get("id"), str) or not t["id"]:
            problems.append(f"malformed held-out task entry: {t!r}")
            continue
        tid = t["id"]
        manifest_tids.append(tid)
        if t.get("split") != "final_held_out":
            problems.append(
                f"held-out task {tid!r} has non-final_held_out split: {t.get('split')!r}"
            )
    if len(manifest_tids) != len(set(manifest_tids)):
        problems.append("held-out manifest contains duplicate task_ids")

    lock_tids = lock.get("task_ids")
    if not isinstance(lock_tids, list) or not all(isinstance(x, str) for x in lock_tids):
        problems.append("held-out lock 'task_ids' must be a list of strings")
    elif len(lock_tids) != len(set(lock_tids)) or sorted(lock_tids) != sorted(manifest_tids):
        problems.append(
            f"held-out lock task_ids mismatch: lock={sorted(lock_tids)} manifest={sorted(manifest_tids)}"
        )

    expected_vendor: dict[str, str | None] = {}
    projects = manifest.get("projects")
    if not isinstance(projects, list):
        problems.append("held-out manifest 'projects' must be a list")
        projects = []
    for proj in projects:
        if not isinstance(proj, dict) or not isinstance(proj.get("name"), str) or not proj["name"]:
            problems.append(f"malformed held-out project entry: {proj!r}")
            continue
        pname = proj["name"]
        pfiles = proj.get("files")
        if not isinstance(pfiles, list):
            problems.append(f"held-out project {pname!r} 'files' must be a list")
            continue
        for f in pfiles:
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not f["path"]:
                problems.append(f"malformed held-out file entry in project {pname!r}: {f!r}")
                continue
            key = f"{pname}/{f['path']}"
            if key in expected_vendor:
                problems.append(f"duplicate held-out manifest vendor file entry: {key}")
            fsha = f.get("sha256")
            if fsha is None or fsha == "":
                expected_vendor[key] = ""
            elif not _is_valid_sha256(fsha):
                problems.append(f"held-out manifest malformed sha256 for {key}")
                expected_vendor[key] = None
            else:
                expected_vendor[key] = fsha

    lock_vendor = lock.get("vendor_files")
    if not isinstance(lock_vendor, dict):
        problems.append("held-out lock 'vendor_files' must be an object")
    else:
        lock_keys = set(lock_vendor.keys())
        exp_keys = set(expected_vendor.keys())
        if lock_keys != exp_keys:
            missing = sorted(exp_keys - lock_keys)
            extra = sorted(lock_keys - exp_keys)
            problems.append(f"held-out lock vendor_files key mismatch: missing={missing} extra={extra}")
        for key in sorted(lock_keys & exp_keys):
            lsha = lock_vendor[key]
            if not _is_valid_sha256(lsha):
                problems.append(f"held-out lock malformed sha256 for {key}")
                continue
            msha = expected_vendor[key]
            if msha is None:
                pass  # malformed sha256 already recorded above
            elif not msha:
                problems.append(f"held-out manifest missing sha256 for {key}")
            elif not _is_valid_sha256(msha):
                problems.append(f"held-out manifest malformed sha256 for {key}")
            elif not hmac.compare_digest(msha, lsha):
                problems.append(f"held-out manifest vs lock sha256 mismatch for {key}")
            fpath = vroot / key
            try:
                if not fpath.exists():
                    problems.append(f"missing held-out vendor file: {key}")
                elif not fpath.is_file():
                    problems.append(f"held-out vendor path is not a regular file: {key}")
                else:
                    dsha = sha256_file(fpath)
                    if not hmac.compare_digest(dsha, lsha):
                        problems.append(f"held-out vendor file sha256 mismatch for {key}")
            except (OSError, ValueError) as exc:
                problems.append(f"failed to read held-out vendor file {key}: {exc}")

    return problems


def load_held_out_manifest(
    *,
    require_opt_in: bool = True,
    manifest_path: Path | None = None,
    lock_path: Path | None = None,
    vendor_dir: Path | None = None,
) -> dict[str, Any]:
    """Load ``held_out_manifest.yaml`` with live opt-in & SHA-256 lockfile verification."""
    explicit = (manifest_path is not None) or (lock_path is not None)
    mpath = Path(manifest_path) if manifest_path is not None else HELD_OUT_MANIFEST_PATH
    lpath = Path(lock_path) if lock_path is not None else HELD_OUT_LOCK_PATH

    if require_opt_in:
        if not held_out_allowed():
            raise PermissionError(
                f"Access to split='final_held_out' is locked; "
                f"set {HELD_OUT_ENV_VAR}=1 only for final blind evaluation."
            )
        problems = verify_held_out_lock(manifest_path, lock_path, vendor_dir=vendor_dir)
        if problems:
            raise PermissionError("Held-out lock verification failed: " + "; ".join(problems))

    if not explicit and not mpath.exists() and not lpath.exists():
        return {"version": 1, "projects": [], "tasks": [], "kats": {}}
    return load_manifest(mpath)


# ---------------------------------------------------------------------------
# Bounded cache warming (train + val ONLY by default; NEVER warms held-out!)
# ---------------------------------------------------------------------------


def select_warm_tasks(max_full_tasks: int = 11) -> list[str]:
    """Deterministically pick up to ``max_full_tasks`` public tasks for full ASan warming.

    Priority:
      1. All public tasks tagged ``legacy_probe_pack_v2`` (in manifest order).
      2. Diverse ``train`` representatives maximizing new ``repo_group``/``project``
         and new ``fuzz.alphabet`` coverage.
      3. Remaining ``train`` tasks, then remaining public ``val`` tasks.
    """
    from . import slicer

    if max_full_tasks <= 0:
        return []
    entries = slicer.task_entries(include_held_out=False)
    if not entries:
        return []

    selected: list[str] = []
    selected_set: set[str] = set()
    seen_repos: set[str] = set()
    seen_alphabets: set[str] = set()

    def _add(entry: dict[str, Any]) -> None:
        tid = entry["id"]
        selected.append(tid)
        selected_set.add(tid)
        seen_repos.add(str(entry.get("repo_group") or entry.get("project") or ""))
        fuzz = entry.get("fuzz") or {}
        seen_alphabets.add(str(fuzz.get("alphabet", "bytes")))

    for e in entries:
        if len(selected) >= max_full_tasks:
            return selected
        if "legacy_probe_pack_v2" in (e.get("tags") or []):
            _add(e)

    train_rem = [e for e in entries if e["id"] not in selected_set and (e.get("split") or "train") == "train"]
    val_rem = [e for e in entries if e["id"] not in selected_set and (e.get("split") or "train") != "train"]

    # Pass 1: train tasks adding BOTH a new repo and a new fuzz alphabet
    for e in train_rem:
        if len(selected) >= max_full_tasks:
            return selected
        repo = str(e.get("repo_group") or e.get("project") or "")
        alpha = str((e.get("fuzz") or {}).get("alphabet", "bytes"))
        if repo not in seen_repos and alpha not in seen_alphabets:
            _add(e)

    # Pass 2: train tasks adding either a new repo or a new fuzz alphabet
    for e in train_rem:
        if len(selected) >= max_full_tasks:
            return selected
        if e["id"] in selected_set:
            continue
        repo = str(e.get("repo_group") or e.get("project") or "")
        alpha = str((e.get("fuzz") or {}).get("alphabet", "bytes"))
        if repo not in seen_repos or alpha not in seen_alphabets:
            _add(e)

    # Pass 3: remaining train tasks, then remaining public val tasks
    for e in (*train_rem, *val_rem):
        if len(selected) >= max_full_tasks:
            return selected
        if e["id"] not in selected_set:
            _add(e)

    return selected


def warm_cache(
    seed: int = 7,
    max_full_tasks: int = 11,
    *,
    include_held_out: bool = False,
) -> dict[str, Any]:
    """Warm verifier cache with bounded size (~20 MB baked cache).

    - Always warms ``red_tools.build_py_seccomp_helper()``.
    - Warms plain runner (``sanitize=False``) + unperturbed ``orig_shared_object``
      for ALL public ``train + val`` tasks.
    - Warms full perturbed ASan/UBSan ``materialize_task`` ONLY on up to
      ``max_full_tasks`` representative public tasks (default ``11``).
    - NEVER warms ``final_held_out`` unless ``include_held_out=True`` is explicitly
      passed AND ``OBF_RE_RL_ALLOW_HELD_OUT == '1'`` AND ``verify_held_out_lock() == []``.
    """
    if include_held_out:
        if not held_out_allowed():
            raise PermissionError(
                f"Refusing to warm final_held_out cache; set {HELD_OUT_ENV_VAR}=1 only for final blind evaluation."
            )
        lock_problems = verify_held_out_lock()
        if lock_problems:
            raise PermissionError("Held-out lock verification failed: " + "; ".join(lock_problems))

    from ..protocol import PerturbationSpec, TargetFunctionSpec
    from ..verifier import diff_harness, red_tools
    from ..verifier import sandbox as sb
    from ..verifier.compiler import get_toolchain
    from . import materialize_task, task_ids
    from .slicer import slice_task

    red_tools.build_py_seccomp_helper()
    tc = get_toolchain()

    tids = task_ids(include_held_out=include_held_out, include_synthetic=False)
    plain_warmed: list[str] = []
    held_out_warmed = 0
    for tid in tids:
        s = slice_task(tid)
        if s.split == "final_held_out":
            if not include_held_out:
                continue
            held_out_warmed += 1
        sb.build_runner(s.abi_header, s.driver_c, sanitize=False)
        stub = TargetFunctionSpec(
            task_id=s.task_id,
            project=s.project,
            license=s.license,
            source_file=s.source_file,
            source_commit=s.source_commit,
            function_name=s.function_name,
            abi_header=s.abi_header,
            harness_kind=s.harness,
            driver_c_code=s.driver_c,
            original_c_code=s.original_c,
            split=s.split,
            repo_group=s.repo_group,
            author_group=s.author_group,
            algorithm_family=s.algorithm_family,
            base_function=s.base_function,
            tags=list(s.tags),
        )
        diff_harness.orig_shared_object(stub, tc)
        plain_warmed.append(tid)

    full_tids = select_warm_tasks(max_full_tasks=max_full_tasks)
    for tid in full_tids:
        materialize_task(tid, PerturbationSpec(seed=seed, profile="medium"))

    return {
        "plain_warmed": plain_warmed,
        "full_warmed": full_tids,
        "held_out_warmed": held_out_warmed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="offline hash + lockfile + KAT + TSan check (no network)")
    ap.add_argument("--skip-tsan", action="store_true", help="skip the 4-thread TSan corpus gate during --verify")
    ap.add_argument("--include-synthetic", action="store_true", help="also verify synthetic_train corpus if available")
    ap.add_argument("--force", action="store_true", help="re-download everything")
    ap.add_argument("--update-hashes", action="store_true", help="pin sha256 values in manifest(s) + held_out_lock.json")
    ap.add_argument("--warm-cache", action="store_true", help="bounded cache warming (train+val only; never held-out)")
    ap.add_argument("--warm-seed", type=int, default=7, help="perturbation seed for --warm-cache (default: 7)")
    ap.add_argument("--warm-max-full", type=int, default=11, help="max tasks for full ASan warming (default: 11)")
    ap.add_argument("--workers", type=int, default=None, help="parallel worker count for KAT/TSan verification")
    args = ap.parse_args(argv)

    problems: list[str] = []
    manifest: dict[str, Any] | None = None
    try:
        manifest = load_manifest()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        if not args.verify:
            raise
        problems.append(f"failed to load manifest ({MANIFEST_PATH}): {exc}")

    if manifest is not None:
        if args.update_hashes:
            fetch(manifest, force=args.force, update_hashes=True)
            pin_hashes(MANIFEST_PATH)
            print("pinned sha256 values in manifest.yaml")
            manifest = load_manifest()
            if HELD_OUT_MANIFEST_PATH.exists():
                ho_manifest = load_manifest(HELD_OUT_MANIFEST_PATH)
                fetch(ho_manifest, force=args.force, update_hashes=True)
                pin_hashes(HELD_OUT_MANIFEST_PATH)
                lock_out = write_held_out_lock(HELD_OUT_MANIFEST_PATH, HELD_OUT_LOCK_PATH)
                print(f"pinned sha256 values in {HELD_OUT_MANIFEST_PATH.name} and wrote {lock_out.name}")
        elif not args.verify and not args.warm_cache:
            for k, v in fetch(manifest, force=args.force).items():
                print(f"{v:>10}  {k}")
            if HELD_OUT_MANIFEST_PATH.exists():
                ho_manifest = load_manifest(HELD_OUT_MANIFEST_PATH)
                for k, v in fetch(ho_manifest, force=args.force).items():
                    print(f"{v:>10}  {k}")

        problems.extend(verify(manifest))

    if HELD_OUT_MANIFEST_PATH.exists() or HELD_OUT_LOCK_PATH.exists():
        ho_problems = verify_held_out_lock()
        problems.extend(ho_problems)
        if HELD_OUT_MANIFEST_PATH.exists() and not ho_problems:
            try:
                problems.extend(verify(load_manifest(HELD_OUT_MANIFEST_PATH)))
            except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
                problems.append(f"failed to verify held-out manifest ({HELD_OUT_MANIFEST_PATH}): {exc}")

    if problems:
        print("CORPUS PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    assert manifest is not None
    print(f"corpus OK: {len(manifest.get('projects', []))} public projects pinned+verified at {vendor_root()}")
    if HELD_OUT_MANIFEST_PATH.exists():
        print(f"held-out lock OK: {HELD_OUT_LOCK_PATH.name} verified (execution opt-in={held_out_allowed()})")

    if args.verify:
        from . import selfcheck_kats, selfcheck_tsan

        use_held_out = held_out_allowed() and HELD_OUT_MANIFEST_PATH.exists()
        bad_kats = selfcheck_kats(include_held_out=use_held_out, max_workers=args.workers)
        if bad_kats:
            print("KAT FAILURES:\n  " + "\n  ".join(bad_kats), file=sys.stderr)
            return 2
        print("KATs OK: unperturbed slices match upstream known answers")

        if not args.skip_tsan:
            bad_tsan = selfcheck_tsan(include_held_out=use_held_out, max_workers=args.workers)
            if bad_tsan:
                print("TSAN FAILURES:\n  " + "\n  ".join(bad_tsan), file=sys.stderr)
                return 3
            print("TSan OK: 4-thread x 200-call concurrency gate passed")

        if args.include_synthetic:
            try:
                from . import synthetic_train
            except ImportError:
                print("synthetic_train module not present yet; skipping --include-synthetic check")
            else:
                syn_fn = getattr(synthetic_train, "verify_synthetic_corpus_batched", None)
                if callable(syn_fn):
                    syn_res = syn_fn()
                    if isinstance(syn_res, list) and syn_res:
                        print("SYNTHETIC FAILURES:\n  " + "\n  ".join(map(str, syn_res)), file=sys.stderr)
                        return 4
                    if hasattr(syn_res, "passed") and not syn_res.passed:
                        print(f"SYNTHETIC FAILURES: {syn_res}", file=sys.stderr)
                        return 4
                    print("synthetic_train OK: batched verification passed")

    if args.warm_cache:
        info = warm_cache(seed=args.warm_seed, max_full_tasks=args.warm_max_full, include_held_out=False)
        print(
            f"warm-cache OK: {len(info['plain_warmed'])} plain + "
            f"{len(info['full_warmed'])} full ASan tasks warmed (held_out={info['held_out_warmed']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
