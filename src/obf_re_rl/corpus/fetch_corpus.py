"""Fetch / verify the pinned real open-source C corpus (cache once, run offline).

Usage::

    python -m obf_re_rl.corpus.fetch_corpus              # fetch missing files + verify
    python -m obf_re_rl.corpus.fetch_corpus --verify     # offline: hash check + KAT slice check
    python -m obf_re_rl.corpus.fetch_corpus --update-hashes   # (maintainers) pin sha256 in manifest

Sources are vendored under ``corpus/vendor/<project>/`` (override with
``OBF_RE_RL_CORPUS_DIR``). When the vendored copies are present and their
sha256 matches the manifest, no network access is ever attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import urllib.request
from pathlib import Path

import yaml

CORPUS_PKG_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = CORPUS_PKG_DIR / "manifest.yaml"


def vendor_root() -> Path:
    return Path(os.environ.get("OBF_RE_RL_CORPUS_DIR", CORPUS_PKG_DIR / "vendor"))


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def raw_url(project: dict, relpath: str) -> str:
    m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", project["repo"])
    if not m:
        raise ValueError(f"unsupported repo url {project['repo']}")
    return f"https://raw.githubusercontent.com/{m.group(1)}/{project['commit']}/{relpath}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "obf-re-rl-corpus/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (pinned https)
        return resp.read()


def project_dir(name: str) -> Path:
    return vendor_root() / name


def fetch(manifest: dict, *, force: bool = False, update_hashes: bool = False) -> dict[str, str]:
    """Download any missing/mismatching vendored file. Returns {relpath: status}."""
    status: dict[str, str] = {}
    for proj in manifest["projects"]:
        pdir = project_dir(proj["name"])
        pdir.mkdir(parents=True, exist_ok=True)
        for f in proj["files"]:
            dest = pdir / f["path"]
            key = f"{proj['name']}/{f['path']}"
            want = f.get("sha256") or ""
            if dest.exists() and not force and (not want or sha256_file(dest) == want):
                status[key] = "cached"
                continue
            data = _download(raw_url(proj, f["path"]))
            got = hashlib.sha256(data).hexdigest()
            if want and got != want and not update_hashes:
                raise RuntimeError(f"sha256 mismatch for {key}: expected {want}, got {got}")
            dest.write_bytes(data)
            status[key] = "downloaded"
    return status


def verify(manifest: dict) -> list[str]:
    """Offline integrity check. Returns a list of problems (empty == OK)."""
    problems: list[str] = []
    for proj in manifest["projects"]:
        for f in proj["files"]:
            p = project_dir(proj["name"]) / f["path"]
            if not p.exists():
                problems.append(f"missing {proj['name']}/{f['path']}")
                continue
            want = f.get("sha256") or ""
            if not want:
                problems.append(f"unpinned sha256 {proj['name']}/{f['path']}")
            elif sha256_file(p) != want:
                problems.append(f"sha256 mismatch {proj['name']}/{f['path']}")
    return problems


def pin_hashes(manifest_path: Path = MANIFEST_PATH) -> None:
    """Rewrite empty ``sha256: ""`` fields of manifest.yaml in place (keeps comments)."""
    manifest = load_manifest(manifest_path)
    text = manifest_path.read_text(encoding="utf-8")
    for proj in manifest["projects"]:
        for f in proj["files"]:
            digest = sha256_file(project_dir(proj["name"]) / f["path"])
            pat = re.compile(r'(\{path: %s, sha256: )"[0-9a-f]*"(\})' % re.escape(f["path"]))
            # restrict replacement to this project's block
            start = text.index(f"name: {proj['name']}\n")
            nxt = text.find("\n  - name:", start + 1)
            end = nxt if nxt != -1 else text.index("\ntasks:")
            block = pat.sub(rf'\g<1>"{digest}"\g<2>', text[start:end], count=1)
            text = text[:start] + block + text[end:]
    manifest_path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="offline hash + KAT check only (no network)")
    ap.add_argument("--force", action="store_true", help="re-download everything")
    ap.add_argument("--update-hashes", action="store_true", help="pin sha256 values into manifest.yaml")
    args = ap.parse_args(argv)

    manifest = load_manifest()
    if args.update_hashes:
        fetch(manifest, force=args.force, update_hashes=True)
        pin_hashes()
        print("pinned sha256 values in manifest.yaml")
        manifest = load_manifest()
    elif not args.verify:
        for k, v in fetch(manifest, force=args.force).items():
            print(f"{v:>10}  {k}")

    problems = verify(manifest)
    if problems:
        print("CORPUS PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"corpus OK: {len(manifest['projects'])} projects pinned+verified at {vendor_root()}")

    if args.verify:
        from . import selfcheck_kats

        bad = selfcheck_kats()
        if bad:
            print("KAT FAILURES:\n  " + "\n  ".join(bad), file=sys.stderr)
            return 2
        print("KATs OK: unperturbed slices match upstream known answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
