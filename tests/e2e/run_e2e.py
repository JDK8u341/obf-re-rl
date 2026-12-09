"""Sequential Tier 1 -> Tier 2 -> Tier 3 -> Tier 4 opaque-box E2E test runner.

Usage::

    PYTHONPATH=src python3 -m tests.e2e.run_e2e --collect-only
    PYTHONPATH=src python3 -m tests.e2e.run_e2e --tiers 1 --collect-only --report-json /tmp/e2e.json
    PYTHONPATH=src python3 -m tests.e2e.run_e2e --no-docker --report-json /tmp/e2e.json --report-md /tmp/e2e.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_E2E_DIR = Path(__file__).resolve().parent
_DEFAULT_REPO_ROOT = REPO_ROOT
_DEFAULT_TESTS_E2E_DIR = TESTS_E2E_DIR
SCHEMA_VERSION = "1.0"

TIER_LABELS: dict[str, str] = {
    "tier1": "Tier 1 (Feature Coverage)",
    "tier2": "Tier 2 (Boundary & Corner Cases)",
    "tier3": "Tier 3 (Cross-Feature Pairwise)",
    "tier4": "Tier 4 (Real-World Workloads)",
}

TIER_MINIMUMS: dict[str, int] = {
    "tier1": 75,
    "tier2": 75,
    "tier3": 15,
    "tier4": 8,
    "total": 173,
}

TOTAL_MIN_TESTS: int = TIER_MINIMUMS["total"]

TIER_SPECS: tuple[tuple[str, str, int], ...] = (
    ("tier1", "tests/e2e/test_tier1_*.py", TIER_MINIMUMS["tier1"]),
    ("tier2", "tests/e2e/test_tier2_*.py", TIER_MINIMUMS["tier2"]),
    ("tier3", "tests/e2e/test_tier3_*.py", TIER_MINIMUMS["tier3"]),
    ("tier4", "tests/e2e/test_tier4_*.py", TIER_MINIMUMS["tier4"]),
)

_TIER_ALIASES: dict[str, str] = {
    "1": "tier1",
    "tier1": "tier1",
    "2": "tier2",
    "tier2": "tier2",
    "3": "tier3",
    "tier3": "tier3",
    "4": "tier4",
    "tier4": "tier4",
}

_COLLECTED_RE = re.compile(r"(\d+)(?:/\d+)?\s+tests?\s+collected")
_FILE_COUNT_RE = re.compile(r"^\s*\S+\.py:\s+(\d+)\s*$")


def _resolve_e2e_base_dir() -> Path:
    return (
        TESTS_E2E_DIR
        if (TESTS_E2E_DIR != _DEFAULT_TESTS_E2E_DIR or REPO_ROOT == _DEFAULT_REPO_ROOT)
        else (REPO_ROOT / "tests" / "e2e")
    )


def discover_tier_files(rel_path: str) -> list[Path]:
    """Resolve a tier glob pattern or explicit path into sorted existing files."""
    raw = Path(rel_path)
    if glob.has_magic(rel_path):
        if raw.is_absolute():
            return sorted(Path(p) for p in glob.glob(rel_path) if Path(p).is_file())
        if raw.parent == Path("tests/e2e"):
            return sorted(p for p in _resolve_e2e_base_dir().glob(raw.name) if p.is_file())
        return sorted(p for p in REPO_ROOT.glob(rel_path) if p.is_file())

    if raw.is_absolute():
        candidate = raw
    elif raw.parent == Path("tests/e2e"):
        candidate = _resolve_e2e_base_dir() / raw.name
    else:
        candidate = REPO_ROOT / rel_path
    return [candidate] if candidate.is_file() else []


def normalize_tier_selection(raw_tiers: Sequence[str] | None) -> list[str]:
    """Parse ``--tiers`` tokens (e.g. ``['1,2']`` or ``['tier1', 'tier3']``) in strict order."""
    canonical_order = [name for name, _, _ in TIER_SPECS]
    if raw_tiers is None:
        return canonical_order

    chosen: set[str] = set()
    for token in raw_tiers:
        for piece in str(token).split(","):
            norm = piece.strip().lower()
            if not norm:
                continue
            if norm not in _TIER_ALIASES:
                raise ValueError(
                    f"Invalid tier {piece!r}; expected one of 1, 2, 3, 4, tier1..tier4"
                )
            chosen.add(_TIER_ALIASES[norm])

    if not chosen:
        raise ValueError(
            f"Empty tier selection {list(raw_tiers)!r}; expected one of 1, 2, 3, 4, tier1..tier4"
        )
    return [t for t in canonical_order if t in chosen]


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    root_path = str(REPO_ROOT)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in [src_path, root_path, *existing.split(os.pathsep)] if p]
    deduped = list(dict.fromkeys(parts))
    env["PYTHONPATH"] = os.pathsep.join(deduped)
    return env


def _parse_collect_output(stdout: str) -> tuple[int, list[str]]:
    node_ids: list[str] = []
    for ln in stdout.splitlines():
        stripped = ln.strip()
        if (
            stripped
            and not stripped.startswith(("=", "-", "<", "WARNING", "ERROR"))
            and ".py::" in stripped
            and " " not in stripped.split("::", 1)[0]
        ):
            node_ids.append(stripped)
    if node_ids:
        return len(node_ids), node_ids
    file_counts = [
        int(m.group(1))
        for ln in stdout.splitlines()
        if (m := _FILE_COUNT_RE.match(ln)) is not None
    ]
    if file_counts:
        return sum(file_counts), []
    match = _COLLECTED_RE.search(stdout)
    if match:
        return int(match.group(1)), []
    return 0, []


def _parse_junit_xml(xml_path: Path) -> dict[str, Any]:
    if not xml_path.is_file():
        return {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "passed": 0, "time_sec": 0.0}
    try:
        root = ET.parse(xml_path).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
        tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
        failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
        errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
        skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
        time_sec = sum(float(s.attrib.get("time", 0.0)) for s in suites)
    except (ET.ParseError, OSError, ValueError):
        return {"tests": 0, "failures": 0, "errors": 1, "skipped": 0, "passed": 0, "time_sec": 0.0}
    passed = max(0, tests - failures - errors - skipped)
    return {
        "tests": tests,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "passed": passed,
        "time_sec": round(time_sec, 3),
    }


def run_tier(
    tier_name: str,
    rel_path: str,
    min_required: int,
    *,
    collect_only: bool,
    no_docker: bool,
    env: dict[str, str],
) -> dict[str, Any]:
    """Run or collect a single E2E tier honestly without faking missing files or counts."""
    tier_files = discover_tier_files(rel_path)
    marker_expr = f"e2e and {tier_name} and not docker" if no_docker else f"e2e and {tier_name}"

    if not tier_files:
        return {
            "tier": tier_name,
            "label": TIER_LABELS.get(tier_name, tier_name),
            "file": rel_path,
            "exists": False,
            "marker_expr": marker_expr,
            "min_required": min_required,
            "collected": 0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "returncode": None,
            "duration_sec": 0.0,
            "status": "missing",
            "threshold_met": False,
            "stderr_tail": "",
        }

    t0 = time.monotonic()
    if collect_only:
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--strict-markers",
            "--collect-only",
            "-q",
            "--no-header",
            "-m",
            marker_expr,
            *(str(p) for p in tier_files),
        ]
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        duration = round(time.monotonic() - t0, 3)
        collected, _ = _parse_collect_output(proc.stdout)
        errors = 0 if proc.returncode == 0 else 1
        threshold_met = proc.returncode == 0 and collected >= min_required
        status = "collected" if threshold_met else ("error" if proc.returncode != 0 else "below_min")
        return {
            "tier": tier_name,
            "label": TIER_LABELS.get(tier_name, tier_name),
            "file": rel_path,
            "exists": True,
            "marker_expr": marker_expr,
            "min_required": min_required,
            "collected": collected,
            "passed": 0,
            "failed": 0,
            "errors": errors,
            "skipped": 0,
            "returncode": proc.returncode,
            "duration_sec": duration,
            "status": status,
            "threshold_met": threshold_met,
            "stderr_tail": proc.stderr[-500:] if proc.returncode != 0 else "",
        }

    with tempfile.TemporaryDirectory(prefix=f"e2e_junit_{tier_name}_") as tmpdir:
        junit_path = Path(tmpdir) / f"{tier_name}.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-o",
            "xfail_strict=true",
            "--strict-markers",
            "-q",
            "-m",
            marker_expr,
            f"--junitxml={junit_path}",
            *(str(p) for p in tier_files),
        ]
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        duration = round(time.monotonic() - t0, 3)
        stats = _parse_junit_xml(junit_path)

    collected = int(stats["tests"])
    passed = int(stats["passed"])
    failed = int(stats["failures"])
    errors = int(stats["errors"])
    skipped = int(stats["skipped"])
    if proc.returncode != 0 and failed == 0 and errors == 0:
        errors = 1
    threshold_met = skipped == 0 and collected >= min_required and passed >= min_required
    if proc.returncode != 0 or failed > 0 or errors > 0:
        status = "failed"
    elif skipped > 0:
        status = "skipped_forbidden"
    elif not threshold_met:
        status = "below_min"
    else:
        status = "passed"

    return {
        "tier": tier_name,
        "label": TIER_LABELS.get(tier_name, tier_name),
        "file": rel_path,
        "exists": True,
        "marker_expr": marker_expr,
        "min_required": min_required,
        "collected": collected,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "returncode": proc.returncode,
        "duration_sec": duration,
        "status": status,
        "threshold_met": threshold_met,
        "stderr_tail": (proc.stdout[-500:] + "\n" + proc.stderr[-500:]).strip()
        if status != "passed"
        else "",
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a GFM Markdown summary table for the sequential E2E run."""
    lines = [
        "# Opaque-Box 4-Tier E2E Test Report",
        "",
        f"- **Mode**: `{report['mode']}`",
        f"- **No-Docker Filter**: `{report['no_docker']}`",
        f"- **All Tiers Present**: `{report['all_tiers_present']}`",
        f"- **Thresholds Met**: `{report['thresholds_met']}`",
        f"- **Overall OK**: `{report['ok']}`",
        "",
        "| Tier | File | Exists | Collected | Min | Passed | Failed | Errors | Skipped | Status |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in report["tiers"]:
        lines.append(
            f"| {row['label']} | `{row['file']}` | "
            f"{'yes' if row['exists'] else 'no'} | {row['collected']} | "
            f"{row['min_required']} | {row['passed']} | {row['failed']} | "
            f"{row['errors']} | {row['skipped']} | `{row['status']}` |"
        )
    tot = report["totals"]
    lines.append(
        f"| **TOTAL** | — | — | **{tot['collected']}** | **{tot['min_required']}** | "
        f"**{tot['passed']}** | **{tot['failed']}** | **{tot['errors']}** | "
        f"**{tot['skipped']}** | `{'ok' if report['ok'] else 'fail'}` |"
    )
    lines.append("")
    return "\n".join(lines)


def run_e2e_suite(
    *,
    tiers: Sequence[str] | None = None,
    collect_only: bool = False,
    no_docker: bool = False,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Execute selected tiers sequentially in strict Tier 1 -> 2 -> 3 -> 4 order."""
    selected = normalize_tier_selection(tiers)
    spec_map = {name: (rel_path, min_req) for name, rel_path, min_req in TIER_SPECS}
    env = _build_env()

    tier_results: list[dict[str, Any]] = []
    halted = False
    for tier_name in selected:
        rel_path, min_req = spec_map[tier_name]
        if halted:
            tier_results.append(
                {
                    "tier": tier_name,
                    "label": TIER_LABELS.get(tier_name, tier_name),
                    "file": rel_path,
                    "exists": bool(discover_tier_files(rel_path)),
                    "marker_expr": (
                        f"e2e and {tier_name} and not docker"
                        if no_docker
                        else f"e2e and {tier_name}"
                    ),
                    "min_required": min_req,
                    "collected": 0,
                    "passed": 0,
                    "failed": 0,
                    "errors": 0,
                    "skipped": 0,
                    "returncode": None,
                    "duration_sec": 0.0,
                    "status": "stopped_fail_fast",
                    "threshold_met": False,
                    "stderr_tail": "",
                }
            )
            continue

        res = run_tier(
            tier_name,
            rel_path,
            min_req,
            collect_only=collect_only,
            no_docker=no_docker,
            env=env,
        )
        tier_results.append(res)
        tier_ok = (
            res["exists"]
            and res["returncode"] == 0
            and res["threshold_met"]
            and (
                collect_only
                or (
                    res["failed"] == 0
                    and res["errors"] == 0
                    and res["skipped"] == 0
                    and res["passed"] >= min_req
                )
            )
        )
        if fail_fast and not tier_ok:
            halted = True

    all_four = selected == [name for name, _, _ in TIER_SPECS]
    required_total = (
        TOTAL_MIN_TESTS if all_four else sum(spec_map[t][1] for t in selected)
    )
    total_collected = sum(r["collected"] for r in tier_results)
    total_passed = sum(r["passed"] for r in tier_results)
    total_failed = sum(r["failed"] for r in tier_results)
    total_errors = sum(r["errors"] for r in tier_results)
    total_skipped = sum(r["skipped"] for r in tier_results)
    total_duration = round(sum(r["duration_sec"] for r in tier_results), 3)

    all_tiers_present = all(r["exists"] for r in tier_results)
    if collect_only:
        thresholds_met = (
            all(r["threshold_met"] for r in tier_results)
            and total_collected >= required_total
        )
        ok = (
            all(r["exists"] and r["returncode"] == 0 for r in tier_results)
            and thresholds_met
        )
    else:
        thresholds_met = (
            all(r["threshold_met"] for r in tier_results)
            and total_collected >= required_total
            and total_passed >= required_total
            and total_skipped == 0
        )
        ok = (
            all(
                r["exists"]
                and r["returncode"] == 0
                and r["failed"] == 0
                and r["errors"] == 0
                and r["skipped"] == 0
                and r["passed"] >= r["min_required"]
                for r in tier_results
            )
            and thresholds_met
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "collect_only" if collect_only else "execute",
        "no_docker": no_docker,
        "fail_fast": fail_fast,
        "selected_tiers": selected,
        "tiers": tier_results,
        "totals": {
            "collected": total_collected,
            "min_required": required_total,
            "passed": total_passed,
            "failed": total_failed,
            "errors": total_errors,
            "skipped": total_skipped,
            "duration_sec": total_duration,
        },
        "all_tiers_present": all_tiers_present,
        "thresholds_met": thresholds_met,
        "ok": ok,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m tests.e2e.run_e2e",
        description="Sequential Tier 1 -> Tier 2 -> Tier 3 -> Tier 4 opaque-box E2E runner.",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Validate test discovery and tier minimum counts without executing tests.",
    )
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="Exclude @pytest.mark.docker tests when running or collecting.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop sequential progression after the first missing or failing tier.",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=None,
        help="Subset of tiers to run (accepts 1..4, tier1..tier4, or comma-separated e.g. 1,2).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON tier matrix report.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Optional output path for Markdown GFM tier matrix report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_e2e_suite(
        tiers=args.tiers,
        collect_only=args.collect_only,
        no_docker=args.no_docker,
        fail_fast=args.fail_fast,
    )
    md = render_markdown_report(report)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(md, encoding="utf-8")
    print(md)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
