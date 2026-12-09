"""Tier 1 Opaque-Box Feature Coverage Contract Tests — 3-Mode Toolchain (``F15`` / ``C8``).

Covers isolated happy-path opaque-box contracts for Feature #15 and Interface
Contract ``C8`` (``PROJECT.md`` & ``ORIGINAL_REQUEST.md`` Follow-ups
``2026-12-08T15:07:06Z`` and ``2026-12-08T15:11:52Z``):
  - Mode 1: Standard Reverse Engineering (``re`` / ``deobfuscate``)
  - Mode 2: Standard Obfuscation (``obfuscate --mode standard``)
  - Mode 3: Boost / Hybrid Adversarial Obfuscation
    (``obfuscate --mode boost|adversarial|hybrid``)
  - Turnkey Frontier API Evaluation CLI & 3-Bucket Provenance Honesty
    (``eval-frontier-api``)

Top-level imports reference ONLY baseline ``b3147b3`` + landed M1 modules.
All unimplemented M3 symbols (``obf_re_rl.toolchain``, ``FrontierAPIBackend``,
etc.) are loaded inside test bodies via ``require_module`` / ``require_attr``
so ``pytest --strict-markers --collect-only`` exits ``0`` and missing contracts
genuinely FAIL (zero ``pytest.skip`` / ``pytest.xfail``, zero
``@pytest.mark.asyncio``, 0.00 CU).
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.e2e.helpers import (
    ONE_BLOCK_ABI_H,
    ONE_BLOCK_C,
    ONE_BLOCK_DRIVER_C,
    SRC_DIR,
    compile_and_run_tsan,
    require_attr,
    require_module,
)

from obf_re_rl.cloud.mock_backend import MockInferenceBackend
from obf_re_rl.orchestrator import loop as loop_mod
from obf_re_rl.orchestrator.loop import VerifierClient, build_cli_parser
from obf_re_rl.protocol import (
    InferenceRequest,
    ModelSpec,
    PassPipelineSpec,
    SampleTaskRequest,
    TargetFunctionSpec,
)
from obf_re_rl.verifier.compiler import get_toolchain

# ---------------------------------------------------------------------------
# Private E2E-B Toolchain Test Helpers (0 CU, Strictly Opaque-Box)
# ---------------------------------------------------------------------------

_WEAK_PIPELINE_DICT: dict[str, Any] = {
    "toolchain": "x86_64_clang18_obfpass",
    "pipeline_stage": "optimizer_last",
    "seed": 1101,
    "max_text_ratio": 8.0,
    "passes": [
        {
            "name": "mba_sub",
            "enabled": True,
            "params": {"prob": 0.4, "depth": 1, "opaque_zero": 1, "seed": 1101},
        }
    ],
}

_STRONG_PIPELINE_DICT: dict[str, Any] = {
    "toolchain": "x86_64_clang18_obfpass",
    "pipeline_stage": "optimizer_last",
    "seed": 2207,
    "max_text_ratio": 8.0,
    "passes": [
        {
            "name": "mba_sub",
            "enabled": True,
            "params": {"prob": 0.5, "depth": 1, "opaque_zero": 1, "seed": 2207},
        },
        {
            "name": "const_enc",
            "enabled": True,
            "params": {"prob": 0.7, "steps": 2, "mode": "affine", "seed": 2208},
        },
        {
            "name": "bcf",
            "enabled": True,
            "params": {"prob": 0.35, "junk": 4, "seed": 2209},
        },
        {
            "name": "cff",
            "enabled": True,
            "params": {
                "prob": 1.0,
                "min_blocks": 2,
                "split_straight": 1,
                "mba_state": 1,
                "seed": 2210,
            },
        },
        {
            "name": "ind_br",
            "enabled": True,
            "params": {"prob": 0.8, "targets": "all", "seed": 2211},
        },
        {
            "name": "stack_alias",
            "enabled": True,
            "params": {"prob": 0.5, "slots": 8, "decoy_reads": 2, "seed": 2212},
        },
    ],
}

_ONE_BLOCK_STRONG_PIPELINE_DICT: dict[str, Any] = {
    "toolchain": "x86_64_clang18_obfpass",
    "pipeline_stage": "optimizer_last",
    "seed": 3201,
    "max_text_ratio": 8.0,
    "passes": [
        {
            "name": "mba_sub",
            "enabled": True,
            "params": {"prob": 0.5, "depth": 1, "seed": 3201},
        },
        {
            "name": "const_enc",
            "enabled": True,
            "params": {"prob": 0.7, "steps": 2, "mode": "affine", "seed": 3202},
        },
        {
            "name": "bcf",
            "enabled": True,
            "params": {"prob": 0.35, "junk": 4, "seed": 3203},
        },
        {
            "name": "cff",
            "enabled": True,
            "params": {"prob": 1.0, "min_blocks": 2, "split_straight": 1, "seed": 3204},
        },
        {
            "name": "ind_br",
            "enabled": True,
            "params": {"prob": 0.8, "targets": "all", "seed": 3205},
        },
    ],
}


def _make_adler32_wrong_stub(task: TargetFunctionSpec) -> str:
    """Return a compiling wrong-answer stub matching miniz_adler32's 3-arg mz_ulong ABI."""
    return (
        f"{task.abi_header}\n"
        f"mz_ulong {task.exported_symbol}"
        "(mz_ulong adler, const unsigned char *ptr, size_t buf_len) {\n"
        "    (void)adler;\n"
        "    (void)ptr;\n"
        "    (void)buf_len;\n"
        "    return 0xDEADBEEFUL;\n"
        "}\n"
    )


def _make_adler32_clean_hybrid_c(task: TargetFunctionSpec) -> str:
    """Return a functionally equivalent, TSan-clean Level-1 C variant of miniz_adler32."""
    transformed = task.ground_truth_c_code.replace(
        "{",
        "{\n    unsigned long _obf_l1_guard = (adler ^ adler);\n    adler += _obf_l1_guard;\n",
        1,
    )
    assert transformed != task.ground_truth_c_code
    return transformed


def _set_output_dir_kw(req_cls: type[Any], kw: dict[str, Any], out_dir: Path) -> bool:
    for key in ("output_dir", "out_dir"):
        if key in req_cls.model_fields:
            kw[key] = str(out_dir)
            return True
    return False


def _find_emitted_so(res: Any, out_dir: Path | None = None) -> Path | None:
    for attr in (
        "output_so_path",
        "so_path",
        "binary_path",
        "obfuscated_so_path",
        "output_binary_path",
    ):
        raw = getattr(res, attr, None)
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
    if out_dir is not None and out_dir.exists():
        so_files = sorted(out_dir.rglob("*.so"))
        if so_files:
            return so_files[0]
    return None


def _find_boost_trace_path(res: Any, out_dir: Path) -> Path | None:
    candidate = out_dir / "boost_trace.json"
    if candidate.is_file():
        return candidate
    for attr in ("boost_trace_path", "trace_path", "trace_json_path"):
        raw = getattr(res, attr, None)
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
    if out_dir.exists():
        matches = sorted(out_dir.rglob("boost_trace.json"))
        if matches:
            return matches[0]
    return None


def _extract_list_elem_model_fields(report_cls: type[Any], field_name: str) -> set[str] | None:
    """Return model_fields if field_name holds Pydantic BaseModel entries, else None."""
    finfo = report_cls.model_fields.get(field_name)
    if finfo is None:
        return None
    queue: list[Any] = [finfo.annotation]
    while queue:
        cur = queue.pop(0)
        if cur is None:
            continue
        if hasattr(cur, "model_fields"):
            return set(cur.model_fields.keys())
        queue.extend(get_args(cur))
    return None


def _subprocess_env_with_src() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return env


def _format_prompt_text(req: InferenceRequest) -> str:
    if req.messages:
        return "\n".join(str(m.get("content", "")) for m in req.messages)
    return str(req.prompt or "")


def _pipeline_xml(payload: dict[str, Any]) -> str:
    return f"<obf_pipeline>\n{json.dumps(payload, indent=2)}\n</obf_pipeline>"


def _sample_live_task(client: TestClient) -> TargetFunctionSpec:
    vc = VerifierClient(client=client)
    resp = vc.sample_task(SampleTaskRequest(task_id="miniz_adler32"))
    return resp.task


def _make_spy_backend(
    handler: Any,
) -> tuple[MockInferenceBackend, list[InferenceRequest]]:
    recorded: list[InferenceRequest] = []

    def _response_fn(req: InferenceRequest, sample_idx: int) -> str:
        recorded.append(req)
        return str(handler(req, sample_idx))

    return MockInferenceBackend(response_fn=_response_fn), recorded


def _inspect_elf_forbidden_tags(so_path: Path) -> dict[str, list[str]]:
    dyn = subprocess.run(
        ["readelf", "-d", str(so_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    rel = subprocess.run(
        ["readelf", "-r", str(so_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    forbidden_dyn = [
        ln.strip()
        for ln in dyn.stdout.splitlines()
        if any(tag in ln for tag in ("TEXTREL", "INIT_ARRAY", "PREINIT_ARRAY"))
    ]
    text_relas: list[str] = []
    in_text_rel = False
    for ln in rel.stdout.splitlines():
        if ln.startswith("Relocation section"):
            in_text_rel = ".rela.text" in ln or ".rel.text" in ln
        elif in_text_rel and ln.strip() and not ln.lstrip().startswith("Offset"):
            text_relas.append(ln.strip())
    return {"forbidden_dyn": forbidden_dyn, "text_relas": text_relas}


def _construct_engine(
    engine_cls: type[Any],
    *,
    verifier: Any,
    blue_backend: Any = None,
    red_backend: Any = None,
) -> Any:
    """Instantiate ``ToolchainEngine`` honoring its public constructor parameter names."""
    sig = inspect.signature(engine_cls.__init__)
    params = set(sig.parameters)
    kwargs: dict[str, Any] = {}
    if "verifier" in params:
        kwargs["verifier"] = verifier
    elif "verifier_client" in params:
        kwargs["verifier_client"] = verifier
    if blue_backend is not None and "blue_backend" in params:
        kwargs["blue_backend"] = blue_backend
    if red_backend is not None and "red_backend" in params:
        kwargs["red_backend"] = red_backend
    if "blue_model" in params:
        kwargs["blue_model"] = ModelSpec(model_id="mock-blue-monster")
    if "red_model" in params:
        kwargs["red_model"] = ModelSpec(model_id="mock-red-monster")
    return engine_cls(**kwargs)


def _find_frontier_backend_cls() -> type[Any]:
    """Locate M3 ``FrontierAPIBackend`` across sanctioned public cloud/toolchain modules."""
    for mod_path in (
        "obf_re_rl.cloud.frontier_api",
        "obf_re_rl.cloud.openai_compat",
        "obf_re_rl.toolchain",
    ):
        try:
            mod = require_module(mod_path)
        except ImportError:
            continue
        if hasattr(mod, "FrontierAPIBackend"):
            return mod.FrontierAPIBackend
    mod = require_module("obf_re_rl.cloud.frontier_api")
    return require_attr(mod, "FrontierAPIBackend")


def _find_frontier_report_symbols() -> Any:
    """Locate M3 frontier provenance report models/builder across public modules."""
    for mod_path in (
        "obf_re_rl.toolchain",
        "obf_re_rl.cloud.frontier_api",
        "obf_re_rl.orchestrator.eval_frontier",
    ):
        try:
            mod = require_module(mod_path)
        except ImportError:
            continue
        for attr in (
            "FrontierEvalReport",
            "FrontierEvaluationReport",
            "build_frontier_eval_report",
        ):
            if hasattr(mod, attr):
                return mod
    mod = require_module("obf_re_rl.toolchain")
    require_attr(mod, "FrontierEvalReport")
    return mod


def _wrap_sample_task_spy(
    vc: VerifierClient,
    fallback_task: TargetFunctionSpec,
    *,
    mock_red_backend: MockInferenceBackend | None = None,
) -> tuple[dict[str, str], dict[str, TargetFunctionSpec]]:
    """Spy on ``vc.sample_task`` so mocks dynamically match the materialized Task."""
    live_gt_by_task: dict[str, str] = {
        fallback_task.task_id: fallback_task.ground_truth_c_code,
        "__latest__": fallback_task.ground_truth_c_code,
    }
    live_tasks: dict[str, TargetFunctionSpec] = {
        fallback_task.task_id: fallback_task,
        "__latest__": fallback_task,
    }
    orig_sample = vc.sample_task

    def _wrapped_sample(req: SampleTaskRequest | None = None) -> Any:
        resp = orig_sample(req)
        t = resp.task
        live_gt_by_task[t.task_id] = t.ground_truth_c_code
        live_gt_by_task["__latest__"] = t.ground_truth_c_code
        live_tasks[t.task_id] = t
        live_tasks["__latest__"] = t
        if mock_red_backend is not None:
            mock_red_backend.reference_solutions[t.task_id] = t.ground_truth_c_code
        return resp

    vc.sample_task = _wrapped_sample  # type: ignore[method-assign]
    return live_gt_by_task, live_tasks


def _build_red_agent_scripted_handler(
    *,
    cracked_c: Any,
    fail_stub_c: Any,
    crack_predicate: Any,
) -> Any:
    """Deterministic scripted Red agent obeying the real RE workstation protocol."""
    turn_counter: dict[str, int] = {}

    def _handler(req: InferenceRequest, _sample_idx: int) -> str:
        prompt_text = _format_prompt_text(req)
        key = str(req.metadata.get("session_id") or req.task_id or "default")
        n = turn_counter.get(key, 0)
        turn_counter[key] = n + 1
        should_crack = bool(crack_predicate(prompt_text, req))
        if n == 0:
            return (
                '<tool_call>{"name": "inspect_binary", "arguments": {"mode": "summary"}}'
                "</tool_call>"
            )
        raw_cand = cracked_c if should_crack else fail_stub_c
        cand = str(raw_cand(req)) if callable(raw_cand) else str(raw_cand)
        payload = {"name": "submit_final_c", "arguments": {"c_code": cand}}
        return f"<tool_call>{json.dumps(payload)}</tool_call>"

    return _handler


# ===========================================================================
# Tier 1 Feature #15 / Contract C8 Tests (14 Genuine Opaque-Box Contracts)
# ===========================================================================


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_toolchain_schema_contracts_and_strict_forbid() -> None:
    """F15.1: C8 exports ToolchainEngine + 5 strict Pydantic schemas with JSON round-trip."""
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    re_req_cls = require_attr(tc_mod, "RERequest")
    re_res_cls = require_attr(tc_mod, "REResult")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")
    obf_res_cls = require_attr(tc_mod, "ObfuscateResult")
    telem_cls = require_attr(tc_mod, "BoostRoundTelemetry")

    assert callable(getattr(engine_cls, "deobfuscate", None))
    assert callable(getattr(engine_cls, "obfuscate", None))

    # Required C8 fields on REResult, ObfuscateResult, and BoostRoundTelemetry
    for field in (
        "full_pass",
        "compile_ok",
        "tests_passed",
        "tests_total",
        "compression_ratio",
        "wall_sec",
        "turns",
        "compactions",
    ):
        assert field in re_res_cls.model_fields, f"REResult missing C8 field {field!r}"

    for field in (
        "mode",
        "rounds_executed",
        "best_round",
        "selected_pipeline",
        "red_defeated",
        "boost_trace",
    ):
        assert field in obf_res_cls.model_fields, f"ObfuscateResult missing C8 field {field!r}"

    for field in (
        "red_full_pass",
        "red_partial_vector_pass",
        "red_wall_sec",
        "red_turns",
        "red_recovery_ratio",
        "r2_cfg_blinding_rate",
        "exploited_weaknesses",
        "size_ratio",
        "runtime_ratio",
        "adversarial_score",
    ):
        assert field in telem_cls.model_fields, f"BoostRoundTelemetry missing C8 field {field!r}"

    sample_pipeline = PassPipelineSpec.model_validate(_WEAK_PIPELINE_DICT)
    re_req = re_req_cls(task_id="miniz_adler32", time_budget_sec=60.0)
    re_res_kw: dict[str, Any] = {
        "full_pass": True,
        "compile_ok": True,
        "tests_passed": 16,
        "tests_total": 16,
        "compression_ratio": 2.4,
        "wall_sec": 3.2,
        "turns": 4,
        "compactions": 1,
    }
    for c_key in ("recovered_c", "recovered_c_code", "c_code"):
        if c_key in re_res_cls.model_fields:
            re_res_kw[c_key] = ONE_BLOCK_C
            break
    re_res = re_res_cls(**re_res_kw)

    obf_req = obf_req_cls(
        task_id="miniz_adler32",
        mode="boost",
        boost_rounds=3,
        candidates_per_round=2,
        max_size_ratio=8.0,
        max_runtime_ratio=10.0,
    )
    telem_kw: dict[str, Any] = {
        "red_full_pass": False,
        "red_partial_vector_pass": 0.25,
        "red_wall_sec": 12.5,
        "red_turns": 6,
        "red_recovery_ratio": 0.25,
        "r2_cfg_blinding_rate": 0.82,
        "exploited_weaknesses": ["linear_const_recovery"],
        "size_ratio": 3.1,
        "runtime_ratio": 1.8,
        "adversarial_score": 0.91,
    }
    for r_key in ("round_index", "round", "round_num"):
        if r_key in telem_cls.model_fields:
            telem_kw[r_key] = 1
            break
    telem = telem_cls(**telem_kw)
    obf_res = obf_res_cls(
        mode="boost",
        rounds_executed=2,
        best_round=1,
        selected_pipeline=sample_pipeline,
        red_defeated=True,
        boost_trace=[telem],
    )

    for model_cls, instance in (
        (re_req_cls, re_req),
        (re_res_cls, re_res),
        (obf_req_cls, obf_req),
        (telem_cls, telem),
        (obf_res_cls, obf_res),
    ):
        dumped = instance.model_dump_json()
        reloaded = model_cls.model_validate_json(dumped)
        assert reloaded == instance

        bad_payload = instance.model_dump(mode="python")
        bad_payload["unexpected_extra_c8_field"] = "forbidden"
        with pytest.raises(ValidationError):
            model_cls.model_validate(bad_payload)


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode1_deobfuscate_task_id_live_verifier(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.2: Mode 1 Standard RE by task_id over live verifier + agentic_compact mock."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    re_req_cls = require_attr(tc_mod, "RERequest")
    re_res_cls = require_attr(tc_mod, "REResult")

    task = _sample_live_task(e2e_verifier_client)
    red_backend = MockInferenceBackend(
        strategy="agentic_compact",
        reference_solutions={task.task_id: task.ground_truth_c_code},
    )
    vc = VerifierClient(client=e2e_verifier_client)
    _wrap_sample_task_spy(vc, task, mock_red_backend=red_backend)
    engine = _construct_engine(engine_cls, verifier=vc, red_backend=red_backend)

    out_dir = tmp_path / "re_task_out"
    req_kwargs: dict[str, Any] = {"task_id": task.task_id, "time_budget_sec": 60.0}
    out_path_expected: Path | None = None
    if "output_dir" in re_req_cls.model_fields:
        req_kwargs["output_dir"] = str(out_dir)
        out_path_expected = out_dir
    elif "out_dir" in re_req_cls.model_fields:
        req_kwargs["out_dir"] = str(out_dir)
        out_path_expected = out_dir
    elif "output_path" in re_req_cls.model_fields:
        out_path_expected = out_dir / "recovered.c"
        req_kwargs["output_path"] = str(out_path_expected)

    res = engine.deobfuscate(re_req_cls(**req_kwargs))
    assert isinstance(res, re_res_cls)
    assert res.full_pass is True
    assert res.compile_ok is True
    assert res.tests_total > 0
    assert res.tests_passed == res.tests_total
    assert res.compression_ratio is not None and res.compression_ratio > 0.0
    assert res.wall_sec >= 0.0
    assert res.turns >= 1
    assert res.compactions >= 1
    assert len(red_backend.recorded_requests) >= 1

    recovered_text = (
        getattr(res, "recovered_c", None)
        or getattr(res, "recovered_c_code", None)
        or getattr(res, "c_code", None)
    )
    if not recovered_text:
        for p_attr in ("output_c_path", "recovered_c_path", "output_path"):
            p_val = getattr(res, p_attr, None)
            if p_val and Path(p_val).is_file():
                recovered_text = Path(p_val).read_text(encoding="utf-8")
                break

    if out_path_expected is not None:
        if out_path_expected.suffix == ".c":
            assert out_path_expected.is_file(), f"Missing recovered C output at {out_path_expected}"
            file_text = out_path_expected.read_text(encoding="utf-8").strip()
            assert file_text, f"Empty recovered C output at {out_path_expected}"
            recovered_text = recovered_text or file_text
        else:
            assert out_dir.is_dir(), f"Expected output_dir created at {out_dir}"
            c_files = list(out_dir.rglob("*.c"))
            assert c_files, f"Expected recovered .c file inside {out_dir}"
            file_text = c_files[0].read_text(encoding="utf-8").strip()
            assert file_text, f"Empty recovered .c file at {c_files[0]}"
            recovered_text = recovered_text or file_text

    assert isinstance(recovered_text, str) and recovered_text.strip(), (
        "Mode 1 Standard RE must populate non-empty recovered C source on REResult or output file"
    )


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode1_deobfuscate_raw_binary_and_abi_paths(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.3: Mode 1 Standard RE from raw libobf.so + abi.h paths with zero C-source leak."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    re_req_cls = require_attr(tc_mod, "RERequest")

    sentinel_c = (
        ONE_BLOCK_ABI_H.strip()
        + "\n\n"
        + """uint32_t target_fn(uint32_t a, uint32_t b) {
    /* SECRET_ORIG_SENTINEL_MARKER_9911 */
    uint32_t x = a ^ 0x9e3779b9u;
    uint32_t y = (b * 0x85ebca6bu) + (x >> 3);
    x ^= y * 0x27d4eb2du;
    y += (x >> 7) ^ (a << 2);
    return (x + y) ^ (y << 5);
}
"""
    )

    tc = get_toolchain("x86_64_clang18_obfpass")
    comp = tc.compile_shared(
        sentinel_c,
        ONE_BLOCK_ABI_H,
        pass_pipeline=PassPipelineSpec.model_validate(_WEAK_PIPELINE_DICT),
    )
    try:
        assert comp.ok and comp.so_path is not None
        so_copy = tmp_path / "user_libobf.so"
        so_copy.write_bytes(comp.so_path.read_bytes())
        abi_file = tmp_path / "user_abi.h"
        abi_file.write_text(ONE_BLOCK_ABI_H, encoding="utf-8")
    finally:
        comp.cleanup()

    red_spy, red_reqs = _make_spy_backend(
        _build_red_agent_scripted_handler(
            cracked_c=ONE_BLOCK_C,
            fail_stub_c=ONE_BLOCK_C,
            crack_predicate=lambda _p, _r: True,
        )
    )
    vc = VerifierClient(client=e2e_verifier_client)
    engine = _construct_engine(engine_cls, verifier=vc, red_backend=red_spy)

    req_kwargs: dict[str, Any] = {"time_budget_sec": 60.0}
    for key in ("so_path", "binary_path", "libobf_path"):
        if key in re_req_cls.model_fields:
            req_kwargs[key] = str(so_copy)
            break
    for key in ("abi_path", "abi_header_path", "abi_h_path"):
        if key in re_req_cls.model_fields:
            req_kwargs[key] = str(abi_file)
            break
    else:
        if "abi_header" in re_req_cls.model_fields:
            req_kwargs["abi_header"] = ONE_BLOCK_ABI_H

    res = engine.deobfuscate(re_req_cls(**req_kwargs))
    assert res.compile_ok is True
    assert res.turns >= 1
    assert len(red_reqs) >= 1
    for req in red_reqs:
        prompt_text = _format_prompt_text(req)
        assert "SECRET_ORIG_SENTINEL_MARKER_9911" not in prompt_text


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode2_standard_obfuscate_cfg_profile_sla_zero_red(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.4: Mode 2 Standard Obfuscation injects <cfg_profile>, passes SLA/TSan/ELF, 0 Red calls."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")
    obf_res_cls = require_attr(tc_mod, "ObfuscateResult")

    blue_spy, blue_reqs = _make_spy_backend(
        lambda _req, _idx: _pipeline_xml(_STRONG_PIPELINE_DICT)
    )
    red_calls: list[InferenceRequest] = []

    def _forbid_red(req: InferenceRequest, _idx: int) -> str:
        red_calls.append(req)
        raise AssertionError("Red backend MUST NOT be called in mode='standard'")

    red_trap = MockInferenceBackend(response_fn=_forbid_red)
    vc = VerifierClient(client=e2e_verifier_client)
    engine = _construct_engine(
        engine_cls,
        verifier=vc,
        blue_backend=blue_spy,
        red_backend=red_trap,
    )

    out_dir = tmp_path / "std_obf_out"
    req_kwargs: dict[str, Any] = {
        "task_id": "miniz_adler32",
        "mode": "standard",
        "max_size_ratio": 8.0,
        "max_runtime_ratio": 10.0,
    }
    _set_output_dir_kw(obf_req_cls, req_kwargs, out_dir)

    res = engine.obfuscate(obf_req_cls(**req_kwargs))
    assert isinstance(res, obf_res_cls)
    assert res.mode == "standard"
    assert getattr(res, "red_attack_rounds", res.rounds_executed) == 0
    assert red_calls == [], "mode='standard' invoked Red backend"
    assert len(blue_reqs) >= 1
    assert any("<cfg_profile>" in _format_prompt_text(r) for r in blue_reqs), (
        "Mode 2 Standard Obfuscation must supply <cfg_profile> telemetry to Blue"
    )
    assert isinstance(res.selected_pipeline, PassPipelineSpec)

    so_path = _find_emitted_so(res, out_dir)
    assert so_path is not None and so_path.is_file() and so_path.stat().st_size > 0, (
        f"ObfuscateResult must emit a non-empty .so binary (res={res}, out_dir={out_dir})"
    )

    elf_audit = _inspect_elf_forbidden_tags(so_path)
    assert elf_audit["forbidden_dyn"] == [], f"Forbidden ELF tags: {elf_audit['forbidden_dyn']}"
    assert elf_audit["text_relas"] == [], f"Forbidden .text relocs: {elf_audit['text_relas']}"

    if getattr(res, "size_ratio", None) is not None:
        assert float(res.size_ratio) <= 8.0
    if getattr(res, "runtime_ratio", None) is not None:
        assert float(res.runtime_ratio) <= 10.0


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode2_standard_obfuscate_standalone_c_source_and_tsan(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.5: Mode 2 Standard Obfuscation from standalone C + abi.h verified with 8-thread TSan."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    src_file = tmp_path / "one_block.c"
    abi_file = tmp_path / "one_block.h"
    src_file.write_text(ONE_BLOCK_C, encoding="utf-8")
    abi_file.write_text(ONE_BLOCK_ABI_H, encoding="utf-8")

    blue_spy, _ = _make_spy_backend(
        lambda _req, _idx: _pipeline_xml(_ONE_BLOCK_STRONG_PIPELINE_DICT)
    )
    vc = VerifierClient(client=e2e_verifier_client)
    engine = _construct_engine(engine_cls, verifier=vc, blue_backend=blue_spy)

    req_kwargs: dict[str, Any] = {"mode": "standard", "max_size_ratio": 8.0}
    for key in ("source_path", "c_source_path", "c_path"):
        if key in obf_req_cls.model_fields:
            req_kwargs[key] = str(src_file)
            break
    else:
        if "c_source" in obf_req_cls.model_fields:
            req_kwargs["c_source"] = ONE_BLOCK_C
    for key in ("abi_path", "abi_header_path", "abi_h_path"):
        if key in obf_req_cls.model_fields:
            req_kwargs[key] = str(abi_file)
            break
    else:
        if "abi_header" in obf_req_cls.model_fields:
            req_kwargs["abi_header"] = ONE_BLOCK_ABI_H
    if "driver_c" in obf_req_cls.model_fields:
        req_kwargs["driver_c"] = ONE_BLOCK_DRIVER_C
    _set_output_dir_kw(obf_req_cls, req_kwargs, tmp_path / "out")

    res = engine.obfuscate(obf_req_cls(**req_kwargs))
    assert res.mode == "standard"
    assert isinstance(res.selected_pipeline, PassPipelineSpec)

    tsan = compile_and_run_tsan(
        ONE_BLOCK_C,
        ONE_BLOCK_ABI_H,
        ONE_BLOCK_DRIVER_C,
        pass_pipeline=res.selected_pipeline,
        num_threads=8,
        calls_per_thread=500,
    )
    assert tsan["compile_ok"] is True
    assert tsan["ok"] is True, f"TSan failed on Mode 2 output: {tsan}"
    assert tsan["data_race_detected"] is False
    assert tsan["has_obf_sink"] is False


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode3_boost_closed_loop_and_boost_trace_json(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.6: Mode 3 Boost (3 rounds, 2 cands/round) closed-loop Blue<->Red + boost_trace.json."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")
    telem_cls = require_attr(tc_mod, "BoostRoundTelemetry")

    task = _sample_live_task(e2e_verifier_client)
    vc = VerifierClient(client=e2e_verifier_client)
    live_gt_by_task, live_tasks = _wrap_sample_task_spy(vc, task)
    round_call = {"blue": 0}

    def _blue_fn(_req: InferenceRequest, _idx: int) -> str:
        round_call["blue"] += 1
        # Round 1 emits weak pipeline; Rounds 2+ emit strong anti-frontier pipeline
        if round_call["blue"] <= 2:
            return _pipeline_xml(_WEAK_PIPELINE_DICT)
        return _pipeline_xml(_STRONG_PIPELINE_DICT)

    blue_spy, _ = _make_spy_backend(_blue_fn)
    red_spy, red_reqs = _make_spy_backend(
        _build_red_agent_scripted_handler(
            cracked_c=lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"],
            fail_stub_c=lambda r: _make_adler32_wrong_stub(
                live_tasks.get(r.task_id) or live_tasks["__latest__"]
            ),
            crack_predicate=lambda _p, _r: round_call["blue"] <= 2,
        )
    )

    engine = _construct_engine(
        engine_cls,
        verifier=vc,
        blue_backend=blue_spy,
        red_backend=red_spy,
    )

    out_dir = tmp_path / "boost_closed_loop"
    req_kwargs: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 3,
        "candidates_per_round": 2,
        "max_size_ratio": 8.0,
        "max_runtime_ratio": 10.0,
    }
    _set_output_dir_kw(obf_req_cls, req_kwargs, out_dir)

    res = engine.obfuscate(obf_req_cls(**req_kwargs))
    assert res.mode == "boost"
    assert res.rounds_executed >= 2
    assert 1 <= res.best_round <= res.rounds_executed
    assert isinstance(res.selected_pipeline, PassPipelineSpec)
    assert len(red_reqs) >= 1, "Boost mode must run live Red workstation attacks"
    assert len(res.boost_trace) == res.rounds_executed

    trace_path = _find_boost_trace_path(res, out_dir)
    assert trace_path is not None and trace_path.is_file(), (
        f"Missing boost_trace.json at {out_dir / 'boost_trace.json'} or res.boost_trace_path"
    )
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    for key in (
        "mode",
        "rounds_executed",
        "best_round",
        "selected_pipeline",
        "red_defeated",
        "boost_trace",
    ):
        assert key in trace_doc, f"boost_trace.json missing C8 key {key!r}"
    for entry in trace_doc["boost_trace"]:
        validated = telem_cls.model_validate(entry)
        assert 0.0 <= validated.r2_cfg_blinding_rate <= 1.0


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode3_adversarial_and_hybrid_c_ir_composition(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.7: Mode 3 'adversarial' alias & 'hybrid' mode with allow_hybrid_c_ir=True."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    task = _sample_live_task(e2e_verifier_client)
    vc = VerifierClient(client=e2e_verifier_client)
    live_gt_by_task, live_tasks = _wrap_sample_task_spy(vc, task)

    def _hybrid_blue_fn(req: InferenceRequest, _idx: int) -> str:
        cur_task = live_tasks.get(req.task_id) or live_tasks["__latest__"]
        clean_hybrid_c = _make_adler32_clean_hybrid_c(cur_task)
        return f"```c\n{clean_hybrid_c}\n```\n\n{_pipeline_xml(_STRONG_PIPELINE_DICT)}"

    blue_spy, _ = _make_spy_backend(_hybrid_blue_fn)
    red_spy, _ = _make_spy_backend(
        _build_red_agent_scripted_handler(
            cracked_c=lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"],
            fail_stub_c=lambda r: _make_adler32_wrong_stub(
                live_tasks.get(r.task_id) or live_tasks["__latest__"]
            ),
            crack_predicate=lambda _p, _r: False,
        )
    )
    engine = _construct_engine(
        engine_cls,
        verifier=vc,
        blue_backend=blue_spy,
        red_backend=red_spy,
    )

    adv_dir = tmp_path / "adv_out"
    adv_kwargs: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "adversarial",
        "boost_rounds": 2,
        "candidates_per_round": 1,
    }
    _set_output_dir_kw(obf_req_cls, adv_kwargs, adv_dir)
    adv_res = engine.obfuscate(obf_req_cls(**adv_kwargs))
    assert adv_res.rounds_executed >= 1
    assert isinstance(adv_res.selected_pipeline, PassPipelineSpec)
    adv_trace = _find_boost_trace_path(adv_res, adv_dir)
    assert adv_trace is not None and adv_trace.is_file()

    hyb_dir = tmp_path / "hyb_out"
    hyb_kwargs: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "hybrid",
        "boost_rounds": 2,
        "candidates_per_round": 1,
        "allow_hybrid_c_ir": True,
    }
    _set_output_dir_kw(obf_req_cls, hyb_kwargs, hyb_dir)
    hyb_res = engine.obfuscate(obf_req_cls(**hyb_kwargs))
    assert hyb_res.mode == "hybrid"
    assert hyb_res.rounds_executed >= 1
    assert isinstance(hyb_res.selected_pipeline, PassPipelineSpec)
    hyb_trace = _find_boost_trace_path(hyb_res, hyb_dir)
    assert hyb_trace is not None and hyb_trace.is_file()
    hyb_so = _find_emitted_so(hyb_res, hyb_dir)
    assert hyb_so is not None and hyb_so.is_file() and hyb_so.stat().st_size > 0


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode3_boost_lexicographic_pareto_selection(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.8: Mode 3 lexicographic Pareto picks Round 2 stronger Red-defeating binary over R1."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    task = _sample_live_task(e2e_verifier_client)
    vc = VerifierClient(client=e2e_verifier_client)
    live_gt_by_task, live_tasks = _wrap_sample_task_spy(vc, task)
    state = {"round": 0}

    def _blue_fn(_req: InferenceRequest, _idx: int) -> str:
        state["round"] += 1
        if state["round"] == 1:
            return _pipeline_xml(_WEAK_PIPELINE_DICT)
        return _pipeline_xml(_STRONG_PIPELINE_DICT)

    blue_spy, _ = _make_spy_backend(_blue_fn)
    red_spy, _ = _make_spy_backend(
        _build_red_agent_scripted_handler(
            cracked_c=lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"],
            fail_stub_c=lambda r: _make_adler32_wrong_stub(
                live_tasks.get(r.task_id) or live_tasks["__latest__"]
            ),
            crack_predicate=lambda _p, _r: state["round"] == 1,
        )
    )
    engine = _construct_engine(
        engine_cls,
        verifier=vc,
        blue_backend=blue_spy,
        red_backend=red_spy,
    )

    req_kwargs: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 2,
        "candidates_per_round": 1,
    }
    _set_output_dir_kw(obf_req_cls, req_kwargs, tmp_path / "pareto_out")

    res = engine.obfuscate(obf_req_cls(**req_kwargs))
    assert res.best_round == 2, f"Expected stronger Round 2 selected over cracked Round 1: {res}"
    assert res.red_defeated is True
    selected_names = {p.name for p in res.selected_pipeline.passes if p.enabled}
    assert "ind_br" in selected_names and "cff" in selected_names


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_mode3_boost_heuristic_critique_diagnostics(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    tmp_path: Path,
) -> None:
    """F15.9: Boost extracts non-empty exploited_weaknesses & injects Round 1 critique into R2."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")
    engine_cls = require_attr(tc_mod, "ToolchainEngine")
    obf_req_cls = require_attr(tc_mod, "ObfuscateRequest")

    task = _sample_live_task(e2e_verifier_client)
    vc = VerifierClient(client=e2e_verifier_client)
    live_gt_by_task, live_tasks = _wrap_sample_task_spy(vc, task)
    state = {"calls": 0}

    def _blue_fn(_req: InferenceRequest, _idx: int) -> str:
        state["calls"] += 1
        return _pipeline_xml(
            _WEAK_PIPELINE_DICT if state["calls"] == 1 else _STRONG_PIPELINE_DICT
        )

    blue_spy, blue_reqs = _make_spy_backend(_blue_fn)
    red_spy, _ = _make_spy_backend(
        _build_red_agent_scripted_handler(
            cracked_c=lambda r: live_gt_by_task.get(r.task_id) or live_gt_by_task["__latest__"],
            fail_stub_c=lambda r: _make_adler32_wrong_stub(
                live_tasks.get(r.task_id) or live_tasks["__latest__"]
            ),
            crack_predicate=lambda _p, _r: state["calls"] == 1,
        )
    )
    engine = _construct_engine(
        engine_cls,
        verifier=vc,
        blue_backend=blue_spy,
        red_backend=red_spy,
    )

    req_kwargs: dict[str, Any] = {
        "task_id": task.task_id,
        "mode": "boost",
        "boost_rounds": 2,
        "candidates_per_round": 1,
    }
    _set_output_dir_kw(obf_req_cls, req_kwargs, tmp_path / "critique_out")

    res = engine.obfuscate(obf_req_cls(**req_kwargs))
    assert len(res.boost_trace) >= 2
    r1_telem = res.boost_trace[0]
    assert r1_telem.red_full_pass is True
    assert isinstance(r1_telem.exploited_weaknesses, list)
    assert len(r1_telem.exploited_weaknesses) >= 1
    assert all(isinstance(w, str) and w.strip() for w in r1_telem.exploited_weaknesses)

    assert len(blue_reqs) >= 2
    prompt_r1 = _format_prompt_text(blue_reqs[0])
    prompt_r2 = _format_prompt_text(blue_reqs[1])
    assert prompt_r2 != prompt_r1
    critique_markers = (
        "<boost_critique>",
        "red_full_pass",
        "exploited_weaknesses",
        "r2_cfg_blinding",
        r1_telem.exploited_weaknesses[0],
    )
    assert any(marker in prompt_r2 for marker in critique_markers), (
        f"Round 2 Blue prompt lacked Round 1 Red critique markers: {prompt_r2[:400]}"
    )


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_eval_frontier_api_cli_registration_and_dry_run(tmp_path: Path) -> None:
    """F15.10: Turnkey eval-frontier-api CLI subcommand registered & 0-CU dry-run emits report."""
    parser = build_cli_parser()
    subparsers_actions = [
        a for a in parser._actions if getattr(a, "choices", None) is not None
    ]
    assert subparsers_actions
    choices = subparsers_actions[0].choices
    assert "eval-frontier-api" in choices, (
        f"Missing 'eval-frontier-api' CLI subcommand; found: {sorted(choices)}"
    )

    env = _subprocess_env_with_src()
    proc = subprocess.run(
        [sys.executable, "-m", "obf_re_rl.orchestrator.loop", "eval-frontier-api", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"eval-frontier-api --help failed: {proc.stderr}"
    help_text = proc.stdout + proc.stderr
    for flag in ("--provider", "--model", "--output-dir"):
        assert flag in help_text, f"eval-frontier-api --help missing {flag!r}"

    out_dir = tmp_path / "frontier_dry_run"
    rc = loop_mod.main(
        [
            "eval-frontier-api",
            "--provider",
            "openai",
            "--model",
            "gpt-6-cyber",
            "--dry-run",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    json_reports = list(out_dir.rglob("*.json"))
    assert json_reports, f"Expected dry-run JSON report in {out_dir}"
    doc = json.loads(json_reports[0].read_text(encoding="utf-8"))
    assert isinstance(doc, dict)


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_frontier_eval_three_bucket_provenance_separation() -> None:
    """F15.11: Strict 3-bucket provenance separation with GPT6-Cyber literature anchor honesty."""
    mod = _find_frontier_report_symbols()
    report_cls = getattr(mod, "FrontierEvalReport", None) or getattr(
        mod, "FrontierEvaluationReport", None
    )
    assert report_cls is not None, "Missing FrontierEvalReport schema"

    for bucket in (
        "direct_local_open_weight",
        "direct_proprietary_api",
        "published_literature_anchor",
    ):
        assert bucket in report_cls.model_fields, (
            f"Frontier eval report schema missing required bucket {bucket!r}"
        )

    anchor_fields = _extract_list_elem_model_fields(report_cls, "published_literature_anchor")
    anchor_candidates: dict[str, Any] = {
        "model_id": "gpt-6-cyber",
        "model": "gpt-6-cyber",
        "provenance": "published_literature_anchor",
        "provenance_bucket": "published_literature_anchor",
        "bucket": "published_literature_anchor",
        "direct_held_out_executed": False,
        "benchmark_name": "CyberGym-RE-2026",
        "citation_url": "https://example.org/papers/gpt6-cyber-2026",
        "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
        "reported_score": 0.42,
    }
    if anchor_fields is not None:
        anchor_entry = {k: v for k, v in anchor_candidates.items() if k in anchor_fields}
    else:
        anchor_entry = {
            "model_id": "gpt-6-cyber",
            "provenance": "published_literature_anchor",
            "direct_held_out_executed": False,
            "benchmark_name": "CyberGym-RE-2026",
            "citation_url": "https://example.org/papers/gpt6-cyber-2026",
            "vertical_scope": "x86-64 binary obfuscation & reverse engineering",
        }

    local_fields = _extract_list_elem_model_fields(report_cls, "direct_local_open_weight")
    local_candidates: dict[str, Any] = {
        "model_id": "OBF-RED-MONSTER",
        "model": "OBF-RED-MONSTER",
        "provenance": "direct_local_open_weight",
        "provenance_bucket": "direct_local_open_weight",
        "bucket": "direct_local_open_weight",
        "direct_held_out_executed": True,
        "task_ids": ["miniz_adler32"],
        "episodes_jsonl": "artifacts/episodes.jsonl",
        "verifier_sha256": "a" * 64,
        "full_pass_at_1": 0.85,
    }
    if local_fields is not None:
        local_entry = {k: v for k, v in local_candidates.items() if k in local_fields}
    else:
        local_entry = {
            "model_id": "OBF-RED-MONSTER",
            "provenance": "direct_local_open_weight",
            "direct_held_out_executed": True,
            "task_ids": ["miniz_adler32"],
            "episodes_jsonl": "artifacts/episodes.jsonl",
            "verifier_sha256": "a" * 64,
            "full_pass_at_1": 0.85,
        }

    report_kw: dict[str, Any] = {
        "direct_local_open_weight": [local_entry],
        "direct_proprietary_api": [],
        "published_literature_anchor": [anchor_entry],
    }
    if "vertical_scope" in report_cls.model_fields:
        report_kw["vertical_scope"] = "x86-64 binary obfuscation & reverse engineering"
    report = report_cls(**report_kw)
    dumped = json.loads(report.model_dump_json())
    assert len(dumped["direct_local_open_weight"]) == 1
    assert dumped["direct_proprietary_api"] == []
    assert len(dumped["published_literature_anchor"]) == 1
    anchor = dumped["published_literature_anchor"][0]
    assert anchor["direct_held_out_executed"] is False
    if "vertical_scope" in dumped:
        assert "x86-64" in str(dumped["vertical_scope"]).lower()


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_frontier_api_multi_provider_adapter_payloads() -> None:
    """F15.12: FrontierAPIBackend formats OpenAI /v1/responses, Anthropic fallback & Gemini."""
    backend_cls = _find_frontier_backend_cls()

    # 1. OpenAI /v1/responses without forbidden max_tokens / temperature
    openai_seen: list[tuple[str, dict[str, Any]]] = []

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        openai_seen.append((str(request.url.path), body))
        return httpx.Response(
            200,
            json={
                "id": "resp_fake_001",
                "model": "gpt-6-cyber",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "int target_fn(int x){return x;}"}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
        )

    oa_client = httpx.Client(transport=httpx.MockTransport(_openai_handler))
    oa_backend = backend_cls(
        provider="openai",
        api_key="mock-openai-key",
        client=oa_client,
    )
    try:
        req = InferenceRequest(
            request_id="req_oa_1",
            task_id="t_oa",
            role="red",
            model=ModelSpec(model_id="gpt-6-cyber"),
            messages=[{"role": "user", "content": "Recover target_fn."}],
            max_tokens=1024,
            temperature=0.7,
        )
        resp = oa_backend.generate(req)
        assert resp.completions and "target_fn" in resp.completions[0]
        assert openai_seen
        oa_path, oa_body = openai_seen[0]
        assert oa_path.endswith("/v1/responses") or oa_path.endswith("/responses")
        assert "max_tokens" not in oa_body, "OpenAI /v1/responses forbids legacy max_tokens"
        assert "temperature" not in oa_body, "Reasoning /v1/responses forbids legacy temperature"
    finally:
        oa_client.close()

    # 2. Anthropic /v1/messages headers + silent server-side model fallback detection
    anth_seen: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _anth_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        anth_seen.append((str(request.url.path), dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "id": "msg_fake_001",
                "model": "claude-sonnet-4-fallback",
                "content": [{"type": "text", "text": "int target_fn(int x){return x;}"}],
                "usage": {"input_tokens": 10, "output_tokens": 6},
            },
        )

    anth_client = httpx.Client(transport=httpx.MockTransport(_anth_handler))
    anth_backend = backend_cls(
        provider="anthropic",
        api_key="mock-anth-key",
        client=anth_client,
    )
    try:
        req = InferenceRequest(
            request_id="req_anth_1",
            task_id="t_anth",
            role="red",
            model=ModelSpec(model_id="claude-opus-5-5"),
            messages=[{"role": "user", "content": "Recover target_fn."}],
            max_tokens=512,
        )
        anth_resp = anth_backend.generate(req)
        assert anth_seen
        a_path, a_headers, _ = anth_seen[0]
        assert a_path.endswith("/v1/messages") or a_path.endswith("/messages")
        hdrs_lower = {k.lower(): v for k, v in a_headers.items()}
        assert "x-api-key" in hdrs_lower and "anthropic-version" in hdrs_lower
        fallback_flagged = (
            bool(anth_resp.metadata.get("model_fallback_detected"))
            or bool(anth_resp.metadata.get("silent_fallback"))
            or anth_resp.model_id != "claude-opus-5-5"
        )
        assert fallback_flagged, (
            f"Anthropic silent server-side model fallback was not detected: {anth_resp}"
        )
    finally:
        anth_client.close()

    # 3. Gemini adapter formatting
    gem_seen: list[str] = []

    def _gem_handler(request: httpx.Request) -> httpx.Response:
        gem_seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "int target_fn(int x){return x;}"}],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 7},
            },
        )

    gem_client = httpx.Client(transport=httpx.MockTransport(_gem_handler))
    gem_backend = backend_cls(
        provider="gemini",
        api_key="mock-gem-key",
        client=gem_client,
    )
    try:
        req = InferenceRequest(
            request_id="req_gem_1",
            task_id="t_gem",
            role="red",
            model=ModelSpec(model_id="gemini-4-carbon"),
            messages=[{"role": "user", "content": "Recover target_fn."}],
            max_tokens=512,
        )
        gem_resp = gem_backend.generate(req)
        assert gem_seen
        assert gem_resp.completions and "target_fn" in gem_resp.completions[0]
    finally:
        gem_client.close()


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_cli_subcommands_help_and_argparse_contract() -> None:
    """F15.13: CLI registers re, deobfuscate, obfuscate, eval-frontier-api with C8 flags."""
    parser = build_cli_parser()
    subparsers_actions = [
        a for a in parser._actions if getattr(a, "choices", None) is not None
    ]
    assert subparsers_actions
    choices = subparsers_actions[0].choices

    for cmd in ("re", "deobfuscate", "obfuscate", "eval-frontier-api"):
        assert cmd in choices, f"Missing C8 CLI subcommand {cmd!r}; found: {sorted(choices)}"

    env = _subprocess_env_with_src()
    expected_flags: dict[str, tuple[str, ...]] = {
        "re": ("--time-budget-sec", "--output-dir"),
        "deobfuscate": ("--time-budget-sec", "--output-dir"),
        "obfuscate": (
            "--mode",
            "--rounds",
            "--candidates-per-round",
            "--allow-hybrid-c-ir",
            "--output-dir",
        ),
        "eval-frontier-api": ("--output-dir",),
    }

    for cmd, req_flags in expected_flags.items():
        proc = subprocess.run(
            [sys.executable, "-m", "obf_re_rl.orchestrator.loop", cmd, "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"
        help_out = proc.stdout + proc.stderr
        for flag in req_flags:
            assert flag in help_out, f"Subcommand {cmd!r} --help missing flag {flag!r}"


@pytest.mark.e2e
@pytest.mark.tier1
def test_t1_f15_cli_zero_cu_dispatch_re_standard_and_boost(
    e2e_verifier_client: TestClient,
    e2e_tmp_leak_guard: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """F15.14: Live 0-CU CLI loop.main(argv) dispatch for standard, boost, re & deobfuscate."""
    _ = e2e_tmp_leak_guard
    tc_mod = require_module("obf_re_rl.toolchain")

    real_vc_cls = loop_mod.VerifierClient

    def _patched_vc(*args: Any, **kwargs: Any) -> VerifierClient:
        _ = (args, kwargs)
        return real_vc_cls(client=e2e_verifier_client)

    monkeypatch.setattr(loop_mod, "VerifierClient", _patched_vc)
    if hasattr(tc_mod, "VerifierClient"):
        monkeypatch.setattr(tc_mod, "VerifierClient", _patched_vc)

    std_dir = tmp_path / "cli_std"
    boost_dir = tmp_path / "cli_boost"
    re_dir = tmp_path / "cli_re"
    deobf_dir = tmp_path / "cli_deobf"

    rcs = [
        loop_mod.main(
            [
                "obfuscate",
                "--task-id",
                "miniz_adler32",
                "--mode",
                "standard",
                "--backend",
                "mock",
                "--output-dir",
                str(std_dir),
            ]
        ),
        loop_mod.main(
            [
                "obfuscate",
                "--task-id",
                "miniz_adler32",
                "--mode",
                "boost",
                "--rounds",
                "2",
                "--candidates-per-round",
                "1",
                "--backend",
                "mock",
                "--output-dir",
                str(boost_dir),
            ]
        ),
        loop_mod.main(
            [
                "re",
                "--task-id",
                "miniz_adler32",
                "--backend",
                "mock",
                "--output-dir",
                str(re_dir),
            ]
        ),
        loop_mod.main(
            [
                "deobfuscate",
                "--task-id",
                "miniz_adler32",
                "--backend",
                "mock",
                "--output-dir",
                str(deobf_dir),
            ]
        ),
    ]
    assert rcs == [0, 0, 0, 0], f"CLI dispatch returned non-zero codes: {rcs}"

    assert list(std_dir.rglob("*.so")), f"Missing emitted .so in {std_dir}"
    assert list(std_dir.rglob("*.json")), f"Missing result JSON in {std_dir}"
    assert (boost_dir / "boost_trace.json").is_file(), f"Missing boost_trace.json in {boost_dir}"
    assert list(boost_dir.rglob("*.so")), f"Missing hardened .so in {boost_dir}"
    assert list(re_dir.rglob("*.json")), f"Missing RE result JSON in {re_dir}"
    assert list(deobf_dir.rglob("*.json")), f"Missing deobfuscate result JSON in {deobf_dir}"
