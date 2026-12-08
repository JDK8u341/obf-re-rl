"""Local Docker verifier service: FastAPI HTTP API + one-shot CLI.

Run the HTTP service::

    python -m obf_re_rl.verifier.server serve --host 0.0.0.0 --port 8787
    python -m obf_re_rl.verifier.server serve --uds /run/verifier/verifier.sock   # works with --network none

One-shot (air-gapped) jobs, no sockets at all::

    python -m obf_re_rl.verifier.server job --in req.json --out res.json
    # req.json: {"endpoint": "verify_obfuscation", "payload": {<VerifyObfuscationRequest>}}
    # .jsonl input -> one result line per request line ('-' = stdin/stdout)

Other helpers: ``tasks`` (list corpus), ``sample`` (materialise one task), ``health``.
The endpoint set is exactly ``obf_re_rl.protocol.VERIFIER_ENDPOINTS``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
from collections import OrderedDict
from typing import Any

from .. import protocol as P
from ..corpus import perturb as _perturb  # noqa: F401  (registers perturbation passes)
from ..registry import describe_registries
from . import compiler as _compiler  # noqa: F401  (registers toolchains & LLVM passes)
from . import llvm_passes as _llvm_passes  # noqa: F401  (registers OBF_PASS_REGISTRY)
from . import red_tools, scoring
from . import sandbox as _sandbox  # noqa: F401  (registers sandboxes)

VERSION = "0.1.0"
_TASK_CACHE: OrderedDict[str, P.TargetFunctionSpec] = OrderedDict()
_TASK_LOCK = threading.Lock()
_TASK_CACHE_MAX = 256


def _offline() -> bool:
    """True when the container really cannot reach the internet."""
    if os.environ.get("OBF_RE_RL_OFFLINE") == "1":
        return True
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=0.4):
            return False
    except OSError:
        return True


# ---------------------------------------------------------------------------
# Core handlers (transport agnostic: used by HTTP, job mode, tests)
# ---------------------------------------------------------------------------


def handle_health() -> P.HealthResponse:
    from ..corpus import list_projects, task_ids

    tc = scoring.get_verifier().toolchain
    info = tc.version_info()
    sbx = scoring.get_verifier().sandbox
    status: Any = "degraded" if "DEGRADED" in sbx.describe() else "ok"
    return P.HealthResponse(
        status=status, version=VERSION, offline_mode=_offline(), sandbox_mode=sbx.describe(),
        clang_version=info.get("clang", ""), objdump_version=info.get("objdump", ""),
        corpus_projects=list_projects(), tasks_available=len(task_ids()),
        registered_plugins=describe_registries(),
        available_tools=red_tools.available_tools_report(),
    )


def handle_list_tasks() -> P.ListTasksResponse:
    from ..corpus import list_tasks

    ts = list_tasks()
    return P.ListTasksResponse(tasks=ts, total=len(ts))


def handle_sample(req: P.SampleTaskRequest) -> P.SampleTaskResponse:
    from ..corpus import sample_task

    pert = req.perturbation
    key = json.dumps([req.project, req.task_id, pert.model_dump(mode="json") if pert else None,
                      req.include_orig_disassembly, req.fuzz_count, req.fuzz_seed], sort_keys=True)
    with _TASK_LOCK:
        hit = _TASK_CACHE.get(key)
        if hit is not None:
            _TASK_CACHE.move_to_end(key)
    if hit is None:
        hit = sample_task(req.project, req.task_id, pert, fuzz_count=req.fuzz_count, fuzz_seed=req.fuzz_seed,
                          include_orig_disassembly=req.include_orig_disassembly)
        with _TASK_LOCK:
            _TASK_CACHE[key] = hit
            while len(_TASK_CACHE) > _TASK_CACHE_MAX:
                _TASK_CACHE.popitem(last=False)
    return P.SampleTaskResponse(task=hit)


def handle_verify_obfuscation(req: P.VerifyObfuscationRequest) -> P.VerifyObfuscationResponse:
    return scoring.get_verifier().verify_obfuscation(req)


def handle_verify_deobfuscation(req: P.VerifyDeobfuscationRequest) -> P.VerifyDeobfuscationResponse:
    return scoring.get_verifier().verify_deobfuscation(req)


def handle_score_episode(req: P.ScoreEpisodeRequest) -> P.ScoreEpisodeResponse:
    return scoring.get_verifier().score_episode(req)


def handle_red_session_start(req: P.StartRedSessionRequest) -> P.StartRedSessionResponse:
    return red_tools.get_red_sandbox().start_session(req)


def handle_red_session_tool(req: P.RedToolCallRequest) -> P.RedToolCallResponse:
    return red_tools.get_red_sandbox().call_tool(req)


def handle_red_session_submit(req: P.SubmitRedSessionRequest) -> P.VerifyDeobfuscationResponse:
    return red_tools.get_red_sandbox().submit_session(req)


# endpoint-name -> (handler, request model | None)
HANDLERS: dict[str, tuple[Any, Any]] = {
    "health": (handle_health, None),
    "list_tasks": (handle_list_tasks, None),
    "sample_task": (handle_sample, P.SampleTaskRequest),
    "verify_obfuscation": (handle_verify_obfuscation, P.VerifyObfuscationRequest),
    "verify_deobfuscation": (handle_verify_deobfuscation, P.VerifyDeobfuscationRequest),
    "score_episode": (handle_score_episode, P.ScoreEpisodeRequest),
    "red_session_start": (handle_red_session_start, P.StartRedSessionRequest),
    "red_session_tool": (handle_red_session_tool, P.RedToolCallRequest),
    "red_session_submit": (handle_red_session_submit, P.SubmitRedSessionRequest),
}


def dispatch(endpoint: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    """Transport-agnostic entry used by job mode: returns a JSON-able dict."""
    if endpoint not in HANDLERS:
        raise KeyError(f"unknown endpoint {endpoint!r}; expected one of {sorted(HANDLERS)}")
    fn, model = HANDLERS[endpoint]
    out = fn() if model is None else fn(model.model_validate(payload or {}))
    result: dict[str, Any] = out.model_dump(mode="json")
    return result


# ---------------------------------------------------------------------------
# HTTP app
# ---------------------------------------------------------------------------


def create_app():
    from fastapi import Depends, FastAPI, Header, HTTPException

    max_conc = int(os.environ.get("OBF_RE_RL_MAX_CONCURRENCY", str(max(2, (os.cpu_count() or 2)))))
    gate = threading.BoundedSemaphore(max_conc)
    token = os.environ.get("OBF_RE_RL_TOKEN")

    def auth(x_verifier_token: str | None = Header(default=None)) -> None:
        if token and x_verifier_token != token:
            raise HTTPException(status_code=401, detail="bad or missing X-Verifier-Token")

    app = FastAPI(title="obf-re-rl verifier", version=VERSION, dependencies=[Depends(auth)])
    ep = P.VERIFIER_ENDPOINTS

    def guarded(fn, *a):
        with gate:
            try:
                return fn(*a)
            except KeyError as e:
                raise HTTPException(status_code=404, detail=str(e)) from e
            except (ValueError, RuntimeError) as e:
                raise HTTPException(status_code=422, detail=str(e)[:500]) from e

    @app.get(ep["health"], response_model=P.HealthResponse)
    def health():
        return guarded(handle_health)

    @app.get(ep["list_tasks"], response_model=P.ListTasksResponse)
    def list_tasks():
        return guarded(handle_list_tasks)

    @app.post(ep["sample_task"], response_model=P.SampleTaskResponse)
    def sample(req: P.SampleTaskRequest):
        return guarded(handle_sample, req)

    @app.post(ep["verify_obfuscation"], response_model=P.VerifyObfuscationResponse)
    def verify_obf(req: P.VerifyObfuscationRequest):
        return guarded(handle_verify_obfuscation, req)

    @app.post(ep["verify_deobfuscation"], response_model=P.VerifyDeobfuscationResponse)
    def verify_deobf(req: P.VerifyDeobfuscationRequest):
        return guarded(handle_verify_deobfuscation, req)

    @app.post(ep["score_episode"], response_model=P.ScoreEpisodeResponse)
    def score(req: P.ScoreEpisodeRequest):
        return guarded(handle_score_episode, req)

    @app.post(ep["red_session_start"], response_model=P.StartRedSessionResponse)
    def red_session_start(req: P.StartRedSessionRequest):
        return guarded(handle_red_session_start, req)

    @app.post(ep["red_session_tool"], response_model=P.RedToolCallResponse)
    def red_session_tool(req: P.RedToolCallRequest):
        return guarded(handle_red_session_tool, req)

    @app.post(ep["red_session_submit"], response_model=P.VerifyDeobfuscationResponse)
    def red_session_submit(req: P.SubmitRedSessionRequest):
        return guarded(handle_red_session_submit, req)

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_job(args: argparse.Namespace) -> int:
    src = sys.stdin if args.inp == "-" else open(args.inp, encoding="utf-8")  # noqa: SIM115
    text = src.read()
    if src is not sys.stdin:
        src.close()
    jsonl = args.inp.endswith(".jsonl") or (text.lstrip().startswith("{") and "\n{" in text.strip())
    reqs = [json.loads(ln) for ln in text.splitlines() if ln.strip()] if jsonl else [json.loads(text)]
    results = []
    for r in reqs:
        try:
            results.append({"ok": True, "endpoint": r["endpoint"], "result": dispatch(r["endpoint"], r.get("payload"))})
        except Exception as e:  # noqa: BLE001 - job mode must report, never crash the batch
            results.append({"ok": False, "endpoint": r.get("endpoint"), "error": f"{type(e).__name__}: {e}"[:800]})
    out_text = "\n".join(json.dumps(x) for x in results) if jsonl else json.dumps(results[0], indent=2)
    if args.out == "-":
        print(out_text)
    else:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out_text + "\n")
    return 0 if all(x["ok"] for x in results) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="obf-re-verifier", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("serve", help="run the HTTP service (default)")
    sp.add_argument("--host", default=os.environ.get("OBF_RE_RL_HOST", "127.0.0.1"))
    sp.add_argument("--port", type=int, default=int(os.environ.get("OBF_RE_RL_PORT", "8787")))
    sp.add_argument("--uds", default=os.environ.get("OBF_RE_RL_UDS"), help="serve on a unix socket (for --network none)")
    sp.add_argument("--log-level", default="warning")
    jp = sub.add_parser("job", help="one-shot offline job: --in req.json[l] --out res.json[l]")
    jp.add_argument("--in", dest="inp", required=True)
    jp.add_argument("--out", required=True)
    sub.add_parser("tasks", help="print corpus task list as JSON")
    sub.add_parser("health", help="print health JSON")
    mp = sub.add_parser("sample", help="materialise one task as JSON")
    mp.add_argument("--task-id")
    mp.add_argument("--project")
    mp.add_argument("--seed", type=int, default=42)
    mp.add_argument("--profile", default="medium", choices=["none", "light", "medium", "heavy"])
    args = ap.parse_args(argv)

    cmd = args.cmd or "serve"
    if cmd == "serve":
        import uvicorn

        host = getattr(args, "host", os.environ.get("OBF_RE_RL_HOST", "127.0.0.1"))
        port = getattr(args, "port", int(os.environ.get("OBF_RE_RL_PORT", "8787")))
        uds = getattr(args, "uds", os.environ.get("OBF_RE_RL_UDS"))
        level = getattr(args, "log_level", "warning")
        app = create_app()
        if uds:
            if os.path.exists(uds):
                os.unlink(uds)
            uvicorn.run(app, uds=uds, log_level=level)
        else:
            uvicorn.run(app, host=host, port=port, log_level=level)
        return 0
    if cmd == "job":
        return _run_job(args)
    if cmd == "tasks":
        print(handle_list_tasks().model_dump_json(indent=2))
        return 0
    if cmd == "health":
        print(handle_health().model_dump_json(indent=2))
        return 0
    if cmd == "sample":
        req = P.SampleTaskRequest(task_id=args.task_id, project=args.project,
                                  perturbation=P.PerturbationSpec(seed=args.seed, profile=args.profile))
        print(handle_sample(req).model_dump_json(indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
