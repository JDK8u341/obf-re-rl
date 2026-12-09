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
import inspect
import json
import os
import random
import socket
import sys
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from .. import protocol as P
from ..corpus import perturb as _perturb  # noqa: F401  (registers perturbation passes)
from ..registry import describe_registries
from . import compiler as _compiler  # noqa: F401  (registers toolchains & LLVM passes)
from . import llvm_passes as _llvm_passes  # noqa: F401  (registers OBF_PASS_REGISTRY)
from . import red_tools, scoring
from . import sandbox as _sandbox  # noqa: F401  (registers sandboxes)

VERSION = "0.1.0"
HELD_OUT_ENV_VAR = "OBF_RE_RL_ALLOW_HELD_OUT"
HELD_OUT_SPLIT: P.CorpusSplit = "final_held_out"
VALID_CORPUS_SPLITS: frozenset[str] = frozenset({"train", "val", "final_held_out"})

_TASK_CACHE: OrderedDict[str, P.TargetFunctionSpec] = OrderedDict()
_TASK_LOCK = threading.Lock()
_TASK_CACHE_MAX = 256


def _held_out_allowed() -> bool:
    return os.environ.get(HELD_OUT_ENV_VAR) == "1"


def _validate_split_value(split: Any, *, field_name: str = "split") -> P.CorpusSplit | None:
    if split is None:
        return None
    if not isinstance(split, str) or split not in VALID_CORPUS_SPLITS:
        raise ValueError(
            f"invalid {field_name} {split!r}; expected one of {sorted(VALID_CORPUS_SPLITS)}"
        )
    return split  # type: ignore[return-value]


def _normalize_exclude_splits(exclude_splits: Any) -> tuple[P.CorpusSplit, ...]:
    if exclude_splits is None:
        return ()
    if isinstance(exclude_splits, (str, bytes)) or not isinstance(exclude_splits, Sequence):
        raise ValueError("exclude_splits must be a sequence of split names")
    out: list[P.CorpusSplit] = []
    for item in exclude_splits:
        if item is None:
            raise ValueError("exclude_splits entries cannot be None")
        s = _validate_split_value(item, field_name="exclude_splits")
        if s is not None:
            out.append(s)
    return tuple(sorted(set(out)))


def _check_held_out_access(split: str | None) -> None:
    if split == HELD_OUT_SPLIT and not _held_out_allowed():
        raise PermissionError(
            f"Access to split={HELD_OUT_SPLIT!r} is locked; "
            f"set {HELD_OUT_ENV_VAR}=1 only for final blind evaluation."
        )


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


def handle_list_tasks(
    split: P.CorpusSplit | None = None,
    exclude_splits: Sequence[P.CorpusSplit] | None = None,
    tag: str | None = None,
) -> P.ListTasksResponse:
    from ..corpus import list_tasks as corpus_list_tasks

    split_val = _validate_split_value(split, field_name="split")
    excl = _normalize_exclude_splits(exclude_splits)
    if tag is not None and not isinstance(tag, str):
        raise ValueError(f"tag must be a string or None, got {type(tag).__name__}")
    _check_held_out_access(split_val)

    allow_held_out = _held_out_allowed()
    sig = inspect.signature(corpus_list_tasks)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if split_val is not None and (has_varkw or "split" in params):
        kwargs["split"] = split_val
    if excl and (has_varkw or "exclude_splits" in params):
        kwargs["exclude_splits"] = list(excl)
    if tag is not None and (has_varkw or "tag" in params):
        kwargs["tag"] = tag
    if "allow_held_out" in params:
        kwargs["allow_held_out"] = allow_held_out

    ts = list(corpus_list_tasks(**kwargs))
    excl_set = set(excl)
    filtered: list[P.TaskSummary] = []
    for t in ts:
        t_split = getattr(t, "split", "train")
        # Never expose final_held_out unless explicitly requested AND unlocked
        if t_split == HELD_OUT_SPLIT and not (split_val == HELD_OUT_SPLIT and allow_held_out):
            continue
        if split_val is not None and t_split != split_val:
            continue
        if t_split in excl_set:
            continue
        if tag is not None and tag not in (getattr(t, "tags", None) or ()):
            continue
        filtered.append(t)
    return P.ListTasksResponse(tasks=filtered, total=len(filtered))


def handle_sample(req: P.SampleTaskRequest) -> P.SampleTaskResponse:
    from ..corpus import sample_task as corpus_sample_task

    split_val = _validate_split_value(req.split, field_name="split")
    excl = _normalize_exclude_splits(req.exclude_splits)
    if req.tag is not None and not isinstance(req.tag, str):
        raise ValueError(f"tag must be a string or None, got {type(req.tag).__name__}")
    _check_held_out_access(split_val)

    allow_held_out = _held_out_allowed()
    pert = req.perturbation
    key = json.dumps(
        [
            req.project,
            req.task_id,
            split_val,
            list(excl),
            req.tag,
            allow_held_out,
            pert.model_dump(mode="json") if pert else None,
            req.include_orig_disassembly,
            req.fuzz_count,
            req.fuzz_seed,
        ],
        sort_keys=True,
    )
    with _TASK_LOCK:
        hit = _TASK_CACHE.get(key)
        if hit is not None:
            _TASK_CACHE.move_to_end(key)

    if hit is None:
        sig = inspect.signature(corpus_sample_task)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        supports_split = has_varkw or "split" in params
        supports_exclude = has_varkw or "exclude_splits" in params
        supports_tag = has_varkw or "tag" in params

        needs_fallback_pool = (
            req.task_id is None
            and (
                (split_val is not None and not supports_split)
                or (bool(excl) and not supports_exclude)
                or (req.tag is not None and not supports_tag)
            )
        )
        chosen_id = req.task_id
        if needs_fallback_pool:
            pool_tasks = handle_list_tasks(split=split_val, exclude_splits=excl, tag=req.tag).tasks
            if req.project is not None:
                pool_tasks = [t for t in pool_tasks if t.project == req.project]
            if not pool_tasks:
                raise KeyError(
                    f"no tasks match project={req.project!r} split={split_val!r} "
                    f"exclude_splits={list(excl)!r} tag={req.tag!r}"
                )
            seed = pert.seed if pert else 42
            chosen_id = random.Random(seed).choice([t.task_id for t in pool_tasks])

        call_kwargs: dict[str, Any] = {
            "fuzz_count": req.fuzz_count,
            "fuzz_seed": req.fuzz_seed,
            "include_orig_disassembly": req.include_orig_disassembly,
        }
        if split_val is not None and supports_split:
            call_kwargs["split"] = split_val
        if excl and supports_exclude:
            call_kwargs["exclude_splits"] = list(excl)
        if req.tag is not None and supports_tag:
            call_kwargs["tag"] = req.tag
        if "allow_held_out" in params:
            call_kwargs["allow_held_out"] = allow_held_out

        hit = corpus_sample_task(req.project, chosen_id, pert, **call_kwargs)

        # Defense-in-depth lockout & filter enforcement BEFORE caching!
        hit_split = getattr(hit, "split", "train")
        if hit_split == HELD_OUT_SPLIT and not allow_held_out:
            raise PermissionError(
                f"Task {hit.task_id!r} belongs to locked split={HELD_OUT_SPLIT!r}; "
                f"set {HELD_OUT_ENV_VAR}=1 only for final blind evaluation."
            )
        if req.task_id is None and split_val != HELD_OUT_SPLIT and hit_split == HELD_OUT_SPLIT:
            raise PermissionError(
                f"Refusing to return locked split={HELD_OUT_SPLIT!r} task {hit.task_id!r} "
                "without explicit split='final_held_out'."
            )
        if split_val is not None and hit_split != split_val:
            raise KeyError(f"task {hit.task_id!r} has split={hit_split!r}, requested split={split_val!r}")
        if hit_split in set(excl):
            raise KeyError(f"task {hit.task_id!r} belongs to excluded split={hit_split!r}")
        if req.tag is not None and req.tag not in (getattr(hit, "tags", None) or ()):
            raise KeyError(f"task {hit.task_id!r} does not carry tag={req.tag!r}")

        with _TASK_LOCK:
            _TASK_CACHE[key] = hit
            while len(_TASK_CACHE) > _TASK_CACHE_MAX:
                _TASK_CACHE.popitem(last=False)
    else:
        # Defense-in-depth on cache hit as well
        if getattr(hit, "split", "train") == HELD_OUT_SPLIT and not allow_held_out:
            raise PermissionError(
                f"Task {hit.task_id!r} belongs to locked split={HELD_OUT_SPLIT!r}; "
                f"set {HELD_OUT_ENV_VAR}=1 only for final blind evaluation."
            )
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
    if endpoint == "list_tasks":
        if payload is None:
            out = handle_list_tasks()
        else:
            if not isinstance(payload, dict):
                raise ValueError(f"list_tasks payload must be a dict or None, got {type(payload).__name__}")
            unknown = set(payload) - {"split", "exclude_splits", "tag"}
            if unknown:
                raise ValueError(f"unexpected keys for list_tasks: {sorted(unknown)}")
            out = handle_list_tasks(
                split=payload.get("split"),
                exclude_splits=payload.get("exclude_splits"),
                tag=payload.get("tag"),
            )
    else:
        out = fn() if model is None else fn(model.model_validate(payload or {}))
    result: dict[str, Any] = out.model_dump(mode="json")
    return result


# ---------------------------------------------------------------------------
# HTTP app
# ---------------------------------------------------------------------------


def create_app():
    from fastapi import Depends, FastAPI, Header, HTTPException, Query

    max_conc = int(os.environ.get("OBF_RE_RL_MAX_CONCURRENCY", str(max(2, (os.cpu_count() or 2)))))
    gate = threading.BoundedSemaphore(max_conc)
    token = os.environ.get("OBF_RE_RL_TOKEN")

    def auth(x_verifier_token: str | None = Header(default=None)) -> None:
        if token and x_verifier_token != token:
            raise HTTPException(status_code=401, detail="bad or missing X-Verifier-Token")

    app = FastAPI(title="obf-re-rl verifier", version=VERSION, dependencies=[Depends(auth)])
    ep = P.VERIFIER_ENDPOINTS

    def guarded(fn, *a, **kw):
        with gate:
            try:
                return fn(*a, **kw)
            except PermissionError as e:
                raise HTTPException(status_code=403, detail=str(e)[:500]) from e
            except KeyError as e:
                raise HTTPException(status_code=404, detail=str(e)) from e
            except (ValueError, RuntimeError) as e:
                raise HTTPException(status_code=422, detail=str(e)[:500]) from e

    @app.get(ep["health"], response_model=P.HealthResponse)
    def health():
        return guarded(handle_health)

    @app.get(ep["list_tasks"], response_model=P.ListTasksResponse)
    def list_tasks(
        split: P.CorpusSplit | None = None,
        exclude_splits: list[P.CorpusSplit] | None = Query(default=None),  # noqa: B008
        tag: str | None = None,
    ):
        return guarded(handle_list_tasks, split=split, exclude_splits=exclude_splits, tag=tag)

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
    tp = sub.add_parser("tasks", help="print corpus task list as JSON")
    tp.add_argument("--split", choices=sorted(VALID_CORPUS_SPLITS))
    tp.add_argument("--exclude-split", dest="exclude_splits", action="append", choices=sorted(VALID_CORPUS_SPLITS))
    tp.add_argument("--tag")
    sub.add_parser("health", help="print health JSON")
    mp = sub.add_parser("sample", help="materialise one task as JSON")
    mp.add_argument("--task-id")
    mp.add_argument("--project")
    mp.add_argument("--split", choices=sorted(VALID_CORPUS_SPLITS))
    mp.add_argument("--exclude-split", dest="exclude_splits", action="append", choices=sorted(VALID_CORPUS_SPLITS))
    mp.add_argument("--tag")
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
        print(
            handle_list_tasks(
                split=args.split,
                exclude_splits=args.exclude_splits,
                tag=args.tag,
            ).model_dump_json(indent=2)
        )
        return 0
    if cmd == "health":
        print(handle_health().model_dump_json(indent=2))
        return 0
    if cmd == "sample":
        req = P.SampleTaskRequest(
            task_id=args.task_id,
            project=args.project,
            split=args.split,
            exclude_splits=args.exclude_splits or [],
            tag=args.tag,
            perturbation=P.PerturbationSpec(seed=args.seed, profile=args.profile),
        )
        print(handle_sample(req).model_dump_json(indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
