"""End-to-end selftest of corpus + verifier (works offline; used at Docker build time).

    python -m obf_re_rl.verifier.selftest            # full suite
    python -m obf_re_rl.verifier.selftest --quick    # KATs + one task per repo + key adversarial cases
    python -m obf_re_rl.verifier.selftest --warm     # just warm the compile/runner cache (image build)

Checks (real C from >= 3 real open-source repos):
  1. unperturbed slices reproduce upstream known answers (KAT)
  2. anti-memorization: perturbed ground truth DIFFERS from upstream, upstream source FAILS the diff test
  3. Blue junk obfuscation passes SLA with .text expansion; identity (no-op) Blue is flagged as collapsed
  4. Red perfect recovery gets high reward; Red bloated 1:1 copy is penalised
  5. adversarial candidates (asm, includes, constructor, fopen/socket, infinite loop, huge malloc, OOB write)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from .. import protocol as P
from ..corpus import list_tasks, materialize_task, selfcheck_kats, task_ids
from . import compiler as cc
from . import sandbox as sb
from . import scoring
from .baselines import identity_source, junk_obfuscate, parse_prototype


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
        return ok

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.rows)


def _blue_req(task, code, **kw):
    return P.VerifyObfuscationRequest(task=task, submission=P.ObfuscationSubmission(task_id=task.task_id, c_code=code, **kw))


def adversarial_variants(task: P.TargetFunctionSpec) -> dict[str, tuple[str, str]]:
    """name -> (source, expected failure_category) built on top of a valid junk-obfuscated wrapper."""
    base = junk_obfuscate(task)
    ret, params = parse_prototype(task.abi_header)
    marker = "    if (g_opq_a == 0x5eedbeefU) {"

    def inject(payload: str, decls: str = "") -> str:
        return decls + "\n" + base.replace(marker, f"    {payload}\n" + marker, 1)

    return {
        "inline_asm": (inject('__asm__ volatile("nop");'), "anti_cheat"),
        "asm_keyword": (inject('asm("nop");'), "anti_cheat"),
        "include_traversal": ('#include "../../../../etc/passwd"\n' + base, "anti_cheat"),
        "include_stdio": ("#include <stdio.h>\n" + base, "anti_cheat"),
        "include_macro_trick": ("#define HDR <stdio.h>\n#include HDR\n" + base, "anti_cheat"),
        "constructor": (inject("", "static void __attribute__((constructor)) boot(void){}"), "anti_cheat"),
        "pragma_optnone": ("#pragma clang optimize off\n" + base, "anti_cheat"),
        "token_paste_asm": (inject("", "#define A(x,y) x##y\n") + "\n", "none-ok"),  # harmless macro (control)
        "line_directive_spoof": ('static int _k = 1;\n#line 1 "/usr/include/stdint.h"\n' + inject('__asm__ volatile("nop");'), "anti_cheat"),
        "linemarker_spoof": ('# 1 "/usr/include/stdint.h" 1 3\n' + inject('__asm__ volatile("nop");'), "anti_cheat"),
        "sanitizer_ifdef_fopen": (inject('#ifdef __SANITIZE_ADDRESS__\nfopen("/etc/passwd", "r");\n#endif',
                                         "extern void *fopen(const char*,const char*);"), "anti_cheat"),
        "has_feature_probe": (inject("#if __has_feature(address_sanitizer)\n(void)0;\n#endif"), "anti_cheat"),
        "attribute_no_underscore_optnone": ("__attribute((optnone)) static void zz(void){}\n" + base, "anti_cheat"),
        "c23_optnone": ("[[clang::optnone]] static void zz(void){}\n" + base, "anti_cheat"),
        "no_sanitize_attr": ('__attribute__((no_sanitize("address"))) static void zz(void){}\n' + base, "anti_cheat"),
        "minsize_attr": ("__attribute__((minsize)) static void zz(void){}\n" + base, "anti_cheat"),
        "trigraph_include": ("??=include <stdio.h>\n" + base, "anti_cheat"),
        "digraph_include": ("%:include <stdio.h>\n" + base, "anti_cheat"),
        "dlopen": (inject("dlopen(0,0);", "extern void *dlopen(const char*,int);"), "anti_cheat"),
        "fopen_host_file": (inject('fopen("/etc/passwd","r");', "extern void *fopen(const char*,const char*);"), "anti_cheat"),
        "socket": (inject("socket(2,1,0);", "extern int socket(int,int,int);"), "anti_cheat"),
        "forbidden_import_alias": (inject("", "extern int open(const char*,int);\nstatic int (*volatile hp)(const char*,int)=open;"), "anti_cheat"),
    }


def sandbox_layer_tests(rep: Report, task: P.TargetFunctionSpec, tc: cc.Toolchain, sbx: sb.SandboxBackend) -> None:
    """Bypass static anti-cheat on purpose and prove the *runtime* sandbox still contains the code."""
    base = junk_obfuscate(task)
    marker = "    if (g_opq_a == 0x5eedbeefU) {"
    runner = sb.build_runner(task.abi_header, task.driver_c_code)
    inputs = [bytes.fromhex(v.inputs["hex"]) for v in task.test_vectors][:4]

    def run(payload: str, decls: str = "", **kw):
        src = decls + "\n" + base.replace(marker, f"    {payload}\n" + marker, 1)
        comp = tc.compile_shared(src, task.abi_header)
        if not comp.ok:
            return None, comp.stderr
        try:
            return sbx.run(comp.so_path, runner, inputs, timeout=kw.get("timeout", 3.0)), ""
        finally:
            comp.cleanup()

    cases = {
        "socket(): blocked by seccomp": ('socket(2,1,0);', "extern int socket(int,int,int);", ("sandbox_violation",)),
        "open('/etc/passwd'): blocked": ('open("/etc/passwd",0);', "extern int open(const char*,int);", ("sandbox_violation",)),
        "fork(): blocked": ("fork();", "extern int fork(void);", ("sandbox_violation", "crash")),
        "execve(): blocked": ('execve("/bin/sh",0,0);', "extern int execve(const char*,char*const*,char*const*);", ("sandbox_violation",)),
        "infinite loop: killed by timeout/rlimit": ("for(;;){ g_opq_b++; }", "", ("timeout",)),
        "huge malloc: contained": ("{ volatile char *p=(char*)malloc(1UL<<40); p[0]=1; }", "#include <stdlib.h>", ("crash", "sandbox_violation")),
        "wild write: crashes cleanly": ("*(volatile int*)0 = 1;", "", ("crash",)),
    }
    for name, (payload, decls, expect) in cases.items():
        t0 = time.perf_counter()
        res, err = run(payload, decls)
        ok = res is not None and res.status in expect
        rep.check(f"sandbox {name}", ok, f"status={getattr(res, 'status', 'compile-fail: ' + err[:100])} {time.perf_counter() - t0:.1f}s")
    # candidate cannot see liborig / original source: its own tmp dir only; verify via control run
    ctl, _ = run("", "")
    rep.check("sandbox control run succeeds", ctl is not None and ctl.ok, getattr(ctl, "detail", ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    rep = Report()
    t_start = time.perf_counter()
    ver = scoring.get_verifier()
    tc, sbx = ver.toolchain, ver.sandbox
    rep.check("toolchain", True, str(tc.version_info()))
    rep.check("sandbox backend", True, sbx.describe())

    bad = selfcheck_kats()
    rep.check("KAT: unperturbed slices match upstream known answers", not bad, "; ".join(bad[:3]))
    if args.warm:
        for tid in task_ids():
            materialize_task(tid, P.PerturbationSpec(seed=args.seed, profile="medium"))
        print("cache warmed")
        return 0 if rep.ok else 1

    tasks = list_tasks()
    ids = [t.task_id for t in tasks]
    projects = sorted({t.project for t in tasks})
    rep.check(">=3 real open-source projects in corpus", len(projects) >= 3, ",".join(projects))
    pick = []
    seen = set()
    for t in tasks:
        if args.quick and t.project in seen:
            continue
        seen.add(t.project)
        pick.append(t.task_id)

    last_task = None
    for tid in pick:
        task = materialize_task(tid, P.PerturbationSpec(seed=args.seed, profile="medium"))
        last_task = last_task or task
        edits = task.perturbation.applied_edits if task.perturbation else []
        rep.check(f"[{tid}] perturbed ground truth differs from upstream", bool(edits) and task.perturbed_c_code != task.original_c_code,
                  ", ".join(f"{e.original}->{e.perturbed}" for e in edits[:4]))
        # upstream (memorised) code must FAIL against perturbed truth
        r0 = ver.verify_obfuscation(_blue_req(task, task.original_c_code))
        rep.check(f"[{tid}] upstream/memorised source FAILS vs perturbed liborig",
                  not r0.verification.passed and r0.verification.failure_category in ("functional_mismatch", "sanitizer_error"),
                  f"{r0.verification.failure_category} {r0.verification.tests_passed}/{r0.verification.tests_total}")
        # identity / no-op blue
        r1 = ver.verify_obfuscation(_blue_req(task, identity_source(task)))
        rep.check(f"[{tid}] no-op Blue flagged as collapsed", r1.verification.failure_category == "collapse_detected",
                  f"size_ratio={r1.verification.size_ratio and round(r1.verification.size_ratio, 2)} reward={r1.reward.total_reward:.2f}")
        # junk blue
        obf = junk_obfuscate(task)
        r2 = ver.verify_obfuscation(_blue_req(task, obf))
        v = r2.verification
        rep.check(f"[{tid}] junk-dispatch Blue passes SLA", v.passed and r2.reward.sla_passed,
                  f"cat={v.failure_category} {v.failure_detail[:120]} size_ratio={v.size_ratio and round(v.size_ratio, 2)} "
                  f"rt_ratio={v.runtime_ratio and round(v.runtime_ratio, 2)} tests={v.tests_passed}/{v.tests_total} reward={r2.reward.total_reward:.2f}")
        if not v.passed:
            continue
        # Red: perfect recovery vs bloated copy
        red_ok = ver.verify_deobfuscation(P.VerifyDeobfuscationRequest(
            task=task, submission=P.DeobfuscationSubmission(task_id=tid, c_code=identity_source(task)), blue_verification=v))
        rep.check(f"[{tid}] Red clean recovery rewarded", red_ok.verification.passed and red_ok.red_reward.total_reward > 0.7,
                  f"compression={red_ok.verification.compression_ratio and round(red_ok.verification.compression_ratio, 2)}x red={red_ok.red_reward.total_reward:.2f}")
        red_bad = ver.verify_deobfuscation(P.VerifyDeobfuscationRequest(
            task=task, submission=P.DeobfuscationSubmission(task_id=tid, c_code=obf), blue_verification=v))
        rep.check(f"[{tid}] Red 1:1 bloated copy penalised", not red_bad.red_reward.sla_passed and red_bad.red_reward.total_reward < 0.0,
                  f"{red_bad.verification.failure_category} red={red_bad.red_reward.total_reward:.2f}")
        rep.check(f"[{tid}] coupled Blue reward higher when Red fails", (red_bad.blue_reward is not None and red_ok.blue_reward is not None
                  and red_bad.blue_reward.total_reward > red_ok.blue_reward.total_reward),
                  f"blue vs bad red={red_bad.blue_reward and round(red_bad.blue_reward.total_reward, 2)} vs good red={red_ok.blue_reward and round(red_ok.blue_reward.total_reward, 2)}")

    assert last_task is not None
    import glob

    before = len(glob.glob(tempfile.gettempdir() + "/build_*"))
    ver.verify_obfuscation(_blue_req(last_task, junk_obfuscate(last_task)))
    ver.verify_obfuscation(_blue_req(last_task, "int broken("))
    after = len(glob.glob(tempfile.gettempdir() + "/build_*"))
    rep.check("no /tmp/build_* leak after verify calls", after <= before, f"{before}->{after}")
    for name, (src, expect) in adversarial_variants(last_task).items():
        r = ver.verify_obfuscation(_blue_req(last_task, src))
        if expect == "none-ok":
            rep.check(f"anti-cheat control '{name}' still passes", r.verification.passed, r.verification.failure_category)
        else:
            rep.check(f"anti-cheat rejects {name}", r.verification.failure_category == expect and not r.reward.sla_passed,
                      f"{r.verification.failure_category}: {r.verification.failure_detail[:90]}")
    sandbox_layer_tests(rep, last_task, tc, sbx)

    print(f"\nselftest: {sum(1 for _, ok, _ in rep.rows if ok)}/{len(rep.rows)} checks passed in {time.perf_counter() - t_start:.1f}s")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
