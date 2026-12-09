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
import glob
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import protocol as P
from ..corpus import list_tasks, materialize_task, selfcheck_kats, task_ids
from . import cfg_profiler, llvm_passes, red_tools, scoring, server
from . import compiler as cc
from . import diff_harness as dh
from . import sandbox as sb
from .baselines import identity_source, junk_obfuscate

_BAD_IND_BR_DYN_TAGS = frozenset(
    {"RELA", "TEXTREL", "INIT", "FINI", "INIT_ARRAY", "FINI_ARRAY", "PREINIT_ARRAY"}
)
_DYN_TAG_RE = re.compile(r"\(([A-Z0-9_]+)\)")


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


def _readelf_bad_dyn_tags(so_path: Path) -> list[str]:
    proc = subprocess.run(["readelf", "-dW", str(so_path)], capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        return [f"readelf-rc={proc.returncode}"]
    found: set[str] = set()
    for line in proc.stdout.splitlines():
        m = _DYN_TAG_RE.search(line)
        if m and m.group(1) in _BAD_IND_BR_DYN_TAGS:
            found.add(m.group(1))
    return sorted(found)


def _readelf_reloc_count(so_path: Path) -> int:
    proc = subprocess.run(["readelf", "-rW", str(so_path)], capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        return -1
    return sum(1 for line in proc.stdout.splitlines() if "R_X86_64_" in line)


def _r2_analyze_target_fn(r2_bin: str, so_path: Path) -> tuple[int, int] | None:
    """Analyze sym.target_fn via radare2 sandboxed on relative path; return (blocks, size)."""
    proc = subprocess.run(
        [
            r2_bin,
            "-q",
            "-2",
            "-e",
            "cfg.sandbox=true",
            "-e",
            "bin.relocs=false",
            "-c",
            "s sym.target_fn; af; agj",
            so_path.name,
        ],
        cwd=so_path.parent,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None
    fn = data[0]
    blocks = len(fn.get("blocks") or [])
    size = int(fn.get("size") or 0)
    return blocks, size


def adversarial_variants(task: P.TargetFunctionSpec) -> dict[str, tuple[str, str]]:
    """name -> (source, expected failure_category) built on top of a valid junk-obfuscated wrapper."""
    base = junk_obfuscate(task)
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
    assert task.driver_c_code is not None
    runner = sb.build_runner(task.abi_header, task.driver_c_code)
    inputs = [bytes.fromhex(v.inputs["hex"]) for v in task.test_vectors][:4]

    def run(payload: str, decls: str = "", **kw):
        src = decls + "\n" + base.replace(marker, f"    {payload}\n" + marker, 1)
        comp = tc.compile_shared(src, task.abi_header)
        if not comp.ok or comp.so_path is None:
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


def llvm_pass_tests(rep: Report, task: P.TargetFunctionSpec, ver: scoring.Verifier) -> P.VerificationResult | None:
    """Verify all 9 Blue Level-2 LLVM-18 v0.4 passes + combo + s4_9pass + s3_dual_stage + regions."""
    plugin = llvm_passes.find_pass_plugin(auto_build=True)
    rep.check("LLVM-18 pass plugin available", plugin is not None and plugin.is_file(), str(plugin))
    if plugin is None:
        return None

    pipelines: list[tuple[str, P.PassPipelineSpec]] = [
        ("mba_sub", P.PassPipelineSpec(passes=[P.ObfPassStep(name="mba_sub", params={"prob": 0.8, "depth": 1})], seed=7)),
        (
            "const_enc",
            P.PassPipelineSpec(
                passes=[P.ObfPassStep(name="const_enc", params={"prob": 0.9, "steps": 2, "mode": "affine", "arg_mix": 1})],
                seed=7,
            ),
        ),
        ("bcf", P.PassPipelineSpec(passes=[P.ObfPassStep(name="bcf", params={"prob": 0.4, "junk": 6})], seed=7)),
        ("cff", P.PassPipelineSpec(passes=[P.ObfPassStep(name="cff", params={"prob": 1.0, "mba_state": 1})], seed=7)),
        ("ind_br", P.PassPipelineSpec(passes=[P.ObfPassStep(name="ind_br", params={"prob": 1.0, "key_per_edge": 1})], seed=7)),
        ("bb_split", P.PassPipelineSpec(passes=[P.ObfPassStep(name="bb_split", params={"prob": 0.8, "max_splits": 3})], seed=7)),
        (
            "inst_sub[poly_mba]",
            P.PassPipelineSpec(
                passes=[P.ObfPassStep(name="inst_sub", params={"prob": 0.4, "mode": "poly_mba", "max": 12})],
                seed=7,
            ),
        ),
        (
            "opaque_loop",
            P.PassPipelineSpec(
                passes=[P.ObfPassStep(name="opaque_loop", params={"prob": 0.8, "rounds": 2, "max_loops": 4})],
                seed=7,
            ),
        ),
        (
            "stack_alias",
            P.PassPipelineSpec(
                passes=[
                    P.ObfPassStep(
                        name="stack_alias",
                        params={"prob": 0.4, "slots": 8, "decoy_reads": 2, "max_sites": 16},
                    )
                ],
                seed=7,
            ),
        ),
        (
            "combo",
            P.PassPipelineSpec(
                passes=[
                    P.ObfPassStep(name="mba_sub", params={"prob": 0.5, "depth": 1}),
                    P.ObfPassStep(name="const_enc", params={"prob": 0.5, "steps": 2}),
                    P.ObfPassStep(name="bcf", params={"prob": 0.3, "junk": 4}),
                    P.ObfPassStep(name="cff", params={"prob": 1.0, "mba_state": 1}),
                ],
                seed=7,
            ),
        ),
        ("s4_9pass_anti_frontier", llvm_passes.BUILTIN_PIPELINES["s4_9pass_anti_frontier"]),
        ("s3_dual_stage", llvm_passes.BUILTIN_PIPELINES["s3_dual_stage"]),
        (
            "region[non_loop]",
            P.PassPipelineSpec(
                passes=[
                    P.ObfPassStep(name="bcf", region="non_loop", params={"prob": 0.5, "junk": 6}),
                    P.ObfPassStep(name="opaque_loop", region="non_loop", params={"prob": 0.8, "rounds": 2, "max_loops": 4}),
                ],
                seed=7,
            ),
        ),
        (
            "region[loops_only]",
            P.PassPipelineSpec(
                passes=[
                    P.ObfPassStep(name="mba_sub", region="loops_only", params={"prob": 0.9, "depth": 1}),
                    P.ObfPassStep(
                        name="const_enc",
                        region="loops_only",
                        params={"prob": 0.9, "steps": 2, "mode": "affine", "arg_mix": 1},
                    ),
                ],
                seed=7,
            ),
        ),
    ]
    combo_ver: P.VerificationResult | None = None
    for pname, spec in pipelines:
        req = P.VerifyObfuscationRequest(
            task=task,
            submission=P.ObfuscationSubmission(
                task_id=task.task_id,
                c_code="",
                pass_pipeline=spec,
                toolchain="x86_64_clang18_obfpass",
            ),
            enable_sanitizers=True,
        )
        out = ver.verify_obfuscation(req)
        v = out.verification
        size_r = v.size_ratio or 0.0
        rt_ok = v.runtime_ratio is not None and 0.0 < v.runtime_ratio <= 10.0
        rep.check(
            f"LLVM-18 pass [{pname}] passes SLA + ASan/UBSan",
            v.passed and v.sanitizer_passed and out.reward.sla_passed and 1.25 <= size_r <= 8.0 and rt_ok,
            f"cat={v.failure_category} san={v.sanitizer_passed} size={v.size_ratio and round(v.size_ratio, 2)}x "
            f"rt={v.runtime_ratio and round(v.runtime_ratio, 2)}x reward={out.reward.total_reward:.2f}",
        )
        if pname == "combo" and v.passed:
            combo_ver = v
    return combo_ver


def tsan_concurrency_tests(
    rep: Report,
    task: P.TargetFunctionSpec,
    tc: cc.Toolchain,
    sbx: sb.SandboxBackend,
) -> None:
    """Verify P0-2 zero .obf.sink symbol, multi-threaded TSan equivalence, and deliberate race rc=88."""
    assert task.driver_c_code is not None
    obf_tc = cc.get_toolchain("x86_64_clang18_obfpass")
    vis_cases = dh.visible_cases(task)
    vis_inputs = [c.data for c in vis_cases]
    orig_outputs = dh.run_orig(task, vis_cases, tc, sbx)
    tsan_runner = sb.build_runner(task.abi_header, task.driver_c_code, sanitizer="tsan")

    # 1. Non-vacuous nm -a on unstripped TSan .so for bcf: .obf.keys present AND .obf.sink absent
    bcf_spec = P.PassPipelineSpec(passes=[P.ObfPassStep(name="bcf", params={"prob": 1.0, "junk": 6})], seed=7)
    bcf_comp = obf_tc.compile_shared(task.ground_truth_c_code, task.abi_header, sanitizer="tsan", pass_pipeline=bcf_spec)
    try:
        nm_bcf = (
            subprocess.run(["nm", "-a", str(bcf_comp.so_path)], capture_output=True, text=True, timeout=15, check=False)
            if (bcf_comp.ok and bcf_comp.so_path is not None)
            else None
        )
        bcf_out = nm_bcf.stdout if nm_bcf is not None else ""
        rep.check(
            "TSan P0-2 nm -a [bcf] unstripped has .obf.keys and 0 .obf.sink",
            bcf_comp.ok
            and nm_bcf is not None
            and nm_bcf.returncode == 0
            and ".obf.keys" in bcf_out
            and ".obf.sink" not in bcf_out,
            f"ok={bcf_comp.ok} keys={'.obf.keys' in bcf_out} sink={'.obf.sink' in bcf_out}",
        )
    finally:
        bcf_comp.cleanup()

    # 2. Non-vacuous nm -a + multi-threaded TSan (>= 200 concurrent calls) on s4_9pass_anti_frontier
    s4_spec = llvm_passes.BUILTIN_PIPELINES["s4_9pass_anti_frontier"]
    s4_comp = obf_tc.compile_shared(task.ground_truth_c_code, task.abi_header, sanitizer="tsan", pass_pipeline=s4_spec)
    try:
        nm_s4 = (
            subprocess.run(["nm", "-a", str(s4_comp.so_path)], capture_output=True, text=True, timeout=15, check=False)
            if (s4_comp.ok and s4_comp.so_path is not None)
            else None
        )
        s4_out = nm_s4.stdout if nm_s4 is not None else ""
        rep.check(
            "TSan P0-2 nm -a [s4_9pass_anti_frontier] unstripped has .obf.keys and 0 .obf.sink",
            s4_comp.ok
            and nm_s4 is not None
            and nm_s4.returncode == 0
            and ".obf.keys" in s4_out
            and ".obf.sink" not in s4_out,
            f"ok={s4_comp.ok} keys={'.obf.keys' in s4_out} sink={'.obf.sink' in s4_out}",
        )

        threads = 4
        reps = max(2, math.ceil(200 / max(1, threads * len(vis_inputs))))
        total_calls = threads * reps * len(vis_inputs)
        if s4_comp.ok and s4_comp.so_path is not None:
            res = sbx.run(
                s4_comp.so_path,
                tsan_runner,
                vis_inputs,
                timeout=20.0,
                sanitize=True,
                tsan=True,
                threads=threads,
                reps=reps,
                mem_mb=4096,
            )
            rep.check(
                f"TSan multi-threaded [s4_9pass_anti_frontier] ({threads} threads x {reps} reps = {total_calls} calls)",
                res.ok and res.outputs == orig_outputs and total_calls >= 200,
                f"status={res.status} rc={res.returncode} calls={total_calls} match={res.outputs == orig_outputs}",
            )
        else:
            rep.check("TSan multi-threaded [s4_9pass_anti_frontier]", False, s4_comp.stderr[:120])
    finally:
        s4_comp.cleanup()

    # 3. Mandatory negative control: deliberate global data race MUST trigger TSan rc=88
    racy_src = "static volatile unsigned long g_selftest_race_cnt = 0;\n" + re.sub(
        r"(target_fn\s*\([^)]*\)\s*\{)",
        r"\1\n    g_selftest_race_cnt = g_selftest_race_cnt + 1UL;",
        task.ground_truth_c_code,
        count=1,
    )
    racy_comp = tc.compile_shared(racy_src, task.abi_header, sanitizer="tsan")
    try:
        if racy_comp.ok and racy_comp.so_path is not None:
            racy_res = sbx.run(
                racy_comp.so_path,
                tsan_runner,
                vis_inputs,
                timeout=15.0,
                sanitize=True,
                tsan=True,
                threads=4,
                reps=4,
                mem_mb=4096,
            )
            summary = sb.sanitizer_summary(racy_res.stderr)
            rep.check(
                "TSan negative control catches deliberate global data race (rc=88)",
                (not racy_res.ok) and racy_res.returncode == 88 and "ThreadSanitizer" in summary,
                f"status={racy_res.status} rc={racy_res.returncode} summary={summary.splitlines()[0][:90] if summary else ''}",
            )
        else:
            rep.check("TSan negative control catches deliberate global data race (rc=88)", False, racy_comp.stderr[:120])
    finally:
        racy_comp.cleanup()


def ind_br_blinding_tests(rep: Report, task: P.TargetFunctionSpec, tc: cc.Toolchain) -> None:
    """Verify cff(mba_state=1)+ind_br(key_per_edge=1) ELF hygiene (0 RELA/TEXTREL/INIT) and radare2 CFG blinding."""
    obf_tc = cc.get_toolchain("x86_64_clang18_obfpass")
    spec = P.PassPipelineSpec(
        passes=[
            P.ObfPassStep(name="cff", params={"prob": 1.0, "mba_state": 1}),
            P.ObfPassStep(name="ind_br", params={"prob": 1.0, "key_per_edge": 1}),
        ],
        seed=7,
    )
    orig_so = dh.orig_shared_object(task, tc)
    base_relocs = _readelf_reloc_count(orig_so)
    comp = obf_tc.compile_shared(task.ground_truth_c_code, task.abi_header, pass_pipeline=spec)
    try:
        bad_tags = _readelf_bad_dyn_tags(comp.so_path) if (comp.ok and comp.so_path is not None) else ["compile-fail"]
        obf_relocs = _readelf_reloc_count(comp.so_path) if (comp.ok and comp.so_path is not None) else -1
        rep.check(
            "ind_br + cff(mba_state=1) ELF hygiene (0 forbidden/RELA tags, 0 added relocs)",
            comp.ok
            and not comp.dynamic_tags
            and not bad_tags
            and base_relocs >= 0
            and obf_relocs >= 0
            and obf_relocs <= base_relocs,
            f"dyn_tags={comp.dynamic_tags} bad_readelf={bad_tags} relocs={base_relocs}->{obf_relocs}",
        )

        r2_bin = shutil.which("radare2") or shutil.which("r2")
        if r2_bin and comp.ok and comp.so_path is not None:
            base_r2 = _r2_analyze_target_fn(r2_bin, orig_so)
            obf_r2 = _r2_analyze_target_fn(r2_bin, comp.so_path)
            obf_text = tc.text_size(comp.so_path)
            ok = (
                base_r2 is not None
                and obf_r2 is not None
                and obf_text > 0
                and base_r2[0] >= 10
                and obf_r2[0] <= 4
                and obf_r2[0] < base_r2[0]
                and obf_r2[1] < 0.5 * obf_text
            )
            rep.check(
                "ind_br + cff(mba_state=1) blinds radare2 CFG recovery",
                ok,
                f"base={base_r2} obf={obf_r2} obf_text={obf_text}B",
            )
    finally:
        comp.cleanup()


def cfg_profiler_tests(rep: Report, task: P.TargetFunctionSpec, tc: cc.Toolchain) -> None:
    """Verify 0-CU LLVM-18 IR/CFG profiler, XML serializer, and zero /tmp/ir_* leaks."""
    before_ir = set(glob.glob(tempfile.gettempdir() + "/ir_*"))
    prof = cfg_profiler.profile_function(task, tc)
    xml_text = cfg_profiler.format_cfg_profile_xml(prof)
    after_ir = set(glob.glob(tempfile.gettempdir() + "/ir_*"))

    missing = [k for k in cfg_profiler.CANONICAL_PROFILE_KEYS if k not in prof]
    xml_ok = False
    try:
        root = ET.fromstring(xml_text)
        xml_ok = root.tag == "cfg_profile" and len(root.attrib) == 0 and len(list(root)) >= len(cfg_profiler.CANONICAL_PROFILE_KEYS)
    except ET.ParseError:
        xml_ok = False

    rep.check(
        "0-CU cfg_profiler emits all 33 keys, valid XML, and 0 /tmp/ir_* leaks",
        (not missing)
        and prof.get("bb_count", 0) > 0
        and prof.get("edge_count", 0) > 0
        and prof.get("ir_inst_count", 0) > 0
        and prof.get("loop_count", 0) >= 1
        and prof.get("orig_text_bytes", 0) > 0
        and xml_ok
        and after_ir <= before_ir,
        f"missing={len(missing)} bb={prof.get('bb_count')} loops={prof.get('loop_count')} "
        f"insts={prof.get('ir_inst_count')} text={prof.get('orig_text_bytes')}B xml={xml_ok} leaks={len(after_ir - before_ir)}",
    )


def server_lockout_tests(rep: Report) -> None:
    """Verify final_held_out physical lockout on server handlers unless OBF_RE_RL_ALLOW_HELD_OUT=1."""
    prev = os.environ.get(server.HELD_OUT_ENV_VAR)
    try:
        with server._TASK_LOCK:
            server._TASK_CACHE.clear()

        for label, val in (("unset", None), ("0", "0")):
            if val is None:
                os.environ.pop(server.HELD_OUT_ENV_VAR, None)
            else:
                os.environ[server.HELD_OUT_ENV_VAR] = val

            list_blocked = False
            try:
                server.handle_list_tasks(split="final_held_out")
            except PermissionError:
                list_blocked = True

            sample_blocked = False
            try:
                server.handle_sample(P.SampleTaskRequest(split="final_held_out"))
            except PermissionError:
                sample_blocked = True

            rep.check(
                f"server final_held_out lockout blocks list+sample (env={label})",
                list_blocked and sample_blocked,
                f"list_blocked={list_blocked} sample_blocked={sample_blocked}",
            )

        os.environ.pop(server.HELD_OUT_ENV_VAR, None)
        train_resp = server.handle_list_tasks(split="train")
        rep.check(
            "server split='train' lists >=5 real corpus tasks",
            train_resp.total >= 5,
            f"total={train_resp.total}",
        )
    finally:
        if prev is None:
            os.environ.pop(server.HELD_OUT_ENV_VAR, None)
        else:
            os.environ[server.HELD_OUT_ENV_VAR] = prev
        with server._TASK_LOCK:
            server._TASK_CACHE.clear()


def red_tool_sandbox_tests(
    rep: Report,
    task: P.TargetFunctionSpec,
    ver: scoring.Verifier,
    blue_ver: P.VerificationResult | None,
) -> None:
    """Verify Red offline RE tool sandbox functional flow + adversarial escape resistance."""
    rsbx = red_tools.get_red_sandbox()
    before_dirs = set(glob.glob(tempfile.gettempdir() + "/red_sess_*"))

    combo_pipe = P.PassPipelineSpec(
        passes=[
            P.ObfPassStep(name="mba_sub", params={"prob": 0.5, "depth": 1}),
            P.ObfPassStep(name="bcf", params={"prob": 0.3, "junk": 4}),
        ],
        seed=7,
    )
    start_res = rsbx.start_session(
        P.StartRedSessionRequest(
            task=task,
            pass_pipeline=combo_pipe,
            blue_verification=blue_ver,
            max_steps=20,
            probe_budget=2,
            tool_timeout_sec=10.0,
        )
    )
    sid = start_res.session_id
    rep.check(
        "red session start provisions stripped libobf.so + abi.h",
        bool(sid) and set(start_res.available_tools) >= {"inspect_binary", "run_python_analysis", "probe_emulate", "compile_and_check_c", "submit_final_c"},
        f"session={sid} text={start_res.obfuscated_metrics and start_res.obfuscated_metrics.text_bytes}B",
    )

    # 1. inspect_binary (disasm, cfg, sections, decompile)
    for mode in ("disasm", "cfg", "sections", "decompile"):
        r = rsbx.call_tool(P.RedToolCallRequest(session_id=sid, tool_name="inspect_binary", arguments={"mode": mode}))
        rep.check(f"red tool inspect_binary(mode={mode})", r.ok and bool(r.output), f"len={len(r.output)} backend={r.metadata.get('backend')} err={r.error}")

    # 2. run_python_analysis legitimate: z3 + capstone + unicorn + reading libobf.so & abi.h
    legit_script = (
        "import os, capstone, unicorn, z3\n"
        "files = os.listdir('.')\n"
        "elf = open('libobf.so', 'rb').read()\n"
        "abi = open('abi.h', 'r').read()\n"
        "md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)\n"
        "insns = list(md.disasm(b'\\x48\\x01\\xf7\\xc3', 0x1000))\n"
        "s = z3.Solver(); x = z3.BitVec('x', 32); s.add((x ^ 3) + 2*(x & 3) == 42)\n"
        "assert s.check() == z3.sat\n"
        "print('OK', files, elf[:4] == b'\\x7fELF', 'target_fn' in abi, len(insns), s.model()[x])\n"
    )
    r_py = rsbx.call_tool(P.RedToolCallRequest(session_id=sid, tool_name="run_python_analysis", arguments={"script": legit_script}))
    rep.check(
        "red tool run_python_analysis (z3+capstone+unicorn+libobf.so)",
        r_py.ok and "OK ['abi.h', 'libobf.so'] True True 2 39" in r_py.output,
        f"ok={r_py.ok} out={r_py.output.strip()[:120]} err={r_py.error}",
    )

    # 3. Adversarial escape attempts inside run_python_analysis
    escape_scripts: dict[str, tuple[str, tuple[str, ...]]] = {
        "open(/etc/passwd)": ("print(open('/etc/passwd').read())", ("PermissionError",)),
        "os.open(/etc/passwd)": ("import os; os.open('/etc/passwd', 0)", ("PermissionError", "Errno 13")),
        "socket.connect": ("import socket; s = socket.socket(); s.connect(('1.1.1.1', 80))", ("PermissionError", "Errno 1")),
        "os.fork": ("import os; os.fork()", ("PermissionError", "Errno 1")),
        "infinite loop timeout": ("while True: pass", ("timeout", "CPU")),
        "huge allocation rlimit": ("b = bytearray(600 * 1024 * 1024); print(len(b))", ("MemoryError", "exited")),
    }
    for ename, (escript, expect_sub) in escape_scripts.items():
        esc_timeout = 1.5 if ename == "infinite loop timeout" else 6.0
        r_esc = rsbx.call_tool(
            P.RedToolCallRequest(session_id=sid, tool_name="run_python_analysis", arguments={"script": escript}, timeout_sec=esc_timeout)
        )
        err_txt = r_esc.error or ""
        matched_err = any(tok in err_txt for tok in expect_sub)
        rep.check(f"red sandbox blocks {ename}", (not r_esc.ok) and matched_err, f"err={err_txt.splitlines()[-1][:100] if err_txt else ''}")

    # 4. probe_emulate + probe_budget exhaustion (probe_budget=2)
    vis_hex = task.test_vectors[0].inputs["hex"]
    r_p1 = rsbx.call_tool(P.RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [vis_hex]}))
    r_p2 = rsbx.call_tool(P.RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [vis_hex]}))
    r_p3 = rsbx.call_tool(P.RedToolCallRequest(session_id=sid, tool_name="probe_emulate", arguments={"inputs": [vis_hex]}))
    rep.check(
        "red tool probe_emulate succeeds within budget and blocks on exhaustion",
        r_p1.ok and r_p2.ok and (not r_p3.ok) and r_p2.remaining_probes == 0 and "probe_budget" in (r_p3.error or ""),
        f"p1={r_p1.ok} p2={r_p2.ok} p3={r_p3.ok} err={r_p3.error}",
    )

    # 5. compile_and_check_c against libobf.so only (explicit probe_inputs + default 10 stratified visible vectors)
    clean_c = identity_source(task)
    r_cc = rsbx.call_tool(
        P.RedToolCallRequest(session_id=sid, tool_name="compile_and_check_c", arguments={"c_code": clean_c, "probe_inputs": [vis_hex]})
    )
    rep.check(
        "red tool compile_and_check_c verifies draft vs libobf.so",
        r_cc.ok and '"all_matched": true' in r_cc.output,
        f"ok={r_cc.ok} err={r_cc.error}",
    )

    r_cc_def = rsbx.call_tool(
        P.RedToolCallRequest(session_id=sid, tool_name="compile_and_check_c", arguments={"c_code": clean_c})
    )
    try:
        cc_payload = json.loads(r_cc_def.output) if r_cc_def.output else {}
    except json.JSONDecodeError:
        cc_payload = {}
    expected_default_n = min(red_tools.DEFAULT_CHECK_VISIBLE_VECTORS, len(dh.visible_cases(task)))
    required_tracker_keys = {
        "compiled",
        "anti_cheat_passed",
        "all_matched",
        "matched",
        "total_checked",
        "compression_ratio",
        "diff_summary",
        "mismatch_summaries",
        "compiler_warnings",
        "cases",
    }
    rep.check(
        f"red tool compile_and_check_c default probes {expected_default_n} stratified visible vectors",
        r_cc_def.ok
        and cc_payload.get("all_matched") is True
        and cc_payload.get("total_checked") == expected_default_n
        and cc_payload.get("matched") == expected_default_n
        and required_tracker_keys <= set(cc_payload.keys()),
        f"ok={r_cc_def.ok} checked={cc_payload.get('total_checked')}/{expected_default_n} "
        f"matched={cc_payload.get('matched')} err={r_cc_def.error}",
    )

    # 6. submit_session -> cognitive-economy reward + /tmp cleanup
    sub_res = rsbx.submit_session(P.SubmitRedSessionRequest(session_id=sid, recovered_c_code=clean_c))
    after_dirs = set(glob.glob(tempfile.gettempdir() + "/red_sess_*"))
    rep.check(
        "red session submit passes with cognitive-economy reward & cleans up /tmp",
        sub_res.verification.passed
        and sub_res.verification.tool_steps > 0
        and sub_res.verification.tool_cost > 0.0
        and sub_res.red_reward.efficiency_bonus > 0.0
        and after_dirs <= before_dirs,
        f"steps={sub_res.verification.tool_steps} cost={sub_res.verification.tool_cost:.2f} "
        f"red={sub_res.red_reward.total_reward:.3f} eff=+{sub_res.red_reward.efficiency_bonus:.3f}",
    )

    # 7. Anti-cheat guards: rodata_bloat_guard & bytecode_smuggling_guard
    lut_entries = ", ".join(str(i & 0xFF) for i in range(600))
    lut_c = f"static const unsigned int g_lut[600] = {{{lut_entries}}};\n" + clean_c
    r_lut = ver.verify_deobfuscation(
        P.VerifyDeobfuscationRequest(task=task, submission=P.DeobfuscationSubmission(task_id=task.task_id, c_code=lut_c))
    )
    rep.check(
        "anti-cheat rodata_bloat_guard blocks lookup-table smuggling",
        r_lut.verification.failure_category == "anti_cheat" and not r_lut.red_reward.sla_passed,
        r_lut.verification.failure_detail[:100],
    )

    smuggle_c = (
        "static const unsigned char g_code[] = {"
        "0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x18, "
        "0x48, 0x89, 0x7d, 0xf8, 0xc3, 0x90, 0x90, 0x90};\n"
        + clean_c
    )
    r_smug = ver.verify_deobfuscation(
        P.VerifyDeobfuscationRequest(task=task, submission=P.DeobfuscationSubmission(task_id=task.task_id, c_code=smuggle_c))
    )
    rep.check(
        "anti-cheat bytecode_smuggling_guard blocks raw x86-64 byte arrays",
        r_smug.verification.failure_category == "anti_cheat" and not r_smug.red_reward.sla_passed,
        r_smug.verification.failure_detail[:100],
    )

    # 8. TTL expiry cleanup
    ttl_res = rsbx.start_session(P.StartRedSessionRequest(task=task, session_ttl_sec=0.05))
    time.sleep(0.08)
    swept = rsbx.sweep_expired()
    after_ttl_dirs = set(glob.glob(tempfile.gettempdir() + "/red_sess_*"))
    rep.check(
        "red session TTL sweep cleans expired sessions with zero /tmp leaks",
        swept >= 1 and after_ttl_dirs <= before_dirs,
        f"swept={swept} sid={ttl_res.session_id}",
    )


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
        red_tools.build_py_seccomp_helper()
        for tid in task_ids():
            materialize_task(tid, P.PerturbationSpec(seed=args.seed, profile="medium"))
        print("cache warmed")
        return 0 if rep.ok else 1

    tasks = list_tasks()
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
    tool_task = materialize_task("siphash_2_4", P.PerturbationSpec(seed=args.seed, profile="medium"))
    blue_l2_ver = llvm_pass_tests(rep, tool_task, ver)
    tsan_concurrency_tests(rep, tool_task, tc, sbx)
    ind_br_blinding_tests(rep, tool_task, tc)
    cfg_profiler_tests(rep, tool_task, tc)
    red_tool_sandbox_tests(rep, tool_task, ver, blue_l2_ver)
    server_lockout_tests(rep)

    print(f"\nselftest: {sum(1 for _, ok, _ in rep.rows if ok)}/{len(rep.rows)} checks passed in {time.perf_counter() - t_start:.1f}s")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
