"""Local Docker verifier: compile, sandbox, differential-test, RE tools, and score candidate C.

Submodules (import lazily; clang/objdump are only required when used):

* ``compiler``      clang -O2 -fPIC -shared, strip, Intel disassembly, static metrics (``TOOLCHAIN_REGISTRY``)
* ``llvm_passes``   Blue Level-2 LLVM-18 New-Pass-Manager obfuscation passes (``OBF_PASS_REGISTRY``)
* ``sandbox``       seccomp-bpf + rlimit offline runner (``SANDBOX_REGISTRY``)
* ``red_tools``     offline Red multi-turn RE tool sandbox (``RED_TOOL_REGISTRY``, ``red_re_tool_sandbox``)
* ``diff_harness``  liborig.so vs libobf.so/libred.so differential testing
* ``scoring``       anti-cheat, SLA gate, budgets, cognitive-economy rewards (``ANTICHEAT_REGISTRY`` / ``REWARD_METRIC_REGISTRY``)
* ``server``        FastAPI HTTP API + CLI (``python -m obf_re_rl.verifier.server``)
"""

__all__ = ["compiler", "llvm_passes", "sandbox", "red_tools", "diff_harness", "scoring", "server"]
