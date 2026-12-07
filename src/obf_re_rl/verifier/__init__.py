"""Local Docker verifier: compile, sandbox, differential-test and score candidate C.

Submodules (import lazily; clang/objdump are only required when used):

* ``compiler``      clang -O2 -fPIC -shared, strip, Intel disassembly, static metrics (``TOOLCHAIN_REGISTRY``)
* ``sandbox``       seccomp-bpf + rlimit offline runner (``SANDBOX_REGISTRY``)
* ``diff_harness``  liborig.so vs libobf.so/libred.so differential testing
* ``scoring``       anti-cheat, SLA gate, budgets, rewards (``ANTICHEAT_REGISTRY`` / ``REWARD_METRIC_REGISTRY``)
* ``server``        FastAPI HTTP API + CLI (``python -m obf_re_rl.verifier.server``)
"""

__all__ = ["compiler", "sandbox", "diff_harness", "scoring", "server"]
