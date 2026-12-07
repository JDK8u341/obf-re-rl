"""Standalone remote GPU worker scripts executed on Google Colab or remote GPU nodes.

Design invariant:
    Scripts in this directory MUST remain standalone (no runtime imports from
    ``obf_re_rl``) so they can be shipped directly via ``colab run`` or
    ``colab exec -f`` onto a fresh Colab runtime without installing the local
    package or leaking local verifier/corpus code to the cloud VM.
"""

from __future__ import annotations

from pathlib import Path

REMOTE_WORKER_DIR = Path(__file__).resolve().parent
PROBE_MODEL_SCRIPT = REMOTE_WORKER_DIR / "probe_model.py"
SERVE_VLLM_SCRIPT = REMOTE_WORKER_DIR / "serve_vllm.py"
GRPO_STEP_SCRIPT = REMOTE_WORKER_DIR / "grpo_step.py"

__all__ = [
    "REMOTE_WORKER_DIR",
    "PROBE_MODEL_SCRIPT",
    "SERVE_VLLM_SCRIPT",
    "GRPO_STEP_SCRIPT",
]
