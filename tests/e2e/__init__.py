"""Opaque-box 4-tier E2E test suite for ``obf-re-rl``.

Structure:
    - ``conftest.py``: dynamic marker registration (``e2e``, ``tier1``..``tier4``,
      ``docker``), structural 0-CU ``colab`` subprocess firewall, FastAPI verifier
      clients, and air-gapped Docker UDS verifier fixture.
    - ``helpers.py``: shared opaque-box helpers, synthetic C targets, anti-cheat
      and sandbox-escape payloads, host TSan & ``radare2`` runners, CPU PyTorch
      toy models & mock tokenizer, mock ``ColabCLI`` runner, and redaction scanner.
    - ``run_e2e.py``: sequential Tier 1 -> Tier 2 -> Tier 3 -> Tier 4 CLI runner.
    - ``test_tier1_features.py``: Tier 1 isolated feature coverage contracts.
    - ``test_tier2_boundaries.py``: Tier 2 boundary, corner, and failure-path cases.
    - ``test_tier3_pairwise.py``: Tier 3 cross-feature pairwise integration tests.
    - ``test_tier4_workloads.py``: Tier 4 full 0-CU end-to-end workload flows.
"""
