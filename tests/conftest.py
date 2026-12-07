"""Shared pytest fixtures for protocol, cloud adapter, and verifier E2E tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from obf_re_rl.protocol import (
    HardwareProfile,
    ModelSpec,
    PerturbationEdit,
    PerturbationSpec,
    StaticMetrics,
    TargetFunctionSpec,
    TestVector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
DOCKER_DIR = REPO_ROOT / "docker"

SAMPLE_ABI_HEADER = """\
#include <stdint.h>
uint32_t target_fn(uint32_t x, uint32_t y);
"""

SAMPLE_ORIGINAL_C = """\
#include <stdint.h>

uint32_t target_fn(uint32_t x, uint32_t y) {
    uint32_t acc = x ^ 0x9e3779b9u;
    acc = (acc * 0x85ebca6bu) + (y << 3);
    acc ^= acc >> 13;
    return acc;
}
"""

SAMPLE_PERTURBED_C = """\
#include <stdint.h>

uint32_t target_fn(uint32_t x, uint32_t y) {
    uint32_t acc = x ^ 0x7f4a7c15u;
    acc = (acc * 0x85ebca6bu) + (y << 5);
    acc ^= acc >> 13;
    return acc;
}
"""

SAMPLE_DISASM = """\
0000000000001100 <target_fn>:
    1100: xor    edi,0x7f4a7c15
    1106: imul   eax,edi,0x85ebca6b
    110c: shl    esi,0x5
    110f: add    eax,esi
    1111: mov    ecx,eax
    1113: shr    ecx,0xd
    1116: xor    eax,ecx
    1118: ret
"""


@pytest.fixture()
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture()
def configs_dir() -> Path:
    return CONFIGS_DIR


@pytest.fixture()
def sample_target_task() -> TargetFunctionSpec:
    return TargetFunctionSpec(
        task_id="synthetic_mix32",
        project="synthetic",
        license="Apache-2.0",
        source_file="mix32.c",
        source_commit="deadbeef",
        function_name="mix32",
        exported_symbol="target_fn",
        abi_header=SAMPLE_ABI_HEADER,
        harness_kind="u32_u32_to_u32",
        original_c_code=SAMPLE_ORIGINAL_C,
        perturbed_c_code=SAMPLE_PERTURBED_C,
        perturbation=PerturbationSpec(
            enabled=True,
            seed=42,
            profile="medium",
            max_edits=4,
            passes=["hex_constant", "bitshift"],
            applied_edits=[
                PerturbationEdit(
                    kind="constant",
                    location="line:4",
                    original="0x9e3779b9u",
                    perturbed="0x7f4a7c15u",
                    pass_name="hex_constant",
                ),
                PerturbationEdit(
                    kind="bitshift",
                    location="line:5",
                    original="<< 3",
                    perturbed="<< 5",
                    pass_name="bitshift",
                ),
            ],
        ),
        test_vectors=[
            TestVector(name="zero", kind="edge", inputs={"x": 0, "y": 0}),
            TestVector(name="ones", kind="unit", inputs={"x": 1, "y": 2}),
        ],
        fuzz_count=16,
        fuzz_seed=1337,
        orig_metrics=StaticMetrics(
            text_bytes=25,
            instruction_count=8,
            basic_block_count=1,
            source_lines=8,
            source_tokens=36,
            cyclomatic_complexity=1,
            sha256="a" * 64,
        ),
        orig_disassembly=SAMPLE_DISASM,
    )


@pytest.fixture()
def t4_hardware() -> HardwareProfile:
    return HardwareProfile(
        name="test_t4",
        gpu_tier="T4",
        vram_gb=16.0,
        supports_bf16=False,
        preferred_dtype="float16",
        default_quantization="nf4",
        high_mem=False,
        estimated_cu_per_hour=1.9,
        max_cu_budget=10.0,
        max_batch_size=4,
        max_context_tokens=4096,
        recommended_param_range_b=(1.5, 4.5),
    )


@pytest.fixture()
def l4_hardware() -> HardwareProfile:
    return HardwareProfile(
        name="test_l4",
        gpu_tier="L4",
        vram_gb=24.0,
        supports_bf16=True,
        preferred_dtype="bfloat16",
        default_quantization="nf4",
        high_mem=False,
        estimated_cu_per_hour=4.5,
        max_cu_budget=25.0,
        max_batch_size=8,
        max_context_tokens=8192,
        recommended_param_range_b=(3.0, 9.0),
    )


@pytest.fixture()
def a100_hardware() -> HardwareProfile:
    return HardwareProfile(
        name="test_a100",
        gpu_tier="A100",
        vram_gb=40.0,
        supports_bf16=True,
        preferred_dtype="bfloat16",
        default_quantization="none",
        high_mem=True,
        estimated_cu_per_hour=13.5,
        max_cu_budget=50.0,
        max_batch_size=16,
        max_context_tokens=16384,
        recommended_param_range_b=(7.0, 14.0),
    )


@pytest.fixture()
def sample_model_spec() -> ModelSpec:
    return ModelSpec(
        model_id="Qwen/Qwen3-4B",
        display_name="Qwen3-4B",
        family="qwen3",
        params_b=4.0,
        architecture="dense",
        dtype="auto",
        quantization="none",
        max_model_len=8192,
        supports_thinking=True,
        thinking_mode="low",
        thinking_budget_tokens=768,
        prompt_strategy="qwen3",
    )


@pytest.fixture()
def docker_verifier_url() -> str | None:
    """Return URL of a running local Docker verifier if set via environment."""
    return os.environ.get("OBF_RE_RL_DOCKER_VERIFIER_URL")


def make_colab_usage_stdout(
    *,
    balance: float = 2500.0,
    rate: float = 0.0,
    active: int = 0,
) -> str:
    return (
        f"Current balance: {balance:.2f} compute units\n"
        f"Usage rate: {rate:.2f} / hr\n"
        f"Active assignments: {active}\n"
    )


def assert_never_real_colab_cmd(cmd: Any) -> None:
    """Guard helper asserting no test ever shells out to the real colab CLI."""
    text = " ".join(str(x) for x in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
    if "colab" in text:
        raise AssertionError(f"Test attempted to execute real colab CLI command: {text}")
