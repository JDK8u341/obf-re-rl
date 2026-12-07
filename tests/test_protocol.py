"""Protocol schema, registry, packaging, config, and git hygiene tests."""

from __future__ import annotations

import importlib
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import obf_re_rl
import obf_re_rl.cloud as cloud_pkg
import obf_re_rl.orchestrator as orch_pkg
from obf_re_rl.orchestrator.config import load_config
from obf_re_rl.protocol import (
    VERIFIER_ENDPOINTS,
    AntiCheatReport,
    DeobfuscationSubmission,
    EpisodeRecord,
    HardwareProfile,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ListTasksResponse,
    ModelSpec,
    ObfuscationSubmission,
    PerturbationSpec,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    SampleTaskResponse,
    ScoreEpisodeRequest,
    ScoreEpisodeResponse,
    StaticMetrics,
    TargetFunctionSpec,
    TaskSummary,
    TrainStepResult,
    VerificationResult,
    VerifyDeobfuscationRequest,
    VerifyDeobfuscationResponse,
    VerifyObfuscationRequest,
    VerifyObfuscationResponse,
)
from obf_re_rl.registry import (
    ALL_REGISTRIES,
    INFERENCE_BACKEND_REGISTRY,
    PROMPT_STRATEGY_REGISTRY,
    TRAINER_BACKEND_REGISTRY,
    WORKFLOW_REGISTRY,
    PluginRegistry,
    describe_registries,
)


def test_pyproject_metadata_and_license(repo_root: Path) -> None:
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    project = data["project"]
    assert project["name"] == "obf-re-rl"
    assert project["requires-python"] == ">=3.12"
    assert project["license"]["text"] == "Apache-2.0"
    assert project["urls"]["Repository"] == "https://github.com/JDK8u341/obf-re-rl"

    scripts = project["scripts"]
    assert scripts["obf-re-verifier"] == "obf_re_rl.verifier.server:main"
    assert scripts["obf-re-rl"] == "obf_re_rl.orchestrator.loop:main"

    extras = project["optional-dependencies"]
    for extra in ("verifier", "cloud", "dev", "all"):
        assert extra in extras

    license_path = repo_root / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "JDK8u341" in license_text


def test_package_all_exports_are_importable() -> None:
    for pkg in (obf_re_rl, cloud_pkg, orch_pkg):
        assert hasattr(pkg, "__all__")
        for symbol in pkg.__all__:
            assert hasattr(pkg, symbol), f"{pkg.__name__}.__all__ missing attribute {symbol!r}"


def test_t4_hardware_profile_forbids_bf16() -> None:
    with pytest.raises(ValidationError, match="bfloat16"):
        HardwareProfile(
            name="bad_t4_flag",
            gpu_tier="T4",
            vram_gb=16.0,
            supports_bf16=True,
            preferred_dtype="float16",
        )

    with pytest.raises(ValidationError, match="bfloat16"):
        HardwareProfile(
            name="bad_t4_dtype",
            gpu_tier="T4",
            vram_gb=16.0,
            supports_bf16=False,
            preferred_dtype="bfloat16",
        )

    valid_t4 = HardwareProfile(
        name="good_t4",
        gpu_tier="T4",
        vram_gb=16.0,
        supports_bf16=False,
        preferred_dtype="float16",
        default_quantization="nf4",
    )
    assert valid_t4.gpu_tier == "T4"
    assert valid_t4.supports_bf16 is False


def test_extra_forbid_enforced_across_protocol_models(
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
) -> None:
    with pytest.raises(ValidationError):
        TargetFunctionSpec(**{**sample_target_task.model_dump(), "unknown_field": 1})

    with pytest.raises(ValidationError):
        ObfuscationSubmission(task_id="t1", c_code="int f(){return 0;}", unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        DeobfuscationSubmission(task_id="t1", c_code="int f(){return 0;}", unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        VerificationResult(task_id="t1", stage="obfuscation", passed=True, nope=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        RewardBreakdown(role="blue", total_reward=1.0, sla_passed=True, stray="x")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        InferenceRequest(
            request_id="r1",
            model=sample_model_spec,
            prompt="hello",
            bogus_arg="bad",  # type: ignore[call-arg]
        )


def test_inference_request_requires_messages_or_prompt(sample_model_spec: ModelSpec) -> None:
    with pytest.raises(ValidationError, match="messages"):
        InferenceRequest(request_id="r0", model=sample_model_spec)

    req_prompt = InferenceRequest(request_id="r1", model=sample_model_spec, prompt="hi")
    assert req_prompt.prompt == "hi"

    req_msgs = InferenceRequest(
        request_id="r2",
        model=sample_model_spec,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert len(req_msgs.messages) == 1


def test_ground_truth_c_code_prefers_perturbed(sample_target_task: TargetFunctionSpec) -> None:
    assert sample_target_task.ground_truth_c_code == sample_target_task.perturbed_c_code

    unperturbed = sample_target_task.model_copy(update={"perturbed_c_code": None})
    assert unperturbed.ground_truth_c_code == unperturbed.original_c_code


def test_full_protocol_json_roundtrip(
    sample_target_task: TargetFunctionSpec,
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
) -> None:
    blue_sub = ObfuscationSubmission(
        task_id=sample_target_task.task_id,
        episode_id="ep-1",
        model_id=sample_model_spec.model_id,
        c_code=sample_target_task.ground_truth_c_code,
        abi_header=sample_target_task.abi_header,
    )
    red_sub = DeobfuscationSubmission(
        task_id=sample_target_task.task_id,
        episode_id="ep-1",
        model_id=sample_model_spec.model_id,
        c_code=sample_target_task.ground_truth_c_code,
        obfuscated_metrics=sample_target_task.orig_metrics,
    )
    ver = VerificationResult(
        task_id=sample_target_task.task_id,
        stage="obfuscation",
        passed=True,
        anti_cheat=AntiCheatReport(passed=True, checked_rules=["no_inline_asm"]),
        compiled=True,
        sanitizer_passed=True,
        tests_passed=18,
        tests_total=18,
        functional_equivalence=True,
        orig_metrics=sample_target_task.orig_metrics,
        candidate_metrics=StaticMetrics(text_bytes=64, instruction_count=20, source_lines=15),
        size_ratio=2.56,
    )
    rew = RewardBreakdown(role="blue", total_reward=1.25, sla_passed=True, functional_score=1.0)
    ep = EpisodeRecord(
        episode_id="ep-1",
        mode="self_play",
        task=sample_target_task,
        blue_model=sample_model_spec,
        red_model=sample_model_spec,
        blue_submission=blue_sub,
        blue_verification=ver,
        blue_reward=rew,
        red_submission=red_sub,
    )
    batch = RolloutBatch(
        batch_id="b-1",
        step=0,
        role="blue",
        model=sample_model_spec,
        hardware=l4_hardware,
        samples=[
            RolloutSample(
                sample_id="s-1",
                episode_id="ep-1",
                task_id=sample_target_task.task_id,
                role="blue",
                group_id="g-1",
                messages=[{"role": "user", "content": "obfuscate"}],
                completion="```c\nint f(){return 0;}\n```",
                reward=1.25,
                reward_breakdown=rew,
            )
        ],
    )
    train_res = TrainStepResult(batch_id="b-1", step=0, role="blue", loss=0.1, mean_reward=1.25)

    models_to_roundtrip: list[Any] = [
        sample_target_task,
        blue_sub,
        red_sub,
        ver,
        rew,
        ep,
        batch,
        train_res,
        HealthResponse(registered_plugins=describe_registries()),
        ListTasksResponse(
            tasks=[
                TaskSummary(
                    task_id=sample_target_task.task_id,
                    project=sample_target_task.project,
                    license=sample_target_task.license,
                    source_file=sample_target_task.source_file,
                    function_name=sample_target_task.function_name,
                )
            ],
            total=1,
        ),
        SampleTaskRequest(perturbation=PerturbationSpec(seed=7)),
        SampleTaskResponse(task=sample_target_task),
        VerifyObfuscationRequest(task=sample_target_task, submission=blue_sub),
        VerifyObfuscationResponse(verification=ver, reward=rew),
        VerifyDeobfuscationRequest(
            task=sample_target_task,
            submission=red_sub,
            blue_verification=ver,
        ),
        VerifyDeobfuscationResponse(verification=ver, red_reward=rew, blue_reward=rew),
        ScoreEpisodeRequest(task_id=sample_target_task.task_id, blue_verification=ver),
        ScoreEpisodeResponse(blue_reward=rew, red_reward=None),
        InferenceRequest(
            request_id="req-1",
            model=sample_model_spec,
            messages=[{"role": "user", "content": "test"}],
        ),
        InferenceResponse(request_id="req-1", model_id=sample_model_spec.model_id, completions=["ok"]),
    ]

    for obj in models_to_roundtrip:
        raw = obj.model_dump_json()
        restored = type(obj).model_validate_json(raw)
        assert restored == obj


def test_plugin_registry_behavior_and_namespaces() -> None:
    reg: PluginRegistry[Any] = PluginRegistry("test_ns")

    @reg.register("alpha")
    class AlphaPlugin:
        def __init__(self, x: int) -> None:
            self.x = x

    assert "alpha" in reg
    assert len(reg) == 1
    assert reg.list_names() == ["alpha"]
    inst = reg.create("alpha", x=42)
    assert isinstance(inst, AlphaPlugin)
    assert inst.x == 42

    # Idempotent re-registration of same object succeeds; conflicting object raises.
    assert reg.register_plugin("alpha", AlphaPlugin) is AlphaPlugin
    with pytest.raises(ValueError, match="already registered"):
        reg.register_plugin("alpha", object)

    # Overwrite succeeds.
    reg.register_plugin("alpha", dict, overwrite=True)
    assert reg.get("alpha") is dict

    # Non-callable create fails cleanly.
    reg.register_plugin("const", 123)
    with pytest.raises(TypeError, match="not callable"):
        reg.create("const")

    # Missing name raises KeyError listing available plugins.
    with pytest.raises(KeyError, match="alpha"):
        reg.get("missing_plugin")

    assert reg.unregister("const") == 123
    assert "const" not in reg

    # All 9 canonical subsystem registries exist.
    expected_namespaces = {
        "perturbers",
        "toolchains",
        "sandboxes",
        "anticheat_checks",
        "reward_metrics",
        "inference_backends",
        "trainer_backends",
        "prompt_strategies",
        "workflows",
    }
    assert set(ALL_REGISTRIES) == expected_namespaces
    desc = describe_registries()
    assert set(desc) == expected_namespaces

    # Cloud & orchestrator plugins are registered on package import.
    assert {"colab", "openai_compat", "mock"}.issubset(set(INFERENCE_BACKEND_REGISTRY.list_names()))
    assert {"colab_grpo", "noop", "mock"}.issubset(set(TRAINER_BACKEND_REGISTRY.list_names()))
    assert {
        "default",
        "spark",
        "qwen3",
        "deepseek_r1",
        "gemma",
        "phi4",
        "llm4decompile",
    }.issubset(set(PROMPT_STRATEGY_REGISTRY.list_names()))
    assert {"probe", "self_play"}.issubset(set(WORKFLOW_REGISTRY.list_names()))


@pytest.mark.parametrize(
    ("filename", "expected_tier", "expected_bf16"),
    [
        ("default_t4.yaml", "T4", False),
        ("default_l4.yaml", "L4", True),
        ("default_a100.yaml", "A100", True),
    ],
)
def test_yaml_configs_load_and_match_registries(
    configs_dir: Path,
    filename: str,
    expected_tier: str,
    expected_bf16: bool,
) -> None:
    cfg = load_config(configs_dir / filename)
    assert cfg.hardware.gpu_tier == expected_tier
    assert cfg.hardware.supports_bf16 is expected_bf16
    assert cfg.backend in INFERENCE_BACKEND_REGISTRY
    assert cfg.workflow in WORKFLOW_REGISTRY
    assert cfg.grpo.trainer_backend in TRAINER_BACKEND_REGISTRY
    assert ":8787" in cfg.verifier.base_url
    assert cfg.verifier.timeout_sec >= 120.0

    # Verify every referenced model uses a registered prompt strategy and valid dtype.
    all_models = [cfg.blue_model, cfg.effective_red_model, *cfg.probe.candidates]
    for model in all_models:
        assert model.prompt_strategy in PROMPT_STRATEGY_REGISTRY
        if not expected_bf16:
            assert model.dtype != "bfloat16"
        # Ensure stale Ghidra-only LLM4Decompile v2 models are NOT configured for raw asm.
        assert "llm4decompile-6.7b-v2" not in model.model_id
        assert "llm4decompile-9b-v2" not in model.model_id
        # Ensure Spark uses official repo with trust_remote_code=True.
        if "Spark-X2.6-4B" in model.model_id:
            assert model.model_id == "XHToken/Spark-X2.6-4B"
            assert model.trust_remote_code is True
        # Ensure Seed-Coder pins -bf16 and avoids system-role template crash.
        if "Seed-Coder" in model.model_id:
            assert model.model_id.endswith("-bf16")
            assert model.prompt_strategy == "deepseek_r1"

    if expected_tier == "T4":
        assert cfg.hardware.preferred_dtype == "float16"
        assert cfg.grpo.enabled is False


def test_verifier_endpoints_match_server_routes_when_available() -> None:
    try:
        server_mod = importlib.import_module("obf_re_rl.verifier.server")
    except ModuleNotFoundError:
        pytest.skip("obf_re_rl.verifier.server not yet present")

    app = getattr(server_mod, "app", None)
    if app is None and hasattr(server_mod, "create_app"):
        app = server_mod.create_app()
    assert app is not None, "verifier.server must expose `app` or `create_app()`"

    route_paths = {getattr(route, "path", "") for route in app.routes}
    for name, endpoint in VERIFIER_ENDPOINTS.items():
        assert endpoint in route_paths, f"Missing route {endpoint!r} for VERIFIER_ENDPOINTS[{name!r}]"


def test_git_hygiene_and_gitignore(repo_root: Path) -> None:
    assert (repo_root / ".git").is_dir()
    gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("*.so", "*.o", "artifacts/", "checkpoints/", ".env", "*.token", "colab_session*.json"):
        assert pattern in gitignore

    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    # Ensure no secret files or compiled binaries are tracked or untracked-and-unignored.
    for line in proc.stdout.splitlines():
        path_str = line[3:].strip()
        assert not path_str.endswith((".so", ".o", ".token", ".env")), f"Unignored artifact: {path_str}"
        assert not path_str.startswith("artifacts/"), f"Unignored artifacts dir: {path_str}"
