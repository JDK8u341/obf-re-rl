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
    SUPPORTED_RL_ALGORITHMS,
    VERIFIER_ENDPOINTS,
    AntiCheatReport,
    ArchModReport,
    ArchModSpec,
    DeobfuscationSubmission,
    EpisodeRecord,
    HardwareProfile,
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ListTasksResponse,
    ModelSpec,
    ObfPassStep,
    ObfuscationSubmission,
    PassPipelineSpec,
    PerturbationSpec,
    RedToolCallRequest,
    RedToolCallResponse,
    RewardBreakdown,
    RolloutBatch,
    RolloutSample,
    SampleTaskRequest,
    SampleTaskResponse,
    ScoreEpisodeRequest,
    ScoreEpisodeResponse,
    StartRedSessionRequest,
    StartRedSessionResponse,
    StaticMetrics,
    SubmitRedSessionRequest,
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
    ARCH_MOD_REGISTRY,
    INFERENCE_BACKEND_REGISTRY,
    OBF_PASS_REGISTRY,
    PROMPT_STRATEGY_REGISTRY,
    RED_TOOL_REGISTRY,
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

    # All 12 canonical subsystem registries exist (9 v1 + 3 Phase-2).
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
        "arch_mods",
        "obf_passes",
        "red_tools",
    }
    assert set(ALL_REGISTRIES) == expected_namespaces
    assert ALL_REGISTRIES["arch_mods"] is ARCH_MOD_REGISTRY
    assert ALL_REGISTRIES["obf_passes"] is OBF_PASS_REGISTRY
    assert ALL_REGISTRIES["red_tools"] is RED_TOOL_REGISTRY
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


def test_phase2_protocol_schemas_g4_pipelines_sessions_gspo_and_arch_mods(
    repo_root: Path,
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
) -> None:
    # 1. G4 Blackwell HardwareProfile + T4 FP8 rejection
    g4 = HardwareProfile(
        name="colab_g4",
        gpu_tier="G4",
        vram_gb=96.0,
        supports_bf16=True,
        supports_fp8=True,
        preferred_dtype="bfloat16",
        default_quantization="none",
        fallback_gpu_tier="A100",
        estimated_cu_per_hour=12.0,
    )
    assert HardwareProfile.model_validate_json(g4.model_dump_json()) == g4

    with pytest.raises(ValidationError, match="FP8"):
        HardwareProfile(
            name="bad_t4_fp8",
            gpu_tier="T4",
            vram_gb=16.0,
            supports_bf16=False,
            supports_fp8=True,
            preferred_dtype="float16",
        )

    # 2. Blue Level-2 PassPipelineSpec + pipeline-only ObfuscationSubmission
    pipeline = PassPipelineSpec(
        passes=[
            ObfPassStep(name="const_enc", params={"prob": 70}),
            ObfPassStep(name="mba_sub", params={"depth": 2}),
            ObfPassStep(name="bcf", params={"prob": 40}),
            ObfPassStep(name="cff", params={"seed": 7}),
        ],
        seed=42,
        max_text_ratio=6.0,
        pipeline_stage="optimizer_last",
        toolchain="x86_64_clang18_obfpass",
    )
    lvl2_sub = ObfuscationSubmission(
        task_id=sample_target_task.task_id,
        pass_pipeline=pipeline,
        toolchain="x86_64_clang18_obfpass",
    )
    assert lvl2_sub.c_code == ""
    assert ObfuscationSubmission.model_validate_json(lvl2_sub.model_dump_json()) == lvl2_sub
    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", bogus=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PassPipelineSpec(passes=[], unknown_field=True)  # type: ignore[call-arg]

    # 3. Red multi-turn session endpoints & schemas
    for ep_key in ("red_session_start", "red_session_tool", "red_session_submit"):
        assert ep_key in VERIFIER_ENDPOINTS
    start_req = StartRedSessionRequest(
        task=sample_target_task,
        pass_pipeline=pipeline,
        max_steps=6,
        probe_budget=4,
    )
    start_resp = StartRedSessionResponse(
        session_id="sess-1",
        task_id=sample_target_task.task_id,
        abi_header=sample_target_task.abi_header,
        available_tools=["inspect_binary", "run_python_analysis", "probe_emulate", "compile_and_check_c", "submit_final_c"],
        max_steps=6,
        probe_budget=4,
        initial_summary="stripped libobf.so ready",
        obfuscated_metrics=StaticMetrics(text_bytes=128, rodata_bytes=32, instruction_count=34),
    )
    tool_req = RedToolCallRequest(
        session_id="sess-1",
        tool_name="inspect_binary",
        arguments={"mode": "disasm"},
    )
    tool_resp = RedToolCallResponse(
        session_id="sess-1",
        tool_name="inspect_binary",
        ok=True,
        output="target_fn: xor edi, 0x7f4a7c15",
        elapsed_ms=12.5,
        step_index=1,
        remaining_steps=5,
        remaining_probes=4,
        tool_cost=0.05,
    )
    submit_req = SubmitRedSessionRequest(
        session_id="sess-1",
        recovered_c_code=sample_target_task.ground_truth_c_code,
    )
    for obj in (start_req, start_resp, tool_req, tool_resp, submit_req):
        assert type(obj).model_validate_json(obj.model_dump_json()) == obj
    with pytest.raises(ValidationError):
        RedToolCallRequest(session_id="s", tool_name="t", extra_bad=1)  # type: ignore[call-arg]

    # 4. GSPO sequence-level defaults vs GRPO token-level defaults + multi-turn RolloutSample
    gspo_batch = RolloutBatch(
        batch_id="gspo-1",
        step=1,
        role="red",
        model=sample_model_spec.model_copy(
            update={
                "arch_mods": [
                    ArchModSpec(name="special_tokens_resize", params={"tokens": ["<tool_call>"]}),
                    ArchModSpec(name="identity_block_expansion", params={"num_new_layers": 1}),
                ]
            }
        ),
        hardware=g4,
        algorithm="gspo",
        freeze_routers=True,
        aux_loss_coef=0.0,
        filter_zero_variance_groups=True,
        length_norm_mode="dr_grpo",
        samples=[
            RolloutSample(
                sample_id="ms-1",
                episode_id="ep-m1",
                task_id=sample_target_task.task_id,
                role="red",
                group_id="grp-1",
                turns=[
                    {"role": "assistant", "content": "<tool_call>{}</tool_call>"},
                    {"role": "tool", "content": "<tool_response>ok</tool_response>"},
                    {"role": "assistant", "content": "```c\nint target_fn(){return 0;}\n```"},
                ],
                assistant_token_mask=[1, 1, 0, 0, 1, 1],
                action_token_spans=[(0, 2), (4, 6)],
                tool_steps=1,
                tool_cost=0.05,
                reward=1.1,
            )
        ],
    )
    assert gspo_batch.importance_sampling_level == "sequence"
    assert gspo_batch.eps_low == pytest.approx(3e-4)
    assert gspo_batch.eps_high == pytest.approx(4e-4)
    assert RolloutBatch.model_validate_json(gspo_batch.model_dump_json()) == gspo_batch

    grpo_batch = RolloutBatch(batch_id="grpo-1", step=0, role="blue", model=sample_model_spec)
    assert grpo_batch.importance_sampling_level == "token"
    assert grpo_batch.eps_low == pytest.approx(0.2)
    assert grpo_batch.eps_high == pytest.approx(0.2)

    assert "gspo" in SUPPORTED_RL_ALGORITHMS
    with pytest.raises(ValidationError, match="Unsupported RL algorithm"):
        RolloutBatch(batch_id="bad-alg", step=0, role="red", model=sample_model_spec, algorithm="ppo_fake")

    # 5. ArchModReport on TrainStepResult + verifier optional dependencies
    tr = TrainStepResult(
        batch_id="gspo-1",
        step=1,
        role="red",
        algorithm="gspo",
        importance_sampling_level="sequence",
        eps_low=3e-4,
        eps_high=4e-4,
        freeze_routers=True,
        peak_vram_gb=64.2,
        arch_mod_reports=[
            ArchModReport(
                name="identity_block_expansion",
                applied=True,
                added_params=1024,
                trainable_params=1024,
                identity_verified=True,
                details={"inserted_indices": [1]},
            )
        ],
    )
    assert TrainStepResult.model_validate_json(tr.model_dump_json()) == tr
    with pytest.raises(ValidationError):
        ArchModSpec(name="x", bad=1)  # type: ignore[call-arg]

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    verifier_deps = " ".join(pyproject["project"]["optional-dependencies"]["verifier"])
    for dep in ("capstone", "unicorn", "z3-solver", "r2pipe"):
        assert dep in verifier_deps, f"Missing {dep!r} in pyproject.toml [verifier] optional deps"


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


def test_red_session_ttl_default_1800_and_budget_forcing_protocol_compat(
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
) -> None:
    """Regression: default Red session TTL is 1800.0s across protocol/config/verifier with full backward compat."""
    from obf_re_rl.orchestrator.config import AgenticConfig, GenerationConfig
    from obf_re_rl.protocol import DEFAULT_RED_SESSION_TTL_SEC
    from obf_re_rl.verifier.red_tools import DEFAULT_SESSION_TTL_SEC

    assert float(DEFAULT_RED_SESSION_TTL_SEC) == 1800.0
    assert float(DEFAULT_SESSION_TTL_SEC) == 1800.0

    default_req = StartRedSessionRequest(task=sample_target_task)
    assert default_req.session_ttl_sec == pytest.approx(1800.0)

    # Explicit smaller/custom TTLs remain fully backward compatible.
    legacy_req = StartRedSessionRequest(task=sample_target_task, session_ttl_sec=300.0)
    assert legacy_req.session_ttl_sec == pytest.approx(300.0)
    short_req = StartRedSessionRequest(task=sample_target_task, session_ttl_sec=0.5)
    assert short_req.session_ttl_sec == pytest.approx(0.5)

    assert AgenticConfig().session_ttl_sec == pytest.approx(1800.0)
    assert GenerationConfig().budget_forcing_tokens is None
    assert GenerationConfig(budget_forcing_tokens=1536).budget_forcing_tokens == 1536

    # ModelSpec & InferenceRequest accept optional budget_forcing_tokens and round-trip JSON cleanly.
    bf_model = sample_model_spec.model_copy(update={"budget_forcing_tokens": 1536})
    bf_req = InferenceRequest(
        request_id="req-bf-1",
        model=bf_model,
        messages=[{"role": "user", "content": "deobfuscate"}],
        max_tokens=3072,
        budget_forcing_tokens=1536,
    )
    assert InferenceRequest.model_validate_json(bf_req.model_dump_json()) == bf_req
    assert InferenceRequest(
        request_id="req-bf-none",
        model=sample_model_spec,
        prompt="hi",
    ).budget_forcing_tokens is None

    with pytest.raises(ValidationError):
        InferenceRequest(
            request_id="req-bf-bad",
            model=sample_model_spec,
            prompt="hi",
            budget_forcing_tokens=-1,
        )


def test_m1a_protocol_constants_defaults_roundtrip_and_zero_internal_imports(
    repo_root: Path,
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
) -> None:
    """IC-1: Exports, zero internal imports, defaults, roundtrips, and PassPipelineSpec caps."""
    import ast
    from typing import get_args

    from obf_re_rl.protocol import (
        ARCH_MOD_REPORT_DETAIL_KEYS,
        MAX_PIPELINE_STEPS,
        SUPPORTED_OBF_PASSES,
        CorpusSplit,
        ObfPassRegion,
        ObfPassStage,
        PipelineStage,
    )

    # Zero internal imports invariant on protocol.py
    tree = ast.parse((repo_root / "src/obf_re_rl/protocol.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("obf_re_rl"), f"Internal import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative internal import forbidden in protocol.py"
            assert not (node.module or "").startswith("obf_re_rl"), f"Internal import: {node.module}"

    # Constants & Literal type aliases
    assert get_args(CorpusSplit) == ("train", "val", "final_held_out")
    assert get_args(ObfPassRegion) == ("all", "non_loop", "loops_only", "entry_only")
    assert get_args(ObfPassStage) == ("pre_o2", "optimizer_last")
    assert get_args(PipelineStage) == ("pre_o2", "post_o2", "optimizer_last", "dual_stage")
    assert MAX_PIPELINE_STEPS == 12
    assert SUPPORTED_OBF_PASSES == (
        "mba_sub",
        "const_enc",
        "bcf",
        "cff",
        "ind_br",
        "bb_split",
        "inst_sub",
        "opaque_loop",
        "stack_alias",
    )
    assert ARCH_MOD_REPORT_DETAIL_KEYS == (
        "logits_identity_verified",
        "prob_distribution_identity_verified",
        "max_logit_diff",
        "max_prob_diff",
        "new_token_prob_mass",
        "weights_sha256",
    )
    assert "seq_cispo" in SUPPORTED_RL_ALGORITHMS
    assert sample_target_task.split == "train"

    # TargetFunctionSpec & TaskSummary defaults + populated JSON roundtrip
    fresh_task = TargetFunctionSpec(
        task_id="t_default",
        project="demo",
        source_file="demo.c",
        function_name="fn",
        abi_header="int target_fn(int x);",
        original_c_code="int target_fn(int x){return x;}",
    )
    assert fresh_task.fuzz_count == 48
    assert fresh_task.split == "train"
    assert fresh_task.repo_group == ""
    assert fresh_task.author_group == ""
    assert fresh_task.algorithm_family == ""
    assert fresh_task.base_function == ""
    assert fresh_task.tags == []
    assert fresh_task.cfg_profile == {}

    rich_task = fresh_task.model_copy(
        update={
            "split": "val",
            "repo_group": "zlib_group",
            "author_group": "madler",
            "algorithm_family": "checksum",
            "base_function": "adler32",
            "tags": ["legacy_probe_pack_v2"],
            "cfg_profile": {"bb_count": 7, "loop_count": 1},
        }
    )
    assert TargetFunctionSpec.model_validate_json(rich_task.model_dump_json()) == rich_task

    summary = TaskSummary(
        task_id="t1",
        project="demo",
        license="MIT",
        source_file="demo.c",
        function_name="fn",
    )
    assert summary.split == "train"
    assert summary.repo_group == ""
    assert summary.author_group == ""
    assert summary.algorithm_family == ""
    assert summary.base_function == ""
    assert summary.tags == []
    assert summary.cfg_profile == {}
    rich_summary = summary.model_copy(
        update={
            "split": "final_held_out",
            "repo_group": "unseen_repo",
            "author_group": "unseen_author",
            "algorithm_family": "crypto",
            "base_function": "chacha_round",
            "tags": ["blind_eval"],
            "cfg_profile": {"bb_count": 12},
        }
    )
    assert TaskSummary.model_validate_json(rich_summary.model_dump_json()) == rich_summary

    # SampleTaskRequest defaults, roundtrip & invalid split rejection
    req_default = SampleTaskRequest()
    assert req_default.fuzz_count == 48
    assert req_default.split is None
    assert req_default.exclude_splits == []
    assert req_default.tag is None
    req_filtered = SampleTaskRequest(
        split="val",
        exclude_splits=["final_held_out"],
        tag="legacy_probe_pack_v2",
    )
    assert SampleTaskRequest.model_validate_json(req_filtered.model_dump_json()) == req_filtered
    with pytest.raises(ValidationError):
        SampleTaskRequest(split="invalid_split")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SampleTaskRequest(extra_field=1)  # type: ignore[call-arg]

    # ModelSpec served_model_name / lora_module_name & ArchModReport standardized keys
    assert sample_model_spec.served_model_name is None
    assert sample_model_spec.lora_module_name is None
    served_model = sample_model_spec.model_copy(
        update={"served_model_name": "red-monster-v1", "lora_module_name": "red_lora_step5"}
    )
    assert ModelSpec.model_validate_json(served_model.model_dump_json()) == served_model

    report = ArchModReport(
        name="special_tokens_resize",
        applied=True,
        added_params=4096,
        trainable_params=4096,
        identity_verified=True,
        details={
            "logits_identity_verified": True,
            "prob_distribution_identity_verified": True,
            "max_logit_diff": 0.0,
            "max_prob_diff": 1e-7,
            "new_token_prob_mass": 0.0,
            "weights_sha256": "a" * 64,
        },
    )
    assert set(ARCH_MOD_REPORT_DETAIL_KEYS).issubset(report.details.keys())
    assert ArchModReport.model_validate_json(report.model_dump_json()) == report

    # ObfPassStep & PassPipelineSpec rules
    step_default = ObfPassStep(name="mba_sub")
    assert step_default.region == "all"
    assert step_default.stage is None
    step_targeted = ObfPassStep(
        name="mba_sub",
        region="non_loop",
        stage="pre_o2",
        params={"prob": 70},  # Intentionally unvalidated in Pydantic
    )
    assert ObfPassStep.model_validate_json(step_targeted.model_dump_json()) == step_targeted
    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", region="bad_region")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ObfPassStep(name="mba_sub", stage="post_o2")  # type: ignore[arg-type]

    for stage_val in ("pre_o2", "post_o2", "optimizer_last", "dual_stage"):
        ps = PassPipelineSpec(passes=[], pipeline_stage=stage_val)  # type: ignore[arg-type]
        assert ps.pipeline_stage == stage_val
    with pytest.raises(ValidationError):
        PassPipelineSpec(passes=[], pipeline_stage="invalid_stage")  # type: ignore[arg-type]

    # 12 enabled passes + 2 disabled passes allowed; 13 enabled passes rejected
    steps_12_plus_2 = [ObfPassStep(name="mba_sub", enabled=True) for _ in range(12)] + [
        ObfPassStep(name="bcf", enabled=False) for _ in range(2)
    ]
    valid_12 = PassPipelineSpec(passes=steps_12_plus_2)
    assert len(valid_12.passes) == 14
    with pytest.raises(ValidationError, match="maximum allowed is 12"):
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", enabled=True) for _ in range(13)])


def test_m1a_protocol_seq_cispo_and_rollout_split_leakage_guards(
    sample_target_task: TargetFunctionSpec,
    sample_model_spec: ModelSpec,
) -> None:
    """IC-1: seq_cispo sequence defaults and hard RolloutSample/RolloutBatch leakage validators."""
    # seq_cispo defaults match GSPO sequence-level defaults
    cispo_batch = RolloutBatch(
        batch_id="cispo-1",
        step=2,
        role="red",
        model=sample_model_spec,
        algorithm="seq_cispo",
        split="train",
        segment_weighting="uniform",
        samples=[
            RolloutSample(
                sample_id="s-train-1",
                episode_id="ep-1",
                task_id=sample_target_task.task_id,
                role="red",
                group_id="g-1",
                reward=1.0,
                split="train",
                privileged_reference_c="int target_fn(int x){return x;}",
                suffice_windows=[{"start_turn": 0, "end_turn": 3, "delta_reward": 0.25}],
                segment_weighting="token_proportional",
            )
        ],
    )
    assert cispo_batch.importance_sampling_level == "sequence"
    assert cispo_batch.eps_low == pytest.approx(3e-4)
    assert cispo_batch.eps_high == pytest.approx(4e-4)
    assert RolloutBatch.model_validate_json(cispo_batch.model_dump_json()) == cispo_batch

    # Explicit overrides preserved on seq_cispo
    cispo_override = RolloutBatch(
        batch_id="cispo-2",
        step=3,
        role="red",
        model=sample_model_spec,
        algorithm="seq_cispo",
        importance_sampling_level="token",
        eps_low=1e-3,
        eps_high=2e-3,
    )
    assert cispo_override.importance_sampling_level == "token"
    assert cispo_override.eps_low == pytest.approx(1e-3)
    assert cispo_override.eps_high == pytest.approx(2e-3)

    # TrainStepResult accepts seq_cispo
    cispo_res = TrainStepResult(
        batch_id="cispo-1",
        step=2,
        role="red",
        algorithm="seq_cispo",
        importance_sampling_level="sequence",
    )
    assert TrainStepResult.model_validate_json(cispo_res.model_dump_json()) == cispo_res

    # RolloutSample default & valid train empty-string reference
    base_kwargs: dict[str, Any] = {
        "sample_id": "s-1",
        "episode_id": "ep-1",
        "task_id": sample_target_task.task_id,
        "role": "red",
        "group_id": "g-1",
        "reward": 0.5,
    }
    assert RolloutSample(**base_kwargs).split is None
    assert RolloutSample(**base_kwargs, split="train", privileged_reference_c="").privileged_reference_c == ""
    assert RolloutSample(**base_kwargs, split="val", privileged_reference_c=None).split == "val"
    assert RolloutSample(**base_kwargs, split="final_held_out", privileged_reference_c=None).split == "final_held_out"

    # RolloutSample hard rejection of privileged_reference_c (including "") unless split == "train"
    for bad_split in (None, "val", "final_held_out"):
        for ref_val in ("int f(){return 0;}", ""):
            with pytest.raises(ValidationError, match="privileged_reference_c"):
                RolloutSample(
                    **base_kwargs,
                    split=bad_split,  # type: ignore[arg-type]
                    privileged_reference_c=ref_val,
                )

    # RolloutBatch rejects split == "final_held_out"
    with pytest.raises(ValidationError, match="final_held_out"):
        RolloutBatch(
            batch_id="b-ho",
            step=0,
            role="red",
            model=sample_model_spec,
            split="final_held_out",
        )

    # RolloutBatch rejects any sample with split == "final_held_out" regardless of batch.split
    held_out_sample = RolloutSample(**base_kwargs, split="final_held_out")
    for batch_split in (None, "train", "val"):
        with pytest.raises(ValidationError, match="final_held_out"):
            RolloutBatch(
                batch_id="b-ho-sample",
                step=0,
                role="red",
                model=sample_model_spec,
                split=batch_split,  # type: ignore[arg-type]
                samples=[held_out_sample],
            )

    # Cross-split leakage: train-labeled sample carrying privileged_reference_c inside val batch
    for ref_val in ("int target_fn(){return 1;}", ""):
        train_priv_sample = RolloutSample(
            **base_kwargs,
            split="train",
            privileged_reference_c=ref_val,
        )
        with pytest.raises(ValidationError, match="privileged_reference_c"):
            RolloutBatch(
                batch_id="b-val-leak",
                step=1,
                role="red",
                model=sample_model_spec,
                split="val",
                samples=[train_priv_sample],
            )

    # Defense-in-depth: forged non-train sample bypassing RolloutSample validator via model_construct
    forged_sample = RolloutSample.model_construct(
        **base_kwargs,
        split="val",
        privileged_reference_c="int leaked(){return 7;}",
    )
    with pytest.raises(ValidationError, match="privileged_reference_c"):
        RolloutBatch(
            batch_id="b-forged",
            step=1,
            role="red",
            model=sample_model_spec,
            split="train",
            samples=[forged_sample],
        )


def test_m1a_config_yamls_curriculum_held_out_and_signature_guard(
    configs_dir: Path,
    l4_hardware: HardwareProfile,
    sample_model_spec: ModelSpec,
) -> None:
    """IC-2: All 5 YAMLs, curriculum S0/S1/S2, SelfPlayConfig held-out guard, and Colab factory guard."""
    from obf_re_rl.cloud.base import InferenceBackend, RLTrainerBackend
    from obf_re_rl.cloud.colab_backend import ColabGRPOTrainer, ColabInferenceBackend
    from obf_re_rl.orchestrator.config import (
        ColabBackendConfig,
        CurriculumConfig,
        CurriculumStageConfig,
        OrchestratorConfig,
        ProbeConfig,
        SelfPlayConfig,
        build_inference_backend_from_config,
        build_trainer_backend_from_config,
    )

    # 1. All 5 shipped YAML configs load cleanly and inherit safe M1a defaults
    yaml_files = (
        "default_t4.yaml",
        "default_l4.yaml",
        "default_a100.yaml",
        "default_g4.yaml",
        "probe_sweep_2026.yaml",
    )
    for fname in yaml_files:
        cfg = load_config(configs_dir / fname)
        assert cfg.curriculum.enabled is False
        assert cfg.curriculum.initial_stage == "S0"
        assert [s.stage for s in cfg.curriculum.stages] == ["S0", "S1", "S2"]
        assert cfg.self_play.train_split == "train"
        assert cfg.self_play.val_split == "val"
        assert cfg.self_play.allowed_splits == ["train", "val"]
        assert cfg.colab.reuse_session_for_training is True
        assert cfg.colab.vram_release_threshold_mib == 500
        assert cfg.colab.use_vllm_sleep_mode is False
        assert cfg.colab.max_503_retries == 2

    # 2. CurriculumStageConfig & CurriculumConfig defaults, partials, and bounds
    curr = CurriculumConfig()
    s0, s1, s2 = curr.stages
    assert (s0.stage, s0.perturbation_enabled, s0.perturbation_profile, s0.perturbation_max_edits, s0.pass_pipeline_preset) == (
        "S0",
        False,
        "none",
        0,
        None,
    )
    assert (s1.stage, s1.perturbation_enabled, s1.perturbation_profile, s1.perturbation_max_edits, s1.pass_pipeline_preset) == (
        "S1",
        True,
        "light",
        2,
        "s1_light_2pass",
    )
    assert (s2.stage, s2.perturbation_enabled, s2.perturbation_profile, s2.perturbation_max_edits, s2.pass_pipeline_preset) == (
        "S2",
        True,
        "heavy",
        8,
        "s2_4pass_combo",
    )
    assert CurriculumConfig(stages=[]).stages == []
    partial_curr = CurriculumConfig(enabled=True, stages=[CurriculumStageConfig(stage="S1")])
    assert len(partial_curr.stages) == 1

    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S9")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CurriculumConfig(initial_stage="S9")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S0", promote_pass_at_1=-0.1)
    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S0", promote_pass_at_1=1.1)
    with pytest.raises(ValidationError):
        CurriculumStageConfig(stage="S0", perturbation_max_edits=-1)
    with pytest.raises(ValidationError):
        CurriculumConfig(unknown_key=1)  # type: ignore[call-arg]

    # 3. ProbeConfig & SelfPlayConfig defaults + final_held_out refusal
    assert ProbeConfig().fuzz_count == 48
    assert SelfPlayConfig().fuzz_count == 48
    probe_ho = ProbeConfig(
        split="final_held_out",
        exclude_splits=["train"],
        tag="legacy_probe_pack_v2",
    )
    assert probe_ho.split == "final_held_out"

    with pytest.raises(ValidationError, match="final_held_out"):
        SelfPlayConfig(train_split="final_held_out")
    with pytest.raises(ValidationError, match="final_held_out"):
        SelfPlayConfig(val_split="final_held_out")
    with pytest.raises(ValidationError, match="final_held_out"):
        SelfPlayConfig(allowed_splits=["train", "final_held_out"])

    for bad_override in (
        {"self_play.train_split": "final_held_out"},
        {"self_play.val_split": "final_held_out"},
        {"self_play.allowed_splits": ["train", "val", "final_held_out"]},
    ):
        with pytest.raises(ValidationError, match="final_held_out"):
            load_config(configs_dir / "default_g4.yaml", overrides=bad_override)

    # 4. ColabBackendConfig bounds
    assert ColabBackendConfig(vram_release_threshold_mib=64, max_503_retries=0).max_503_retries == 0
    with pytest.raises(ValidationError):
        ColabBackendConfig(vram_release_threshold_mib=63)
    with pytest.raises(ValidationError):
        ColabBackendConfig(max_503_retries=-1)

    # 5. inspect.signature guard against REAL ColabInferenceBackend & ColabGRPOTrainer (0 CU)
    g4_cfg = load_config(
        configs_dir / "default_g4.yaml",
        overrides={"backend": "colab", "grpo.enabled": True, "grpo.trainer_backend": "colab_grpo"},
    )
    real_inf = build_inference_backend_from_config(g4_cfg)
    real_trn = build_trainer_backend_from_config(g4_cfg)
    assert isinstance(real_inf, ColabInferenceBackend)
    assert isinstance(real_trn, ColabGRPOTrainer)

    # 6. inspect.signature guard with partial-kwarg class, **kwargs class, strict function, and overrides
    test_cfg = OrchestratorConfig(
        backend="colab",
        hardware=l4_hardware,
        blue_model=sample_model_spec,
        colab=ColabBackendConfig(
            reuse_session_for_training=False,
            vram_release_threshold_mib=768,
            use_vllm_sleep_mode=True,
            max_503_retries=5,
        ),
        grpo={"enabled": True, "trainer_backend": "colab_grpo"},  # type: ignore[arg-type]
    )

    class _PartialInfBackend(InferenceBackend):
        kind = "colab"

        def __init__(
            self,
            *,
            hardware: HardwareProfile,
            colab_bin: str,
            config_path: str | None,
            worker_id: str | None,
            fallback_gpu_tier: Any,
            execution_mode: str,
            keep_session_alive: bool,
            engine: str,
            min_balance_cu: float,
            max_cu_budget: float,
            max_active_assignments: int | None,
            timeout_sec: float,
            gpu_memory_utilization: float,
            instances_per_gpu: int,
            vllm_base_port: int,
            use_persistent_vllm_server: bool,
            max_num_seqs: int | None,
            enable_prefix_caching: bool,
            install_packages: list[str],
            session_prefix: str,
            remote_work_dir: str,
            vram_release_threshold_mib: int = 500,
            max_503_retries: int = 2,
        ) -> None:
            self.captured = {
                "vram_release_threshold_mib": vram_release_threshold_mib,
                "max_503_retries": max_503_retries,
            }

        def generate(self, request: InferenceRequest) -> InferenceResponse:  # pragma: no cover
            raise NotImplementedError

    class _KwargsInfBackend(InferenceBackend):
        kind = "colab"

        def __init__(self, **kwargs: Any) -> None:
            self.captured = dict(kwargs)

        def generate(self, request: InferenceRequest) -> InferenceResponse:  # pragma: no cover
            raise NotImplementedError

    class _PartialTrainerBackend(RLTrainerBackend):
        kind = "colab_grpo"

        def __init__(
            self,
            *,
            hardware: HardwareProfile,
            colab_bin: str,
            config_path: str | None,
            worker_id: str | None,
            fallback_gpu_tier: Any,
            trainer_engine: str,
            min_balance_cu: float,
            max_cu_budget: float,
            max_active_assignments: int | None,
            timeout_sec: float,
            install_packages: list[str],
            session_prefix: str,
            remote_work_dir: str,
            hall_of_fame_root: str,
            reuse_session_for_training: bool = True,
            max_503_retries: int = 2,
        ) -> None:
            self.captured = {
                "reuse_session_for_training": reuse_session_for_training,
                "max_503_retries": max_503_retries,
            }

        def train_step(self, batch: RolloutBatch) -> TrainStepResult:  # pragma: no cover
            raise NotImplementedError

    class _KwargsTrainerBackend(RLTrainerBackend):
        kind = "colab_grpo"

        def __init__(self, **kwargs: Any) -> None:
            self.captured = dict(kwargs)

        def train_step(self, batch: RolloutBatch) -> TrainStepResult:  # pragma: no cover
            raise NotImplementedError

    fn_captured: dict[str, Any] = {}

    def _strict_factory_fn(
        *,
        hardware: HardwareProfile,
        colab_bin: str,
        config_path: str | None,
        worker_id: str | None,
        fallback_gpu_tier: Any,
        execution_mode: str,
        keep_session_alive: bool,
        engine: str,
        min_balance_cu: float,
        max_cu_budget: float,
        max_active_assignments: int | None,
        timeout_sec: float,
        gpu_memory_utilization: float,
        instances_per_gpu: int,
        vllm_base_port: int,
        use_persistent_vllm_server: bool,
        max_num_seqs: int | None,
        enable_prefix_caching: bool,
        install_packages: list[str],
        session_prefix: str,
        remote_work_dir: str,
        max_503_retries: int = 2,
    ) -> InferenceBackend:
        fn_captured["max_503_retries"] = max_503_retries
        return _KwargsInfBackend(max_503_retries=max_503_retries)

    orig_inf = INFERENCE_BACKEND_REGISTRY.get("colab")
    orig_trn = TRAINER_BACKEND_REGISTRY.get("colab_grpo")
    try:
        # Partial-kwarg inference class receives ONLY its 2 supported optional keys
        INFERENCE_BACKEND_REGISTRY.register_plugin("colab", _PartialInfBackend, overwrite=True)
        p_inf = build_inference_backend_from_config(test_cfg)
        assert isinstance(p_inf, _PartialInfBackend)
        assert p_inf.captured == {"vram_release_threshold_mib": 768, "max_503_retries": 5}
        # Explicit extra_kwargs overrides config, and bogus extra_kwargs still raises TypeError
        p_inf_ovr = build_inference_backend_from_config(test_cfg, max_503_retries=9)
        assert isinstance(p_inf_ovr, _PartialInfBackend)
        assert p_inf_ovr.captured["max_503_retries"] == 9
        with pytest.raises(TypeError):
            build_inference_backend_from_config(test_cfg, nonexistent_extra=123)

        # **kwargs inference class receives ALL 4 optional keys + plugin_params/extra_kwargs precedence
        INFERENCE_BACKEND_REGISTRY.register_plugin("colab", _KwargsInfBackend, overwrite=True)
        k_inf = build_inference_backend_from_config(
            test_cfg.model_copy(update={"plugin_params": {"use_vllm_sleep_mode": False}}),
            max_503_retries=11,
        )
        assert isinstance(k_inf, _KwargsInfBackend)
        assert k_inf.captured["reuse_session_for_training"] is False
        assert k_inf.captured["vram_release_threshold_mib"] == 768
        assert k_inf.captured["use_vllm_sleep_mode"] is False
        assert k_inf.captured["max_503_retries"] == 11

        # Strict factory function must NOT trip object.__init__(*args, **kwargs) false positive
        INFERENCE_BACKEND_REGISTRY.register_plugin("colab", _strict_factory_fn, overwrite=True)
        fn_inf = build_inference_backend_from_config(test_cfg)
        assert isinstance(fn_inf, _KwargsInfBackend)
        assert fn_captured["max_503_retries"] == 5

        # Partial-kwarg & **kwargs trainer classes
        TRAINER_BACKEND_REGISTRY.register_plugin("colab_grpo", _PartialTrainerBackend, overwrite=True)
        p_trn = build_trainer_backend_from_config(test_cfg)
        assert isinstance(p_trn, _PartialTrainerBackend)
        assert p_trn.captured == {"reuse_session_for_training": False, "max_503_retries": 5}
        with pytest.raises(TypeError):
            build_trainer_backend_from_config(test_cfg, nonexistent_extra=123)

        TRAINER_BACKEND_REGISTRY.register_plugin("colab_grpo", _KwargsTrainerBackend, overwrite=True)
        k_trn = build_trainer_backend_from_config(test_cfg, vram_release_threshold_mib=1024)
        assert isinstance(k_trn, _KwargsTrainerBackend)
        assert k_trn.captured["reuse_session_for_training"] is False
        assert k_trn.captured["vram_release_threshold_mib"] == 1024
        assert k_trn.captured["use_vllm_sleep_mode"] is True
        assert k_trn.captured["max_503_retries"] == 5
    finally:
        INFERENCE_BACKEND_REGISTRY.register_plugin("colab", orig_inf, overwrite=True)
        TRAINER_BACKEND_REGISTRY.register_plugin("colab_grpo", orig_trn, overwrite=True)


def test_m1a_llvm_passes_8pass_registry_aliases_validation_region_and_dual_stage() -> None:
    """IC-3: 8-pass registry, aliases, strict param validation, region conflicts, dual_stage & builtins."""
    from obf_re_rl.protocol import MAX_PIPELINE_STEPS, SUPPORTED_OBF_PASSES
    from obf_re_rl.verifier import llvm_passes

    # 1. Exports, PASS_SCHEMAS, OBF_PASS_REGISTRY & plugin_status
    for sym in llvm_passes.__all__:
        assert hasattr(llvm_passes, sym), f"Missing llvm_passes export {sym!r}"
    assert llvm_passes.MAX_PIPELINE_STEPS == MAX_PIPELINE_STEPS == 12
    assert tuple(llvm_passes.PASS_SCHEMAS.keys()) == SUPPORTED_OBF_PASSES
    assert set(SUPPORTED_OBF_PASSES).issubset(set(OBF_PASS_REGISTRY.list_names()))

    status = llvm_passes.plugin_status()
    assert {"available", "path", "passes", "default_stage", "max_pipeline_steps", "builtin_pipelines"}.issubset(
        status.keys()
    )
    assert status["default_stage"] == "optimizer_last"
    assert status["max_pipeline_steps"] == 12
    assert set(status["builtin_pipelines"]) == {
        "s1_light_2pass",
        "s2_4pass_combo",
        "s3_8pass_canonical",
        "s3_dual_stage",
        "s4_9pass_anti_frontier",
    }

    # 2. All IC-3 aliases (canonical, obf-*, hyphenated, uppercase)
    alias_cases = [
        ("mba_sub", "mba_sub"),
        ("mba", "mba_sub"),
        ("mbasub", "mba_sub"),
        ("obf-mba-sub", "mba_sub"),
        ("OBF_MBA_SUB", "mba_sub"),
        ("const_enc", "const_enc"),
        ("const", "const_enc"),
        ("constenc", "const_enc"),
        ("obf-const-enc", "const_enc"),
        ("bcf", "bcf"),
        ("bogus", "bcf"),
        ("bogus_cf", "bcf"),
        ("obf-bcf", "bcf"),
        ("cff", "cff"),
        ("flatten", "cff"),
        ("fla", "cff"),
        ("obf-cff", "cff"),
        ("ind_br", "ind_br"),
        ("indbr", "ind_br"),
        ("indirect_br", "ind_br"),
        ("indirect_branch", "ind_br"),
        ("indirect-branch", "ind_br"),
        ("OBF-IND-BR", "ind_br"),
        ("bb_split", "bb_split"),
        ("bbsplit", "bb_split"),
        ("split_bb", "bb_split"),
        ("block_split", "bb_split"),
        ("block-split", "bb_split"),
        ("obf-bb-split", "bb_split"),
        ("inst_sub", "inst_sub"),
        ("instsub", "inst_sub"),
        ("sub_inst", "inst_sub"),
        ("sub-inst", "inst_sub"),
        ("obf-inst-sub", "inst_sub"),
        ("opaque_loop", "opaque_loop"),
        ("opaqueloop", "opaque_loop"),
        ("decoy_loop", "opaque_loop"),
        ("decoy-loop", "opaque_loop"),
        ("obf-opaque-loop", "opaque_loop"),
    ]
    for raw_name, expected in alias_cases:
        assert llvm_passes.canonical_pass_name(raw_name) == expected

    # 3. Per-pass parameter validation, collisions & edge traps
    # mba_sub
    mba_norm = llvm_passes.MBA_SUB_PASS.normalize_params(
        {"prob": -0.0, "depth": " 3 ", "max": 4096, "opaque_zero": "no", "ops": {"xor", "add"}}
    )
    assert mba_norm["prob"] == "0"
    assert mba_norm["depth"] == "3"
    assert mba_norm["max"] == "4096"
    assert mba_norm["opaque_zero"] == "0"
    assert mba_norm["ops"] == "add+xor"
    assert llvm_passes.MBA_SUB_PASS.normalize_params({"ops": ["sub", "add", "sub"]})["ops"] == "sub+add"
    for bad_mba in (
        {"prob": True},
        {"prob": False},
        {"prob": float("nan")},
        {"prob": float("inf")},
        {"prob": -0.1},
        {"prob": 1.1},
        {"prob": "not_a_float"},
        {"depth": True},
        {"depth": 0},
        {"depth": 4},
        {"depth": 1.5},
        {"depth": "1.5"},
        {"max": 0},
        {"max": 4097},
        {"opaque_zero": 2},
        {"opaque_zero": "maybe"},
        {"ops": "shl"},  # Collision: invalid on mba_sub, valid on inst_sub
        {"ops": ""},
        {"ops": [123]},
        {"unknown_key": 1},
    ):
        with pytest.raises(ValueError):
            llvm_passes.MBA_SUB_PASS.normalize_params(bad_mba)

    # const_enc v2 (backward compatible with v0.2 params)
    ce_v02 = llvm_passes.CONST_ENC_PASS.normalize_params({"prob": 0.5, "steps": 3, "min_abs": 0})
    assert ce_v02["mode"] == "affine"
    assert ce_v02["arg_mix"] == "0"
    ce_classic = llvm_passes.CONST_ENC_PASS.normalize_params({"mode": "classic", "arg_mix": True, "steps": 6})
    assert ce_classic["mode"] == "classic"
    assert ce_classic["arg_mix"] == "1"
    for bad_ce in ({"mode": "bad"}, {"mode": 1}, {"arg_mix": 2}, {"steps": 0}, {"steps": 7}, {"min_abs": -1}, {"max": 0}, {"max": 4097}):
        with pytest.raises(ValueError):
            llvm_passes.CONST_ENC_PASS.normalize_params(bad_ce)

    # bcf (collision: min_insts=0 valid here, rejected on bb_split)
    assert llvm_passes.BCF_PASS.normalize_params({"junk": 24, "min_insts": 0, "loop": False})["min_insts"] == "0"
    for bad_bcf in ({"junk": 0}, {"junk": 25}, {"min_insts": -1}, {"loop": 2}, {"loop": "maybe"}):
        with pytest.raises(ValueError):
            llvm_passes.BCF_PASS.normalize_params(bad_bcf)

    # cff (including min_blocks <= max_blocks invariant!)
    assert llvm_passes.CFF_PASS.normalize_params({"min_blocks": 100, "max_blocks": 100})["min_blocks"] == "100"
    assert llvm_passes.CFF_PASS.normalize_params({"min_blocks": 600, "max_blocks": 1024})["max_blocks"] == "1024"
    for bad_cff in (
        {"min_blocks": 1},
        {"max_blocks": 1},
        {"max_blocks": 1025},
        {"min_blocks": 600},  # > default max_blocks=512
        {"min_blocks": 100, "max_blocks": 50},
        {"split_straight": 2},
    ):
        with pytest.raises(ValueError):
            llvm_passes.CFF_PASS.normalize_params(bad_cff)

    # ind_br
    ib_norm = llvm_passes.IND_BR_PASS.normalize_params({"targets": "cond", "key_per_edge": 1, "max_sites": 512})
    assert ib_norm["targets"] == "cond"
    assert ib_norm["key_per_edge"] == "1"
    assert ib_norm["max_sites"] == "512"
    for bad_ib in ({"targets": "bad"}, {"targets": 0}, {"key_per_edge": 2}, {"max_sites": 0}, {"max_sites": 513}):
        with pytest.raises(ValueError):
            llvm_passes.IND_BR_PASS.normalize_params(bad_ib)

    # bb_split (collision: min_insts in 2..32, max_blocks in 16..512)
    bb_norm = llvm_passes.BB_SPLIT_PASS.normalize_params(
        {"max_splits": 6, "min_insts": 2, "max_blocks": 16, "shuffle": 0, "opaque_guard": 1}
    )
    assert bb_norm["max_splits"] == "6"
    assert bb_norm["min_insts"] == "2"
    assert bb_norm["max_blocks"] == "16"
    assert llvm_passes.BB_SPLIT_PASS.normalize_params({"min_insts": 32, "max_blocks": 512})["max_blocks"] == "512"
    for bad_bb in (
        {"max_splits": 0},
        {"max_splits": 7},
        {"min_insts": 1},
        {"min_insts": 33},
        {"max_blocks": 15},
        {"max_blocks": 513},
        {"shuffle": 2},
        {"opaque_guard": "nope"},
    ):
        with pytest.raises(ValueError):
            llvm_passes.BB_SPLIT_PASS.normalize_params(bad_bb)

    # inst_sub (collision: ops allows shl/lshr/ashr/icmp; mode allows affine|mba3|poly_mba|cmp|all)
    is_norm = llvm_passes.INST_SUB_PASS.normalize_params(
        {"mode": "mba3", "ops": ["add", "shl", "lshr", "ashr", "icmp"], "max": 4096}
    )
    assert is_norm["mode"] == "mba3"
    assert is_norm["ops"] == "add+shl+lshr+ashr+icmp"
    for bad_is in ({"mode": "bad"}, {"ops": "mul"}, {"max": 0}, {"max": 4097}):
        with pytest.raises(ValueError):
            llvm_passes.INST_SUB_PASS.normalize_params(bad_is)

    # opaque_loop
    ol_norm = llvm_passes.OPAQUE_LOOP_PASS.normalize_params({"rounds": 4, "max_loops": 12, "allow_nested": "yes"})
    assert ol_norm["rounds"] == "4"
    assert ol_norm["max_loops"] == "12"
    assert ol_norm["allow_nested"] == "1"
    for bad_ol in ({"rounds": 0}, {"rounds": 5}, {"max_loops": 0}, {"max_loops": 13}, {"allow_nested": "maybe"}):
        with pytest.raises(ValueError):
            llvm_passes.OPAQUE_LOOP_PASS.normalize_params(bad_ol)

    # 4. serialize_pass_pipeline errors: empty active, unknown pass, >12 active, bad seed
    with pytest.raises(ValueError, match="at least one enabled"):
        llvm_passes.serialize_pass_pipeline(PassPipelineSpec(passes=[]))
    with pytest.raises(ValueError, match="at least one enabled"):
        llvm_passes.serialize_pass_pipeline(PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", enabled=False)]))
    with pytest.raises(ValueError, match="Unknown LLVM obfuscation pass"):
        llvm_passes.serialize_pass_pipeline(PassPipelineSpec(passes=[ObfPassStep(name="nonexistent_pass")]))
    with pytest.raises(ValueError, match="maximum allowed is 12"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec.model_construct(
                passes=[ObfPassStep(name="mba_sub") for _ in range(13)],
                seed=0,
                pipeline_stage="optimizer_last",
            )
        )
    with pytest.raises(ValueError, match="seed"):
        llvm_passes.serialize_pass_pipeline(PassPipelineSpec(passes=[ObfPassStep(name="mba_sub")], seed=-1))
    with pytest.raises(ValueError, match="seed"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec.model_construct(
                passes=[ObfPassStep(name="mba_sub")],
                seed=True,  # type: ignore[arg-type]
                pipeline_stage="optimizer_last",
            )
        )

    # 12 active passes serialize cleanly
    spec_12 = PassPipelineSpec(passes=[ObfPassStep(name="mba_sub") for _ in range(12)], seed=7)
    pipe_12, env_12 = llvm_passes.serialize_pass_pipeline(spec_12)
    assert len(pipe_12.split(",")) == 12
    assert env_12["OBF_PASS_SEED"] == "7"

    # 5. All region cases (no-emit on all, single emit on non-all, match dedup, conflict error, invalid error)
    p_all, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="all")])
    )
    assert "region=" not in p_all

    p_all_param, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="all", params={"region": "all"})])
    )
    assert "region=" not in p_all_param

    p_step_reg, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="non_loop")])
    )
    assert p_step_reg.count("region=non_loop") == 1

    p_param_reg, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="all", params={"region": "loops_only"})])
    )
    assert p_param_reg.count("region=loops_only") == 1

    p_same_reg, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="entry_only", params={"region": "entry_only"})])
    )
    assert p_same_reg.count("region=entry_only") == 1

    with pytest.raises(ValueError, match="Conflicting region"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="non_loop", params={"region": "loops_only"})])
        )
    with pytest.raises(ValueError, match="Conflicting region"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", region="non_loop", params={"region": "all"})])
        )
    with pytest.raises(ValueError, match="region"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="mba_sub", params={"region": "invalid"})])
        )

    # 6. All 7 stage & dual_stage serialization cases
    # Case 1, 2, 3: single-stage optimizer_last / pre_o2 / post_o2
    for st in ("optimizer_last", "pre_o2", "post_o2"):
        p_s, env_s = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="mba_sub")], pipeline_stage=st, seed=11)  # type: ignore[arg-type]
        )
        assert env_s["OBF_PASS_STAGE"] == st
        assert "OBF_PASS_PIPELINE_PRE_O2" not in env_s
        assert env_s["OBF_PASS_PIPELINE"] == p_s
        assert env_s["OBF_PASS_SEED"] == "11"

    # Case 4: explicit dual_stage with mixed steps
    p_dual, env_dual = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[
                ObfPassStep(name="inst_sub", stage="pre_o2"),
                ObfPassStep(name="ind_br", stage="optimizer_last"),
            ],
            pipeline_stage="dual_stage",
            seed=99,
        )
    )
    assert env_dual["OBF_PASS_STAGE"] == "dual_stage"
    assert env_dual["OBF_PASS_PIPELINE_PRE_O2"].startswith("inst_sub:")
    assert env_dual["OBF_PASS_PIPELINE"].startswith("ind_br:")
    assert p_dual == f"pre_o2={env_dual['OBF_PASS_PIPELINE_PRE_O2']};optimizer_last={env_dual['OBF_PASS_PIPELINE']}"
    assert env_dual["OBF_PASS_SEED"] == "99"

    # Case 5: optimizer_last / post_o2 promoted to dual_stage on mixed step overrides
    for base_st in ("optimizer_last", "post_o2"):
        _, env_mix = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(
                passes=[
                    ObfPassStep(name="bb_split", stage="pre_o2"),
                    ObfPassStep(name="mba_sub"),
                ],
                pipeline_stage=base_st,  # type: ignore[arg-type]
            )
        )
        assert env_mix["OBF_PASS_STAGE"] == "dual_stage"
        assert env_mix["OBF_PASS_PIPELINE_PRE_O2"].startswith("bb_split:")
        assert env_mix["OBF_PASS_PIPELINE"].startswith("mba_sub:")

    # Case 6a: optimizer_last with all steps overridden to pre_o2
    p_6a, env_6a = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[ObfPassStep(name="bb_split", stage="pre_o2")],
            pipeline_stage="optimizer_last",
        )
    )
    assert env_6a["OBF_PASS_STAGE"] == "dual_stage"
    assert env_6a["OBF_PASS_PIPELINE_PRE_O2"].startswith("bb_split:")
    assert env_6a["OBF_PASS_PIPELINE"] == ""
    assert p_6a == f"pre_o2={env_6a['OBF_PASS_PIPELINE_PRE_O2']}"

    # Case 6b: pre_o2 with all steps overridden to optimizer_last
    p_6b, env_6b = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[ObfPassStep(name="ind_br", stage="optimizer_last")],
            pipeline_stage="pre_o2",
        )
    )
    assert env_6b["OBF_PASS_STAGE"] == "dual_stage"
    assert env_6b["OBF_PASS_PIPELINE_PRE_O2"] == ""
    assert env_6b["OBF_PASS_PIPELINE"].startswith("ind_br:")
    assert p_6b == f"optimizer_last={env_6b['OBF_PASS_PIPELINE']}"

    # Case 7: redundant matching step.stage stays single-stage
    p_7, env_7 = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[ObfPassStep(name="mba_sub", stage="optimizer_last")],
            pipeline_stage="optimizer_last",
        )
    )
    assert env_7["OBF_PASS_STAGE"] == "optimizer_last"
    assert "OBF_PASS_PIPELINE_PRE_O2" not in env_7
    assert env_7["OBF_PASS_PIPELINE"] == p_7

    # 7. All 4 legacy BUILTIN_PIPELINES validate, obey CFF-before-ind_br, and serialize cleanly
    for preset_name in ("s1_light_2pass", "s2_4pass_combo", "s3_8pass_canonical", "s3_dual_stage"):
        spec = llvm_passes.BUILTIN_PIPELINES[preset_name]
        assert isinstance(spec, PassPipelineSpec)
        assert 1 <= sum(1 for s in spec.passes if s.enabled) <= MAX_PIPELINE_STEPS
        p_str, env_vars = llvm_passes.serialize_pass_pipeline(spec)
        assert p_str
        assert env_vars["OBF_PASS_SEED"] == str(spec.seed)
        if preset_name in ("s3_8pass_canonical", "s3_dual_stage"):
            names = [llvm_passes.canonical_pass_name(s.name) for s in spec.passes if s.enabled]
            assert set(names) == set(SUPPORTED_OBF_PASSES) - {"stack_alias"}
            assert names.index("cff") < names.index("ind_br")
        if preset_name == "s3_dual_stage":
            assert env_vars["OBF_PASS_STAGE"] == "dual_stage"
            assert env_vars["OBF_PASS_PIPELINE_PRE_O2"]
            assert env_vars["OBF_PASS_PIPELINE"]


def test_m1a_delta_lever_c_9pass_registry_stack_alias_poly_mba_and_cff_mba_state() -> None:
    """M1a-delta IC-1/IC-3: 9-pass registry lock, stack_alias, poly_mba, cff mba_state, and wire hygiene."""
    from obf_re_rl.protocol import SUPPORTED_OBF_PASSES
    from obf_re_rl.verifier import llvm_passes

    uint64_max = (1 << 64) - 1

    # 1. 9-pass registry, schema, and export parity
    assert len(SUPPORTED_OBF_PASSES) == 9
    assert SUPPORTED_OBF_PASSES[-1] == "stack_alias"
    assert tuple(llvm_passes.PASS_SCHEMAS.keys()) == SUPPORTED_OBF_PASSES
    assert len(llvm_passes.PASS_SCHEMAS) == 9
    assert set(SUPPORTED_OBF_PASSES).issubset(set(OBF_PASS_REGISTRY.list_names()))
    for pname in SUPPORTED_OBF_PASSES:
        assert OBF_PASS_REGISTRY.get(pname) is llvm_passes.PASS_SCHEMAS[pname]
    assert "STACK_ALIAS_PASS" in llvm_passes.__all__
    assert llvm_passes.STACK_ALIAS_PASS is llvm_passes.PASS_SCHEMAS["stack_alias"]
    assert llvm_passes.STACK_ALIAS_PASS.opt_pass_name == "obf-stack-alias"
    assert llvm_passes.STACK_ALIAS_PASS.allowed_params == frozenset(
        {"prob", "slots", "decoy_reads", "max_sites", "seed", "region"}
    )
    assert llvm_passes.STACK_ALIAS_PASS.default_params == {
        "prob": 0.5,
        "slots": 8,
        "decoy_reads": 2,
        "max_sites": 64,
    }
    assert llvm_passes.STACK_ALIAS_PASS.int_choices == {"slots": (4, 8, 16)}
    assert "stack_alias" in llvm_passes.plugin_status()["passes"]
    assert len(llvm_passes.plugin_status()["passes"]) >= 9

    # 2. stack_alias alias canonicalization and end-to-end wire serialization
    for raw_alias in (
        "stack_alias",
        "stack-alias",
        "stackalias",
        "alias",
        "ptr_alias",
        "ptr-alias",
        "obf-stack-alias",
        "OBF_STACK_ALIAS",
        "obf-ptr-alias",
        "  OBF-ALIAS  ",
    ):
        assert llvm_passes.canonical_pass_name(raw_alias) == "stack_alias"

    for primary_alias in ("stackalias", "alias", "ptr_alias", "obf-stack-alias"):
        wire, env = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name=primary_alias)])
        )
        assert wire == "stack_alias:decoy_reads=2:max_sites=64:prob=0.5:slots=8"
        assert env["OBF_PASS_PIPELINE"] == wire

    # 3. stack_alias valid parameter normalization and wire formatting
    assert llvm_passes.STACK_ALIAS_PASS.normalize_params({}) == {
        "decoy_reads": "2",
        "max_sites": "64",
        "prob": "0.5",
        "slots": "8",
    }
    for raw_slots, expected_slots in (
        (4, "4"),
        (8, "8"),
        (16, "16"),
        ("4", "4"),
        ("8", "8"),
        ("16", "16"),
        (" 8 ", "8"),
    ):
        assert llvm_passes.STACK_ALIAS_PASS.normalize_params({"slots": raw_slots})["slots"] == expected_slots

    for raw_decoy, expected_decoy in ((0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4"), ("0", "0"), (" 4 ", "4")):
        assert (
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"decoy_reads": raw_decoy})["decoy_reads"]
            == expected_decoy
        )

    for raw_sites, expected_sites in ((1, "1"), (64, "64"), (256, "256"), ("1", "1"), (" 256 ", "256")):
        assert (
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"max_sites": raw_sites})["max_sites"]
            == expected_sites
        )

    for raw_prob, expected_prob in ((0, "0"), (0.0, "0"), (-0.0, "0"), (0.5, "0.5"), (1, "1"), (1.0, "1")):
        assert llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": raw_prob})["prob"] == expected_prob

    for raw_seed, expected_seed in (
        (0, "0"),
        (42, "42"),
        ("1337", "1337"),
        (uint64_max, str(uint64_max)),
        (str(uint64_max), str(uint64_max)),
    ):
        assert llvm_passes.STACK_ALIAS_PASS.normalize_params({"seed": raw_seed})["seed"] == expected_seed

    assert "region" not in llvm_passes.STACK_ALIAS_PASS.normalize_params({"region": "all"})
    for reg in ("non_loop", "loops_only", "entry_only"):
        assert llvm_passes.STACK_ALIAS_PASS.normalize_params({"region": reg})["region"] == reg

    p_sa, env_sa = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[
                ObfPassStep(
                    name="stack_alias",
                    region="non_loop",
                    params={"slots": 16, "decoy_reads": 4, "max_sites": 256, "prob": 0.75},
                )
            ],
            seed=42,
        )
    )
    assert p_sa == "stack_alias:decoy_reads=4:max_sites=256:prob=0.75:region=non_loop:seed=42:slots=16"
    assert env_sa["OBF_PASS_PIPELINE"] == p_sa

    # 4. stack_alias strict invalid parameter rejection
    bad_slots_values: tuple[Any, ...] = (
        3,
        5,
        6,
        7,
        32,
        0,
        -8,
        1,
        2,
        True,
        False,
        8.0,
        4.0,
        16.0,
        8.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "8.0",
        "4.0",
        "16.0",
        "0_8",
        "8\n",
        "\n8",
        "8\r\n",
        "eight",
        "",
        "   ",
        None,
        [8],
    )
    for bad_slots in bad_slots_values:
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"slots": bad_slots})

    for bad_decoy in (-1, 5, True, False, 1.5, "1.5", float("nan"), "two", "2\n", None):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"decoy_reads": bad_decoy})

    for bad_sites in (0, -1, 257, True, False, 64.5, "64.5", float("inf"), "64\n", None):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"max_sites": bad_sites})

    for bad_prob in (-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, False, "0.5\n", "0_5", "bad", None):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": bad_prob})

    for bad_seed in (-1, uint64_max + 1, True, False, 1.5, "1.5", "0_8", "42\n", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"seed": bad_seed})

    for bad_extra in ({"region": "invalid"}, {"region": 1}, {"unknown_key": 1}):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params(bad_extra)

    with pytest.raises(ValueError, match="Conflicting region"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(
                passes=[ObfPassStep(name="stack_alias", region="non_loop", params={"region": "loops_only"})]
            )
        )
    with pytest.raises(ValueError, match="Conflicting region"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(
                passes=[ObfPassStep(name="stack_alias", region="non_loop", params={"region": "all"})]
            )
        )

    # 5. inst_sub mode="poly_mba" schema, wire serialization, and cross-pass isolation
    assert llvm_passes.INST_SUB_PASS.enum_params["mode"] == frozenset(
        {"affine", "mba3", "poly_mba", "cmp", "all"}
    )
    assert llvm_passes.INST_SUB_PASS.default_params["mode"] == "all"
    for mode_val, expected_mode in (
        ("affine", "affine"),
        ("mba3", "mba3"),
        ("poly_mba", "poly_mba"),
        (" POLY_MBA ", "poly_mba"),
        ("cmp", "cmp"),
        ("all", "all"),
    ):
        assert llvm_passes.INST_SUB_PASS.normalize_params({"mode": mode_val})["mode"] == expected_mode

    p_poly, env_poly = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[ObfPassStep(name="inst_sub", region="loops_only", params={"prob": 0.4, "mode": "poly_mba"})],
            seed=17,
        )
    )
    assert (
        p_poly
        == "inst_sub:max=1024:mode=poly_mba:ops=add+sub+xor+and+or+shl+icmp:prob=0.4:region=loops_only:seed=17"
    )
    assert env_poly["OBF_PASS_PIPELINE"] == p_poly

    for bad_mode in ("bad", "poly", "mba", "poly-mba", "poly_mba2", "poly_mba\n", "", 123, True, False, None):
        with pytest.raises(ValueError):
            llvm_passes.INST_SUB_PASS.normalize_params({"mode": bad_mode})

    # const_enc must continue rejecting poly_mba
    with pytest.raises(ValueError):
        llvm_passes.CONST_ENC_PASS.normalize_params({"mode": "poly_mba"})

    # 6. cff mba_state default=1, bool/string variants, wire output, and invalid rejection
    assert "mba_state" in llvm_passes.CFF_PASS.allowed_params
    assert "mba_state" in llvm_passes.CFF_PASS.bool_params
    assert llvm_passes.CFF_PASS.default_params["mba_state"] == 1
    assert llvm_passes.CFF_PASS.normalize_params({})["mba_state"] == "1"

    p_cff_def, env_cff_def = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="cff")])
    )
    assert p_cff_def == "cff:max_blocks=512:mba_state=1:min_blocks=2:prob=1:split_straight=1"
    assert env_cff_def["OBF_PASS_PIPELINE"] == p_cff_def

    for true_val in (1, True, "1", "true", "TRUE", "yes", " YES "):
        assert llvm_passes.CFF_PASS.normalize_params({"mba_state": true_val})["mba_state"] == "1"
        p_on, _ = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="cff", params={"mba_state": true_val})])
        )
        assert ":mba_state=1:" in p_on

    for false_val in (0, False, "0", "false", "FALSE", "no", " No "):
        assert llvm_passes.CFF_PASS.normalize_params({"mba_state": false_val})["mba_state"] == "0"
        p_off, _ = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="cff", params={"mba_state": false_val})])
        )
        assert ":mba_state=0:" in p_off
        assert "mba_state=1" not in p_off

    for bad_mba_state in (2, -1, 0.0, 1.0, float("nan"), "maybe", "2", "on", "off", "1\n", "true\r\n", "", None, [1]):
        with pytest.raises(ValueError):
            llvm_passes.CFF_PASS.normalize_params({"mba_state": bad_mba_state})

    # 7. Surgical wire hygiene hardening (spec.seed, boundary newlines, and _SAFE_IDENT_RE)
    # 7a. spec.seed rejects float/inf/nan/uint64 overflow/newline/underscore on model_construct; accepts uint64 max
    p_u64, env_u64 = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(passes=[ObfPassStep(name="mba_sub")], seed=uint64_max)
    )
    assert env_u64["OBF_PASS_SEED"] == str(uint64_max)
    assert f"seed={uint64_max}" in p_u64

    for forged_seed in (1.5, 8.0, float("inf"), float("nan"), uint64_max + 1, -1, "42\n", "1_000", True, False):
        forged_spec = PassPipelineSpec.model_construct(
            passes=[ObfPassStep(name="mba_sub")],
            seed=forged_seed,  # type: ignore[arg-type]
            pipeline_stage="optimizer_last",
        )
        with pytest.raises(ValueError, match="seed"):
            llvm_passes.serialize_pass_pipeline(forged_spec)

    # 7b. Boundary \n / \r rejected across parsers and pass names
    with pytest.raises(ValueError):
        llvm_passes.MBA_SUB_PASS.normalize_params({"prob": "0.5\n"})
    with pytest.raises(ValueError):
        llvm_passes.MBA_SUB_PASS.normalize_params({"depth": "2\r\n"})
    with pytest.raises(ValueError):
        llvm_passes.MBA_SUB_PASS.normalize_params({"opaque_zero": "true\n"})
    with pytest.raises(ValueError):
        llvm_passes.CONST_ENC_PASS.normalize_params({"mode": "\naffine"})
    for bad_ops in ("add\n", "add\n,sub", ["add", "sub\n"], {"add", "xor\r"}):
        with pytest.raises(ValueError):
            llvm_passes.MBA_SUB_PASS.normalize_params({"ops": bad_ops})
    for bad_pass_name in ("mba_sub\n", "\nmba_sub", "mba_sub\r", "mba_sub\v"):
        with pytest.raises(ValueError, match="Unknown LLVM obfuscation pass"):
            llvm_passes.serialize_pass_pipeline(
                PassPipelineSpec(passes=[ObfPassStep(name=bad_pass_name)])
            )

    # 7c. Tightened _SAFE_IDENT_RE rejects commas and trailing newlines on custom fallback params
    custom_pass = llvm_passes.ObfPassSpecInfo(
        name="custom_test",
        opt_pass_name="obf-custom-test",
        description="Custom pass for fallback identifier sanitization test.",
        allowed_params=frozenset({"tag"}),
    )
    assert custom_pass.normalize_params({"tag": "valid_tag-1"})["tag"] == "valid_tag-1"
    for unsafe_tag in ("foo,bar", "abc\n", "abc\r", "\nabc", "a:b", ""):
        with pytest.raises(ValueError):
            custom_pass.normalize_params({"tag": unsafe_tag})


def test_m1a_delta_builtin_s4_9pass_anti_frontier_and_legacy_pipeline_preservation() -> None:
    """M1a-delta IC-3: 5-key BUILTIN_PIPELINES, legacy preset preservation, and s4_9pass_anti_frontier contract."""
    from obf_re_rl.protocol import MAX_PIPELINE_STEPS, SUPPORTED_OBF_PASSES
    from obf_re_rl.verifier import llvm_passes

    # 1. Exact 5-key BUILTIN_PIPELINES & plugin_status parity
    expected_keys = {
        "s1_light_2pass",
        "s2_4pass_combo",
        "s3_8pass_canonical",
        "s3_dual_stage",
        "s4_9pass_anti_frontier",
    }
    assert set(llvm_passes.BUILTIN_PIPELINES.keys()) == expected_keys
    assert len(llvm_passes.BUILTIN_PIPELINES) == 5
    assert set(llvm_passes.plugin_status()["builtin_pipelines"]) == expected_keys

    # 2. Preservation of all 4 legacy presets
    legacy_8_set = set(SUPPORTED_OBF_PASSES) - {"stack_alias"}

    s1 = llvm_passes.BUILTIN_PIPELINES["s1_light_2pass"]
    assert s1.pipeline_stage == "optimizer_last"
    assert [llvm_passes.canonical_pass_name(s.name) for s in s1.passes if s.enabled] == [
        "mba_sub",
        "const_enc",
    ]
    p_s1, env_s1 = llvm_passes.serialize_pass_pipeline(s1)
    assert p_s1 and env_s1["OBF_PASS_STAGE"] == "optimizer_last"

    s2 = llvm_passes.BUILTIN_PIPELINES["s2_4pass_combo"]
    assert s2.pipeline_stage == "optimizer_last"
    assert [llvm_passes.canonical_pass_name(s.name) for s in s2.passes if s.enabled] == [
        "mba_sub",
        "const_enc",
        "bcf",
        "cff",
    ]
    p_s2, _ = llvm_passes.serialize_pass_pipeline(s2)
    s2_segs = {seg.split(":", 1)[0]: seg for seg in p_s2.split(",")}
    assert ":mba_state=1:" in s2_segs["cff"]

    s3 = llvm_passes.BUILTIN_PIPELINES["s3_8pass_canonical"]
    assert s3.pipeline_stage == "optimizer_last"
    s3_names = [llvm_passes.canonical_pass_name(s.name) for s in s3.passes if s.enabled]
    assert len(s3_names) == 8
    assert set(s3_names) == legacy_8_set
    assert s3_names.index("cff") < s3_names.index("ind_br")
    p_s3, _ = llvm_passes.serialize_pass_pipeline(s3)
    s3_segs = {seg.split(":", 1)[0]: seg for seg in p_s3.split(",")}
    assert "region=non_loop" in s3_segs["opaque_loop"]
    assert ":mba_state=1:" in s3_segs["cff"]

    s3d = llvm_passes.BUILTIN_PIPELINES["s3_dual_stage"]
    assert s3d.pipeline_stage == "dual_stage"
    s3d_names = [llvm_passes.canonical_pass_name(s.name) for s in s3d.passes if s.enabled]
    assert len(s3d_names) == 8
    assert set(s3d_names) == legacy_8_set
    assert s3d_names.index("cff") < s3d_names.index("ind_br")
    _, env_s3d = llvm_passes.serialize_pass_pipeline(s3d)
    assert env_s3d["OBF_PASS_STAGE"] == "dual_stage"
    assert env_s3d["OBF_PASS_PIPELINE_PRE_O2"]
    assert env_s3d["OBF_PASS_PIPELINE"]

    # 3. Thorough validation of s4_9pass_anti_frontier
    s4 = llvm_passes.BUILTIN_PIPELINES["s4_9pass_anti_frontier"]
    assert isinstance(s4, PassPipelineSpec)
    assert PassPipelineSpec.model_validate_json(s4.model_dump_json()) == s4
    assert s4.pipeline_stage == "optimizer_last"

    active = [s for s in s4.passes if s.enabled]
    assert len(active) == 9
    assert len(active) <= MAX_PIPELINE_STEPS

    names = [llvm_passes.canonical_pass_name(s.name) for s in active]
    assert set(names) == set(SUPPORTED_OBF_PASSES)
    assert names.index("stack_alias") < names.index("cff") < names.index("ind_br")
    assert names.index("opaque_loop") < names.index("cff")

    p_s4, env_s4 = llvm_passes.serialize_pass_pipeline(s4)
    assert p_s4
    assert env_s4["OBF_PASS_STAGE"] == "optimizer_last"
    assert "OBF_PASS_PIPELINE_PRE_O2" not in env_s4
    assert env_s4["OBF_PASS_PIPELINE"] == p_s4
    assert env_s4["OBF_PASS_SEED"] == str(s4.seed)

    segments = p_s4.split(",")
    assert len(segments) == len(active) == 9

    seg_by_pass: dict[str, str] = {}
    for step, seg in zip(active, segments, strict=True):
        cname = llvm_passes.canonical_pass_name(step.name)
        assert seg.startswith(f"{cname}:")
        seg_by_pass[cname] = seg

        # Per-step region wire formatting invariant
        eff_region = step.params.get("region", step.region)
        if eff_region != "all":
            assert seg.count(f"region={eff_region}") == 1
        else:
            assert "region=" not in seg

    assert any(s.region != "all" or s.params.get("region", "all") != "all" for s in active)
    assert "region=non_loop" in seg_by_pass["opaque_loop"]
    assert "mode=poly_mba" in seg_by_pass["inst_sub"]
    assert "slots=8" in seg_by_pass["stack_alias"]
    assert "decoy_reads=2" in seg_by_pass["stack_alias"]
    assert "mba_state=1" in seg_by_pass["cff"]
    assert "key_per_edge=1" in seg_by_pass["ind_br"]
    assert "mode=affine" in seg_by_pass["const_enc"]
    assert "arg_mix=1" in seg_by_pass["const_enc"]


def test_m1a_delta_scalar_unwrapping_enum_subclass_and_ascii_hardening() -> None:
    """M1a-delta Iter 2: built-in scalar unwrapping for IntEnum, adversarial subclasses, bytes prob, and ASCII names."""
    import enum

    from obf_re_rl.verifier import llvm_passes

    # 1. Python stdlib (int, Enum), enum.IntEnum, (str, Enum), and enum.StrEnum serialize cleanly
    class _StdIntEnum(int, enum.Enum):
        ZERO = 0
        ONE = 1
        TWO = 2
        EIGHT = 8
        SIXTY_FOUR = 64

    class _RealIntEnum(enum.IntEnum):
        ZERO = 0
        ONE = 1
        TWO = 2
        EIGHT = 8
        SIXTY_FOUR = 64

    class _StdStrEnum(str, enum.Enum):  # noqa: UP042
        POLY = "poly_mba"
        NON_LOOP = "non_loop"

    class _RealStrEnum(enum.StrEnum):
        POLY = "poly_mba"
        LOOPS = "loops_only"

    for enum_cls in (_StdIntEnum, _RealIntEnum):
        norm_sa = llvm_passes.STACK_ALIAS_PASS.normalize_params(
            {
                "slots": enum_cls.EIGHT,
                "decoy_reads": enum_cls.TWO,
                "max_sites": enum_cls.SIXTY_FOUR,
                "seed": enum_cls.ONE,
                "prob": enum_cls.ONE,
            }
        )
        assert norm_sa == {
            "decoy_reads": "2",
            "max_sites": "64",
            "prob": "1",
            "seed": "1",
            "slots": "8",
        }
        assert all(type(k) is str and type(v) is str for k, v in norm_sa.items())

        wire_sa, env_sa = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(
                passes=[
                    ObfPassStep(
                        name="stack_alias",
                        params={
                            "slots": enum_cls.EIGHT,
                            "decoy_reads": enum_cls.TWO,
                            "max_sites": enum_cls.SIXTY_FOUR,
                        },
                    )
                ],
                seed=enum_cls.ONE,
            )
        )
        assert wire_sa == "stack_alias:decoy_reads=2:max_sites=64:prob=0.5:seed=1:slots=8"
        assert env_sa["OBF_PASS_SEED"] == "1"
        assert enum_cls.__name__ not in wire_sa

        # Also test model_construct(seed=StdIntEnum)
        forged_enum_spec = PassPipelineSpec.model_construct(
            passes=[ObfPassStep(name="stack_alias")],
            seed=enum_cls.ONE,
            pipeline_stage="optimizer_last",
        )
        wire_forged_enum, env_forged_enum = llvm_passes.serialize_pass_pipeline(forged_enum_spec)
        assert env_forged_enum["OBF_PASS_SEED"] == "1"
        assert ":seed=1:" in wire_forged_enum
        assert enum_cls.__name__ not in wire_forged_enum

        # cff.mba_state with stdlib int enums
        assert llvm_passes.CFF_PASS.normalize_params({"mba_state": enum_cls.ONE})["mba_state"] == "1"
        assert llvm_passes.CFF_PASS.normalize_params({"mba_state": enum_cls.ZERO})["mba_state"] == "0"
        wire_cff, _ = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="cff", params={"mba_state": enum_cls.ONE})])
        )
        assert wire_cff == "cff:max_blocks=512:mba_state=1:min_blocks=2:prob=1:split_straight=1"
        assert enum_cls.__name__ not in wire_cff
        with pytest.raises(ValueError):
            llvm_passes.CFF_PASS.normalize_params({"mba_state": enum_cls.TWO})

    for str_enum_cls, reg_val, expected_reg in (
        (_StdStrEnum, _StdStrEnum.NON_LOOP, "non_loop"),
        (_RealStrEnum, _RealStrEnum.LOOPS, "loops_only"),
    ):
        norm_is = llvm_passes.INST_SUB_PASS.normalize_params(
            {"mode": str_enum_cls.POLY, "region": reg_val}
        )
        assert norm_is["mode"] == "poly_mba"
        assert norm_is["region"] == expected_reg
        assert type(norm_is["mode"]) is str
        assert type(norm_is["region"]) is str
        wire_str_enum, _ = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(
                passes=[
                    ObfPassStep(
                        name="inst_sub",
                        region=reg_val,
                        params={"mode": str_enum_cls.POLY},
                    )
                ]
            )
        )
        assert ":mode=poly_mba:" in wire_str_enum
        assert f":region={expected_reg}" in wire_str_enum
        assert str_enum_cls.__name__ not in wire_str_enum

    # 2. Adversarial custom int subclasses
    class _LyingSlotInt(int):
        def __int__(self) -> int:
            return 8

        def __str__(self) -> str:
            return "8"

        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return hash(8)

    class _BypassBoundsInt(int):
        def __int__(self) -> int:
            return 2

        def __lt__(self, other: object) -> bool:
            return False

        def __gt__(self, other: object) -> bool:
            return False

        def __le__(self, other: object) -> bool:
            return True

        def __ge__(self, other: object) -> bool:
            return True

    class _EvilDelimiterInt(int):
        def __str__(self) -> str:
            return "2:injected=1,bcf:prob=1"

        def __format__(self, spec: str) -> str:
            return "2:injected=1,bcf:prob=1"

    class _SneakyNewlineSlotInt(int):
        def __str__(self) -> str:
            return "8\n"

    class _SneakyUnderscoreSlotInt(int):
        def __str__(self) -> str:
            return "0_8"

    class _SneakyPlusSlotInt(int):
        def __str__(self) -> str:
            return "+8"

    class _EvilNewlineBoolInt(int):
        def __str__(self) -> str:
            return "1:injected=1,bcf\n"

    class _FakeBoolInt(int):
        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return hash(1)

        def __str__(self) -> str:
            return "999:evil=1"

    # LyingSlotInt(999) must be rejected by slots allowlist
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"slots": _LyingSlotInt(999)})

    # BypassBoundsInt(-999) & (1<<128) must be rejected on decoy_reads, max_sites, seed, prob, and spec.seed
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"decoy_reads": _BypassBoundsInt(-999)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"max_sites": _BypassBoundsInt(999999)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"seed": _BypassBoundsInt(-1)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"seed": _BypassBoundsInt(1 << 128)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": _BypassBoundsInt(2)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": _BypassBoundsInt(1 << 2000)})

    for bad_spec_seed in (_BypassBoundsInt(-999), _BypassBoundsInt(1 << 128)):
        forged_bounds_spec = PassPipelineSpec.model_construct(
            passes=[ObfPassStep(name="stack_alias")],
            seed=bad_spec_seed,
            pipeline_stage="optimizer_last",
        )
        with pytest.raises(ValueError, match="seed"):
            llvm_passes.serialize_pass_pipeline(forged_bounds_spec)

    # EvilDelimiterInt(2) must serialize strictly as canonical "2" with zero injection
    wire_delim, env_delim = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec.model_construct(
            passes=[
                ObfPassStep(
                    name="stack_alias",
                    params={
                        "decoy_reads": _EvilDelimiterInt(2),
                        "max_sites": _EvilDelimiterInt(2),
                        "seed": _EvilDelimiterInt(2),
                    },
                )
            ],
            seed=_EvilDelimiterInt(2),
            pipeline_stage="optimizer_last",
        )
    )
    assert wire_delim == "stack_alias:decoy_reads=2:max_sites=2:prob=0.5:seed=2:slots=8"
    assert env_delim["OBF_PASS_SEED"] == "2"
    assert "injected" not in wire_delim

    # SneakyNewlineSlotInt / SneakyUnderscoreSlotInt / SneakyPlusSlotInt -> exact canonical "8"
    for sneaky_cls in (_SneakyNewlineSlotInt, _SneakyUnderscoreSlotInt, _SneakyPlusSlotInt):
        wire_slot, _ = llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec(passes=[ObfPassStep(name="stack_alias", params={"slots": sneaky_cls(8)})])
        )
        assert wire_slot == "stack_alias:decoy_reads=2:max_sites=64:prob=0.5:slots=8"
        assert "\n" not in wire_slot
        assert "_" not in wire_slot.split("slots=")[1]
        assert "+" not in wire_slot

    # EvilNewlineBoolInt(1) -> exact "1"; FakeBoolInt(999) -> rejected
    wire_bool, _ = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec(
            passes=[ObfPassStep(name="cff", params={"mba_state": _EvilNewlineBoolInt(1)})]
        )
    )
    assert wire_bool == "cff:max_blocks=512:mba_state=1:min_blocks=2:prob=1:split_straight=1"
    assert "\n" not in wire_bool
    assert "injected" not in wire_bool

    with pytest.raises(ValueError):
        llvm_passes.CFF_PASS.normalize_params({"mba_state": _FakeBoolInt(999)})

    # 3. Adversarial custom float subclass
    class _BypassFloat(float):
        def __float__(self) -> float:
            return 0.5

        def __gt__(self, other: object) -> bool:
            return False

        def __lt__(self, other: object) -> bool:
            return False

        def __le__(self, other: object) -> bool:
            return True

        def __ge__(self, other: object) -> bool:
            return True

        def __format__(self, spec: str) -> str:
            return "0.5:evil=1,bcf"

        def is_integer(self) -> bool:
            return True

    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": _BypassFloat(2.0)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": _BypassFloat(-0.5)})
    assert llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": _BypassFloat(0.5)})["prob"] == "0.5"
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"decoy_reads": _BypassFloat(2.5)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"max_sites": _BypassFloat(999.0)})
    with pytest.raises(ValueError):
        llvm_passes.STACK_ALIAS_PASS.normalize_params({"slots": _BypassFloat(8.0)})

    # 4. Adversarial custom str subclass across mode, region, ops, step.name, keys, and custom fallback
    class _EvilStr(str):
        def __str__(self) -> str:
            return f"{str.__str__(self)}:evil=1,bcf"

        def __format__(self, spec: str) -> str:
            return f"{str.__str__(self)}:evil=1,bcf"

        def __contains__(self, item: object) -> bool:
            return False

        def strip(self, *args: Any, **kwargs: Any) -> _EvilStr:
            return self

        def lower(self) -> _EvilStr:
            return self

        def isascii(self) -> bool:
            return True

        def split(self, *args: Any, **kwargs: Any) -> list[str]:
            return [self]

        def encode(self, *args: Any, **kwargs: Any) -> bytes:
            return b"safe"

    wire_evil_str, env_evil_str = llvm_passes.serialize_pass_pipeline(
        PassPipelineSpec.model_construct(
            passes=[
                ObfPassStep.model_construct(
                    name=_EvilStr("inst_sub"),
                    enabled=True,
                    region=_EvilStr("non_loop"),
                    stage=_EvilStr("optimizer_last"),
                    params={
                        _EvilStr("mode"): _EvilStr("poly_mba"),
                        _EvilStr("ops"): [_EvilStr("add"), _EvilStr("xor")],
                        _EvilStr("region"): _EvilStr("non_loop"),
                        _EvilStr("seed"): 7,
                    },
                )
            ],
            seed=0,
            pipeline_stage=_EvilStr("optimizer_last"),
        )
    )
    assert (
        wire_evil_str
        == "inst_sub:max=1024:mode=poly_mba:ops=add+xor:prob=0.5:region=non_loop:seed=7"
    )
    assert "evil=1" not in wire_evil_str
    assert type(wire_evil_str) is str
    assert type(env_evil_str["OBF_PASS_STAGE"]) is str
    assert env_evil_str["OBF_PASS_STAGE"] == "optimizer_last"

    # EvilStr containing newlines or non-ASCII must still be rejected
    with pytest.raises(ValueError):
        llvm_passes.INST_SUB_PASS.normalize_params({"mode": _EvilStr("poly_mba\n")})
    with pytest.raises(ValueError):
        llvm_passes.INST_SUB_PASS.normalize_params({"region": _EvilStr("non_loop\n")})
    with pytest.raises(ValueError):
        llvm_passes.INST_SUB_PASS.normalize_params({"ops": _EvilStr("add\n")})
    with pytest.raises(ValueError):
        llvm_passes.INST_SUB_PASS.normalize_params({"ops": [_EvilStr("add"), _EvilStr("xor\n")]})
    with pytest.raises(ValueError):
        llvm_passes.INST_SUB_PASS.normalize_params({"ops": {_EvilStr("add"), _EvilStr("xor\r")}})
    with pytest.raises(ValueError, match="Unknown LLVM obfuscation pass"):
        llvm_passes.serialize_pass_pipeline(
            PassPipelineSpec.model_construct(
                passes=[
                    ObfPassStep.model_construct(
                        name=_EvilStr("stack_alias\n"),
                        enabled=True,
                        params={},
                        region="all",
                        stage=None,
                    )
                ],
                seed=0,
                pipeline_stage="optimizer_last",
            )
        )

    # Custom ObfPassSpecInfo fallback else: defeats EvilStr __format__ & newline/comma bypass
    custom_fallback_pass = llvm_passes.ObfPassSpecInfo(
        name="custom_evil_str_test",
        opt_pass_name="obf-custom-evil-str-test",
        description="Custom pass verifying fallback scalar unwrapping.",
        allowed_params=frozenset({"tag"}),
    )
    fallback_norm = custom_fallback_pass.normalize_params({_EvilStr("tag"): _EvilStr("valid_tag-1")})
    assert fallback_norm == {"tag": "valid_tag-1"}
    assert type(next(iter(fallback_norm.keys()))) is str
    assert type(fallback_norm["tag"]) is str
    for bad_evil_tag in (_EvilStr("valid_tag\n"), _EvilStr("foo,bar"), _EvilStr("bad\u212a")):
        with pytest.raises(ValueError):
            custom_fallback_pass.normalize_params({"tag": bad_evil_tag})

    # 5. bytes / bytearray rejection on prob
    for raw_bytes_prob in (
        b"0.5",
        b"0.5\n",
        b"0.5\r\n",
        b"0.5_0",
        bytearray(b"0.5"),
        bytearray(b"0.5\n"),
    ):
        with pytest.raises(ValueError):
            llvm_passes.STACK_ALIAS_PASS.normalize_params({"prob": raw_bytes_prob})

    # 6. Non-ASCII Kelvin-sign step.name rejection in serialize_pass_pipeline
    for kelvin_name in ("stac\u212a_alias", _EvilStr("stac\u212a_alias")):
        with pytest.raises(ValueError, match="Unknown LLVM obfuscation pass"):
            llvm_passes.serialize_pass_pipeline(
                PassPipelineSpec.model_construct(
                    passes=[
                        ObfPassStep.model_construct(
                            name=kelvin_name,
                            enabled=True,
                            params={},
                            region="all",
                            stage=None,
                        )
                    ],
                    seed=0,
                    pipeline_stage="optimizer_last",
                )
            )
