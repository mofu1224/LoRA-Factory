"""The family registry is the only place that knows how base-model families differ.

These tests guard the extension point: a half-registered family is reported,
and the inspector, planner, VRAM estimate and sampler change behaviour when -
and only when - the spec changes.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from lora_factory.config.models import (
    DatasetStatistics,
    GpuCapability,
    ModelComponents,
    PresetKind,
    ProjectConfig,
)
from lora_factory.model.families import (
    COMPONENT_LABELS,
    FAMILY_SPECS,
    SUPPORTED_SCOPE_TEXT,
    BatchStep,
    ComponentRole,
    ModelFamily,
    PredictionType,
    ResolutionCap,
    SamplerStyle,
    TensorLayout,
    family_spec,
    family_spec_problems,
)
from lora_factory.model.inspector import inspect_base_model
from lora_factory.sampling.backend import SampleRequest
from lora_factory.sampling.sd_scripts_backend import SdScriptsSampler
from lora_factory.training import (
    ModelSelection,
    estimate_training_vram_mb,
    load_preset_profile,
    plan_training,
    select_model,
)

GPU_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def test_shipped_registry_is_complete_and_consistent() -> None:
    assert family_spec_problems() == []
    assert set(FAMILY_SPECS) == set(ModelFamily)
    assert set(COMPONENT_LABELS) == set(ComponentRole)
    assert set(ModelComponents.model_fields) == {role.value for role in ComponentRole}
    for spec in FAMILY_SPECS.values():
        assert spec.scope_label in SUPPORTED_SCOPE_TEXT


def test_scope_text_is_derived_from_the_registry() -> None:
    assert SUPPORTED_SCOPE_TEXT == (
        "SDXL (Illustrious-XL, NoobAI-XL, Animagine XL, SDXL 1.0) and Anima"
    )


_SDXL = FAMILY_SPECS[ModelFamily.SDXL]
_ANIMA = FAMILY_SPECS[ModelFamily.ANIMA]


@pytest.mark.parametrize(
    ("family", "broken", "message"),
    [
        (
            ModelFamily.SDXL,
            replace(_SDXL, prediction_types=(PredictionType.FLOW, PredictionType.EPSILON)),
            "flow matching cannot be combined",
        ),
        (ModelFamily.SDXL, replace(_SDXL, prediction_types=()), "non-empty"),
        (ModelFamily.SDXL, replace(_SDXL, family=ModelFamily.ANIMA), "spec.family is anima"),
        (ModelFamily.SDXL, replace(_SDXL, resolution_candidates=(2048,)), "resolution_candidates"),
        (
            ModelFamily.SDXL,
            replace(_SDXL, vram_resolution_caps=(ResolutionCap(1024, 640),)),
            "resolution caps",
        ),
        (
            ModelFamily.SDXL,
            replace(_SDXL, vram_by_resolution=((1024, 10240),)),
            "vram_by_resolution must cover",
        ),
        (
            ModelFamily.SDXL,
            replace(_SDXL, required_components=(ComponentRole.VAE,)),
            "gen_img sampling cannot pass required components",
        ),
        (
            ModelFamily.ANIMA,
            replace(_ANIMA, sampling_component_flags=((ComponentRole.VAE, "--vae"),)),
            "required components without a sampling option: qwen3",
        ),
        (ModelFamily.ANIMA, replace(_ANIMA, batched_sampling=True), "only gen_img"),
        (ModelFamily.ANIMA, replace(_ANIMA, sampling_checkpoint_flag=""), "checkpoint_flag"),
        (
            ModelFamily.ANIMA,
            replace(_ANIMA, optional_components=(ComponentRole.VAE,)),
            "both required and optional",
        ),
        (ModelFamily.ANIMA, replace(_ANIMA, training_script="anima"), ".py entrypoints"),
    ],
)
def test_inconsistent_family_specs_are_reported(
    family: ModelFamily, broken: object, message: str
) -> None:
    specs = {**FAMILY_SPECS, family: broken}

    problems = family_spec_problems(specs)  # type: ignore[arg-type]

    assert any(message in problem for problem in problems), problems


def test_a_missing_family_entry_is_reported() -> None:
    specs = {ModelFamily.SDXL: _SDXL}

    assert any("without a FamilySpec: anima" in problem for problem in family_spec_problems(specs))


# The consumers read the spec only --------------------------------------------------------


def _project(tmp_path: Path, **updates: object) -> ProjectConfig:
    values: dict[str, object] = {
        "project_id": "project",
        "lora_name": "Registry LoRA",
        "preset": PresetKind.CHARACTER,
        "trigger_token": "lftrigger",
        "base_model": tmp_path / "base.safetensors",
        "input_paths": (tmp_path / "images",),
        "selected_gpu_uuids": (GPU_UUID,),
        "output_root": tmp_path / "output",
    }
    values.update(updates)
    return ProjectConfig.model_validate(values)


def _gpu(free_mb: int) -> GpuCapability:
    return GpuCapability(
        uuid=GPU_UUID,
        index=0,
        name="RTX test",
        total_vram_mb=48 * 1024,
        free_vram_mb=free_mb,
        capability_major=12,
        capability_minor=0,
        bf16_supported=True,
    )


_STATISTICS = DatasetStatistics(
    accepted_count=20, short_side_p10=1000, short_side_median=1200, diversity_score=0.8
)


def test_planner_takes_resolution_and_batch_rules_from_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = load_preset_profile(PresetKind.CHARACTER)
    anima = ModelSelection(family=ModelFamily.ANIMA, prediction=PredictionType.FLOW)

    default = plan_training(
        _project(tmp_path), _STATISTICS, (_gpu(12 * 1024),), profile, model=anima
    )
    assert (default.resolution, default.batch_size) == (1024, 1)

    monkeypatch.setitem(
        FAMILY_SPECS,
        ModelFamily.ANIMA,
        replace(
            _ANIMA,
            vram_resolution_caps=(ResolutionCap(32 * 1024, 896),),
            batch_steps=(BatchStep(896, 8 * 1024, 3),),
        ),
    )
    changed = plan_training(
        _project(tmp_path), _STATISTICS, (_gpu(12 * 1024),), profile, model=anima
    )
    assert (changed.resolution, changed.batch_size) == (896, 3)


def test_vram_estimate_uses_the_spec_table_or_transformer_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def estimate(family: ModelFamily) -> int:
        return estimate_training_vram_mb(
            resolution=1024, batch_size=1, network_dim=16, precision="bf16", model_family=family
        )

    assert estimate(ModelFamily.SDXL) == 10240
    transformer = estimate(ModelFamily.ANIMA)
    monkeypatch.setitem(
        FAMILY_SPECS,
        ModelFamily.ANIMA,
        replace(_ANIMA, vram_by_resolution=((1024, 1234), (896, 1), (768, 1))),
    )
    assert estimate(ModelFamily.ANIMA) == 1234 != transformer


def test_prediction_rules_come_from_the_spec(tmp_path: Path) -> None:
    model = tmp_path / "anima.safetensors"
    save_file(
        {"net.llm_adapter.out_proj.weight": np.zeros((1,), dtype=np.float32)},
        model,
    )
    inspection = inspect_base_model(model, compute_hash=False)

    # A family with a single parameterisation ignores a stray user override.
    selection = select_model(
        _project(tmp_path, prediction_type=PredictionType.V_PREDICTION), inspection
    )
    assert selection.prediction is family_spec(ModelFamily.ANIMA).default_prediction
    assert not family_spec(ModelFamily.ANIMA).prediction_selectable
    assert family_spec(ModelFamily.SDXL).prediction_selectable


def test_detection_is_delegated_to_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "custom.safetensors"
    save_file({"custom_dit.blocks.0.weight": np.zeros((1,), dtype=np.float32)}, model)
    assert inspect_base_model(model, compute_hash=False).family is None

    def detect_custom(layout: TensorLayout) -> tuple[str, ...]:
        return ("custom DiT found",) if layout.has("custom_dit.") else ()

    monkeypatch.setitem(FAMILY_SPECS, ModelFamily.ANIMA, replace(_ANIMA, detect=detect_custom))
    inspection = inspect_base_model(model, compute_hash=False)

    assert inspection.family is ModelFamily.ANIMA
    assert "custom DiT found" in inspection.evidence
    assert inspection.resolved_prediction is PredictionType.FLOW


def test_minimal_inference_arguments_come_from_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        FAMILY_SPECS,
        ModelFamily.ANIMA,
        replace(
            _ANIMA,
            sampling_script="other_minimal_inference.py",
            sampling_checkpoint_flag="--model",
            sampling_component_flags=(
                (ComponentRole.QWEN3, "--te"),
                (ComponentRole.VAE, "--ae"),
            ),
            sampling_extra_args=("--flag",),
        ),
    )
    components = ModelComponents(qwen3=tmp_path / "te.safetensors", vae=tmp_path / "ae.st")
    sampler = SdScriptsSampler(
        python_executable=tmp_path / "python.exe",
        sd_scripts_root=tmp_path / "sd-scripts",
        commit="0" * 40,
        gpu_uuid=GPU_UUID,
        model_family=ModelFamily.ANIMA,
        components=components,
    )
    request = SampleRequest(
        checkpoint_id="epoch-1",
        checkpoint_path=tmp_path / "epoch-1.safetensors",
        base_model_path=tmp_path / "base.safetensors",
        prompt_id="portrait",
        prompt="token, portrait",
        seed=1,
        weight=1.0,
        width=1024,
        height=1024,
    )

    arguments = sampler.build_arguments(request, tmp_path / "out")

    assert sampler.spec.sampler is SamplerStyle.MINIMAL_INFERENCE
    assert arguments[1].endswith("other_minimal_inference.py")
    assert arguments[2:8] == [
        "--model",
        str(request.base_model_path),
        "--te",
        str(components.qwen3),
        "--ae",
        str(components.vae),
    ]
    assert arguments[-1] == "--flag"
