"""Multi-family base-model support: detection, planning, and trainer arguments."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from lora_factory.config.models import (
    AdvancedOverrides,
    DatasetStatistics,
    GpuCapability,
    ModelComponents,
    PresetKind,
    ProjectConfig,
    TrainingPlan,
)
from lora_factory.gpu.models import GpuBinding
from lora_factory.model import hashes
from lora_factory.model.compatibility import ModelCompatibility
from lora_factory.model.families import (
    FAMILY_SPECS,
    ComponentRole,
    ModelFamily,
    PredictionType,
    family_spec,
)
from lora_factory.model.inspector import inspect_base_model
from lora_factory.training import (
    ModelSelection,
    TrainingPlanningError,
    estimate_training_vram_mb,
    load_preset_profile,
    missing_components,
    plan_training,
    select_model,
)
from lora_factory.training.command_builder import build_sd_scripts_command

GPU_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_TENSOR = np.zeros((1,), dtype=np.float32)


def _checkpoint(path: Path, keys: tuple[str, ...], metadata: dict[str, str] | None = None) -> Path:
    save_file(dict.fromkeys(keys, _TENSOR), path, metadata=metadata)
    return path


SDXL_KEYS = (
    "model.diffusion_model.input_blocks.0.0.weight",
    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
)
ANIMA_KEYS = (
    "net.blocks.0.self_attn.q_proj.weight",
    "net.x_embedder.proj.1.weight",
    "net.llm_adapter.out_proj.weight",
)
# Layouts outside the SDXL + Anima scope; only detected to explain the rejection.
UNSUPPORTED_LAYOUTS = {
    "Stable Diffusion 1.x": (
        "model.diffusion_model.input_blocks.0.0.weight",
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight",
    ),
    "Stable Diffusion 2.x": (
        "model.diffusion_model.input_blocks.0.0.weight",
        "cond_stage_model.model.ln_final.weight",
    ),
    "Stable Diffusion 3 / 3.5": (
        "model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight",
        "model.diffusion_model.context_embedder.weight",
    ),
    "FLUX.1": ("double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight"),
    "Chroma": (
        "double_blocks.0.img_attn.qkv.weight",
        "single_blocks.0.linear1.weight",
        "distilled_guidance_layer.in_proj.weight",
    ),
    "Lumina Image 2.0": ("cap_embedder.1.weight", "context_refiner.0.attention.qkv.weight"),
}


@pytest.mark.parametrize(
    ("keys", "family"),
    [(SDXL_KEYS, ModelFamily.SDXL), (ANIMA_KEYS, ModelFamily.ANIMA)],
)
def test_family_is_detected_from_tensor_layout(
    tmp_path: Path, keys: tuple[str, ...], family: ModelFamily
) -> None:
    model = _checkpoint(tmp_path / "model.safetensors", keys, {"title": "base"})

    inspection = inspect_base_model(model, compute_hash=False)

    assert inspection.family is family
    assert inspection.supported
    assert inspection.is_sdxl is (family is ModelFamily.SDXL)
    assert inspection.sha256 == ""
    assert inspection.embedded_components == ()
    if family is ModelFamily.ANIMA:
        assert inspection.resolved_prediction is PredictionType.FLOW


@pytest.mark.parametrize(("label", "keys"), sorted(UNSUPPORTED_LAYOUTS.items()))
def test_out_of_scope_layouts_are_rejected_with_their_name(
    tmp_path: Path, label: str, keys: tuple[str, ...]
) -> None:
    inspection = inspect_base_model(
        _checkpoint(tmp_path / "other.safetensors", keys), compute_hash=False
    )

    assert inspection.family is None
    assert not inspection.supported
    assert inspection.compatibility is ModelCompatibility.UNSUPPORTED
    assert any(label in warning and "Anima" in warning for warning in inspection.warnings)


def test_noobai_v_prediction_marker_and_lineage(tmp_path: Path) -> None:
    model = _checkpoint(
        tmp_path / "noobaiXL.safetensors",
        (*SDXL_KEYS, "v_pred", "ztsnr"),
        {"modelspec.title": "NoobAI-XL"},
    )

    inspection = inspect_base_model(model, compute_hash=False)

    assert inspection.family is ModelFamily.SDXL
    assert inspection.v_prediction and inspection.zero_terminal_snr
    assert inspection.resolved_prediction is PredictionType.V_PREDICTION
    assert "NoobAI-XL" in inspection.lineage
    assert inspection.compatibility is ModelCompatibility.COMPATIBLE_WITH_WARNING


def test_illustrious_lineage_and_metadata_v_prediction(tmp_path: Path) -> None:
    model = _checkpoint(
        tmp_path / "Illustrious-XL-v2.0.safetensors",
        SDXL_KEYS,
        {"modelspec.prediction_type": "v"},
    )

    inspection = inspect_base_model(model, compute_hash=False)

    assert inspection.v_prediction
    assert inspection.possible_illustrious
    assert "Illustrious-XL" in inspection.lineage


def test_animagine_is_not_mistaken_for_anima_lineage(tmp_path: Path) -> None:
    animagine = inspect_base_model(
        _checkpoint(tmp_path / "animagine-xl-4.0.safetensors", SDXL_KEYS), compute_hash=False
    )
    anima = inspect_base_model(
        _checkpoint(tmp_path / "anima-base-v1.0.safetensors", ANIMA_KEYS), compute_hash=False
    )

    assert animagine.lineage == ("Animagine XL",)
    assert anima.lineage == ("Anima",)


def test_unknown_layout_names_the_supported_scope(tmp_path: Path) -> None:
    inspection = inspect_base_model(
        _checkpoint(tmp_path / "unknown.safetensors", ("some.weight",)), compute_hash=False
    )

    assert inspection.family is None
    assert any("SDXL" in warning and "Anima" in warning for warning in inspection.warnings)


def test_model_hash_is_memoized_until_the_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes.clear_hash_cache()
    model = _checkpoint(tmp_path / "base.safetensors", SDXL_KEYS)
    calls: list[Path] = []
    original = hashes.sha256_file

    def counting(path: Path, **kwargs: int) -> str:
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(hashes, "sha256_file", counting)

    first = inspect_base_model(model).sha256
    second = inspect_base_model(model).sha256
    assert first == second == original(model)
    assert len(calls) == 1

    _checkpoint(model, (*SDXL_KEYS, "extra.weight"))
    stat = model.stat()
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    third = inspect_base_model(model).sha256
    assert third != first
    assert len(calls) == 2


def _project(tmp_path: Path, **updates: object) -> ProjectConfig:
    values: dict[str, object] = {
        "project_id": "project",
        "lora_name": "Family LoRA",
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
        name="RTX 5070 Ti",
        total_vram_mb=16 * 1024,
        free_vram_mb=free_mb,
        capability_major=12,
        capability_minor=0,
        bf16_supported=True,
    )


STATISTICS = DatasetStatistics(
    accepted_count=20, short_side_p10=1000, short_side_median=1200, diversity_score=0.8
)


def test_anima_plan_caches_text_encoder_and_swaps_blocks_on_12_gb(tmp_path: Path) -> None:
    profile = load_preset_profile(PresetKind.CHARACTER)

    plan = plan_training(
        _project(tmp_path),
        STATISTICS,
        (_gpu(12 * 1024),),
        profile,
        available_optimizers=("AdamW8bit",),
        model=ModelSelection(family=ModelFamily.ANIMA, prediction=PredictionType.FLOW),
    )

    assert plan.model_family is ModelFamily.ANIMA
    assert plan.resolution == 1024
    assert plan.batch_size == 1
    assert not plan.train_text_encoder
    assert plan.cache_text_encoder_outputs and plan.cache_text_encoder_outputs_to_disk
    assert plan.cache_latents_to_disk
    assert not plan.shuffle_caption  # sd-scripts rejects shuffling with cached TE outputs
    assert not plan.fp8_base  # anima_train_network.py does not support --fp8_base
    assert plan.blocks_to_swap == 8
    assert not plan.no_half_vae
    assert not plan.sdpa
    assert plan.unet_lr == pytest.approx(1e-4)
    spec = family_spec(ModelFamily.ANIMA)
    assert spec.blocks_to_swap(9 * 1024) == 16
    assert spec.blocks_to_swap(16 * 1024) == 0


def test_anima_plan_refuses_gpus_below_the_swap_floor(tmp_path: Path) -> None:
    with pytest.raises(TrainingPlanningError, match="free VRAM"):
        plan_training(
            _project(tmp_path),
            STATISTICS,
            (_gpu(4 * 1024),),
            load_preset_profile(PresetKind.CHARACTER),
            model=ModelSelection(family=ModelFamily.ANIMA, prediction=PredictionType.FLOW),
        )


def test_sdxl_plan_rejects_resolutions_outside_the_scope(tmp_path: Path) -> None:
    profile = load_preset_profile(PresetKind.CHARACTER)
    plan = plan_training(_project(tmp_path), STATISTICS, (_gpu(16 * 1024),), profile)
    assert plan.model_family is ModelFamily.SDXL
    assert plan.resolution == 1024
    assert plan.train_text_encoder

    with pytest.raises(TrainingPlanningError, match="supports training resolutions"):
        plan_training(
            _project(tmp_path, advanced=AdvancedOverrides(resolution=512)),
            STATISTICS,
            (_gpu(16 * 1024),),
            profile,
        )


def test_v_prediction_selection_sets_plan_flags(tmp_path: Path) -> None:
    plan = plan_training(
        _project(tmp_path),
        STATISTICS,
        (_gpu(16 * 1024),),
        load_preset_profile(PresetKind.CHARACTER),
        model=ModelSelection(
            family=ModelFamily.SDXL,
            prediction=PredictionType.V_PREDICTION,
            zero_terminal_snr=True,
        ),
    )

    assert plan.v_parameterization and plan.zero_terminal_snr
    assert plan.provenance["v_parameterization"] == "model_inspection"


def test_select_model_honors_layout_and_never_relabels(tmp_path: Path) -> None:
    anima = inspect_base_model(
        _checkpoint(tmp_path / "anima.safetensors", ANIMA_KEYS), compute_hash=False
    )
    sdxl = inspect_base_model(
        _checkpoint(tmp_path / "sdxl.safetensors", SDXL_KEYS), compute_hash=False
    )
    flux = inspect_base_model(
        _checkpoint(tmp_path / "flux.safetensors", UNSUPPORTED_LAYOUTS["FLUX.1"]),
        compute_hash=False,
    )

    assert select_model(_project(tmp_path), anima).family is ModelFamily.ANIMA
    assert select_model(_project(tmp_path), anima).prediction is PredictionType.FLOW
    with pytest.raises(TrainingPlanningError, match="look like sdxl"):
        select_model(_project(tmp_path, model_family=ModelFamily.ANIMA), sdxl)
    with pytest.raises(TrainingPlanningError, match="look like anima"):
        select_model(_project(tmp_path, model_family=ModelFamily.SDXL), anima)
    forced = select_model(_project(tmp_path, prediction_type=PredictionType.V_PREDICTION), sdxl)
    assert forced.prediction is PredictionType.V_PREDICTION and forced.zero_terminal_snr
    with pytest.raises(TrainingPlanningError, match=r"FLUX\.1 is not supported"):
        select_model(_project(tmp_path), flux)
    with pytest.raises(TrainingPlanningError, match="not a supported SDXL"):
        select_model(_project(tmp_path), None)


def test_missing_components_requires_anima_encoder_and_vae(tmp_path: Path) -> None:
    anima = inspect_base_model(
        _checkpoint(tmp_path / "anima-base.safetensors", ANIMA_KEYS), compute_hash=False
    )
    selection = select_model(_project(tmp_path), anima)
    assert missing_components(_project(tmp_path), selection, anima) == (
        ComponentRole.QWEN3,
        ComponentRole.VAE,
    )
    qwen3 = tmp_path / "qwen_3_06b_base.safetensors"
    qwen3.write_bytes(b"x")
    project = _project(tmp_path, model_components=ModelComponents(qwen3=qwen3))
    assert missing_components(project, selection, anima) == (ComponentRole.VAE,)

    sdxl = inspect_base_model(_checkpoint(tmp_path / "sdxl.safetensors", SDXL_KEYS))
    sdxl_selection = select_model(_project(tmp_path), sdxl)
    assert missing_components(_project(tmp_path), sdxl_selection, sdxl) == ()


def test_project_files_with_empty_retired_component_roles_still_load(tmp_path: Path) -> None:
    legacy = {"clip_l": None, "t5xxl": None, "ae": None, "gemma2": None, "qwen3": None}

    assert ModelComponents.model_validate(legacy) == ModelComponents()
    with pytest.raises(ValueError, match="no longer supported"):
        ModelComponents.model_validate({"t5xxl": str(tmp_path / "t5.safetensors")})


def _plan(**updates: object) -> TrainingPlan:
    values: dict[str, object] = {
        "resolution": 1024,
        "batch_size": 1,
        "gradient_accumulation": 4,
        "repeats": 2,
        "epochs": 8,
        "estimated_steps": 80,
        "network_dim": 16,
        "network_alpha": 8,
        "unet_lr": 1e-4,
        "text_encoder_lr": 1e-5,
        "optimizer": "AdamW8bit",
        "precision": "bf16",
        "keep_tokens": 1,
        "validation_enabled": False,
        "training_gpu_uuid": GPU_UUID,
        "estimated_disk_mb": 512,
    }
    values.update(updates)
    return TrainingPlan.model_validate(values)


def _command_inputs(tmp_path: Path, script: str) -> dict[str, object]:
    sd_scripts = tmp_path / "sd-scripts"
    sd_scripts.mkdir(exist_ok=True)
    (sd_scripts / script).write_text("", encoding="utf-8")
    python = tmp_path / "python.exe"
    model = tmp_path / "base.safetensors"
    dataset = tmp_path / "dataset.toml"
    for path in (python, model, dataset):
        path.write_text("x", encoding="utf-8")
    binding = GpuBinding(
        uuid=GPU_UUID,
        physical_index=0,
        logical_index=0,
        environment={"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )
    return {
        "python_executable": python,
        "sd_scripts_root": sd_scripts,
        "pretrained_model": model,
        "dataset_config": dataset,
        "output_dir": tmp_path / "out",
        "output_name": "family_lora",
        "logging_dir": tmp_path / "logs",
        "binding": binding,
        "selected_gpu_uuids": (GPU_UUID,),
        "seed": 42,
    }


def test_anima_command_caches_text_encoder_and_swaps_blocks(tmp_path: Path) -> None:
    qwen3 = tmp_path / "qwen_3_06b_base.safetensors"
    vae = tmp_path / "qwen_image_vae.safetensors"
    for path in (qwen3, vae):
        path.write_text("x", encoding="utf-8")
    plan = _plan(
        model_family=ModelFamily.ANIMA,
        train_text_encoder=False,
        sdpa=False,
        cache_text_encoder_outputs=True,
        cache_text_encoder_outputs_to_disk=True,
        cache_latents_to_disk=True,
        blocks_to_swap=16,
        max_data_loader_workers=2,
        shuffle_caption=False,
    )

    command = build_sd_scripts_command(
        **_command_inputs(tmp_path, "anima_train_network.py"),  # type: ignore[arg-type]
        plan=plan,
        components=ModelComponents(qwen3=qwen3, vae=vae),
    )
    argv = command.argv

    assert argv[6].endswith("anima_train_network.py")
    assert f"--qwen3={qwen3}" in argv
    assert f"--vae={vae}" in argv
    assert "--network_module=networks.lora_anima" in argv
    assert "--network_train_unet_only" in argv
    assert not any(item.startswith("--text_encoder_lr") for item in argv)
    for flag in (
        "--timestep_sampling=sigmoid",
        "--discrete_flow_shift=1.0",
        "--qwen_image_vae_2d",
        "--vae_disable_cache",
        "--blocks_to_swap=16",
        "--cache_latents_to_disk",
        "--cache_text_encoder_outputs_to_disk",
        "--persistent_data_loader_workers",
    ):
        assert flag in argv
    for absent in ("--sdpa", "--fp8_base", "--no_half_vae", "--v_parameterization"):
        assert absent not in argv


def test_sdxl_v_prediction_command_and_component_rejection(tmp_path: Path) -> None:
    inputs = _command_inputs(tmp_path, "sdxl_train_network.py")
    command = build_sd_scripts_command(
        **inputs,  # type: ignore[arg-type]
        plan=_plan(v_parameterization=True, zero_terminal_snr=True),
    )
    assert "--v_parameterization" in command.argv
    assert "--zero_terminal_snr" in command.argv
    assert "--network_module=networks.lora" in command.argv
    assert any(item.startswith("--text_encoder_lr=") for item in command.argv)

    stray = tmp_path / "qwen3.safetensors"
    stray.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="does not use component"):
        build_sd_scripts_command(
            **inputs,  # type: ignore[arg-type]
            plan=_plan(),
            components=ModelComponents(qwen3=stray),
        )


def test_anima_rejects_v_prediction_in_the_command(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="v-parameterization is not valid for Anima"):
        build_sd_scripts_command(
            **_command_inputs(tmp_path, "anima_train_network.py"),  # type: ignore[arg-type]
            plan=_plan(model_family=ModelFamily.ANIMA, v_parameterization=True),
        )


def test_vram_estimate_drops_with_block_swap_and_sdxl_is_unchanged() -> None:
    assert (
        estimate_training_vram_mb(resolution=1024, batch_size=1, network_dim=32, precision="bf16")
        == 10240
    )
    full = estimate_training_vram_mb(
        resolution=1024,
        batch_size=1,
        network_dim=16,
        precision="bf16",
        model_family=ModelFamily.ANIMA,
    )
    reduced = estimate_training_vram_mb(
        resolution=1024,
        batch_size=1,
        network_dim=16,
        precision="bf16",
        model_family=ModelFamily.ANIMA,
        blocks_to_swap=16,
    )
    assert reduced < full
    assert reduced <= 12 * 1024


def test_every_family_spec_is_internally_consistent() -> None:
    assert set(FAMILY_SPECS) == {ModelFamily.SDXL, ModelFamily.ANIMA}
    for family, spec in FAMILY_SPECS.items():
        assert spec.family is family
        assert spec.training_script.endswith("_network.py")
        assert spec.network_module.startswith("networks.")
        assert not set(spec.required_components) & set(spec.optional_components)
        assert family_spec(family.value) is spec
        assert tuple(sorted(spec.resolution_candidates, reverse=True)) == (
            spec.resolution_candidates
        )
