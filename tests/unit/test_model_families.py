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


SD1_KEYS = (
    "model.diffusion_model.input_blocks.0.0.weight",
    "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight",
    "first_stage_model.encoder.conv_in.weight",
)
SDXL_KEYS = (
    "model.diffusion_model.input_blocks.0.0.weight",
    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
)
SD3_KEYS = (
    "model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight",
    "model.diffusion_model.context_embedder.weight",
    "text_encoders.clip_l.transformer.text_model.final_layer_norm.weight",
    "text_encoders.clip_g.transformer.text_model.final_layer_norm.weight",
    "text_encoders.t5xxl.transformer.encoder.final_layer_norm.weight",
)
FLUX_KEYS = ("double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight")
CHROMA_KEYS = (*FLUX_KEYS, "distilled_guidance_layer.in_proj.weight")
LUMINA_KEYS = (
    "cap_embedder.1.weight",
    "context_refiner.0.attention.qkv.weight",
    "noise_refiner.0.attention.qkv.weight",
)
ANIMA_KEYS = (
    "net.blocks.0.self_attn.q_proj.weight",
    "net.x_embedder.proj.1.weight",
    "net.llm_adapter.out_proj.weight",
)


@pytest.mark.parametrize(
    ("keys", "family"),
    [
        (SD1_KEYS, ModelFamily.SD1),
        (SDXL_KEYS, ModelFamily.SDXL),
        (SD3_KEYS, ModelFamily.SD3),
        (FLUX_KEYS, ModelFamily.FLUX),
        (CHROMA_KEYS, ModelFamily.CHROMA),
        (LUMINA_KEYS, ModelFamily.LUMINA),
        (ANIMA_KEYS, ModelFamily.ANIMA),
    ],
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
    if family not in {ModelFamily.SD1, ModelFamily.SDXL}:
        assert inspection.resolved_prediction is PredictionType.FLOW


def test_sd3_embedded_text_encoders_are_reported(tmp_path: Path) -> None:
    inspection = inspect_base_model(_checkpoint(tmp_path / "sd35.safetensors", SD3_KEYS))

    assert set(inspection.embedded_components) == {
        ComponentRole.CLIP_L,
        ComponentRole.CLIP_G,
        ComponentRole.T5XXL,
    }
    # SD3 must not be mistaken for SDXL although it embeds a clip_g encoder.
    assert not inspection.is_sdxl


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


def test_v_prediction_from_metadata_and_pony_lineage(tmp_path: Path) -> None:
    model = _checkpoint(
        tmp_path / "ponyDiffusionV6XL.safetensors",
        SDXL_KEYS,
        {"modelspec.prediction_type": "v"},
    )

    inspection = inspect_base_model(model, compute_hash=False)

    assert inspection.v_prediction
    assert "Pony Diffusion" in inspection.lineage


def test_sd2_and_unknown_layouts_are_rejected(tmp_path: Path) -> None:
    sd2 = _checkpoint(
        tmp_path / "sd2.safetensors",
        ("model.diffusion_model.input_blocks.0.0.weight", "cond_stage_model.model.ln_final.weight"),
    )
    unknown = _checkpoint(tmp_path / "unknown.safetensors", ("some.weight",))

    for path in (sd2, unknown):
        inspection = inspect_base_model(path, compute_hash=False)
        assert inspection.family is None
        assert not inspection.supported
        assert inspection.compatibility is ModelCompatibility.UNSUPPORTED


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


def test_flux_plan_caches_text_encoders_and_swaps_blocks_on_16_gb(tmp_path: Path) -> None:
    profile = load_preset_profile(PresetKind.CHARACTER)

    plan = plan_training(
        _project(tmp_path),
        STATISTICS,
        (_gpu(15 * 1024),),
        profile,
        available_optimizers=("AdamW8bit",),
        model=ModelSelection(family=ModelFamily.FLUX, prediction=PredictionType.FLOW),
    )

    assert plan.model_family is ModelFamily.FLUX
    assert plan.resolution == 1024
    assert plan.batch_size == 1
    assert not plan.train_text_encoder
    assert plan.cache_text_encoder_outputs and plan.cache_text_encoder_outputs_to_disk
    assert plan.cache_latents_to_disk
    assert not plan.shuffle_caption  # sd-scripts rejects shuffling with cached TE outputs
    assert plan.fp8_base
    assert plan.blocks_to_swap == 8
    assert not plan.no_half_vae
    assert plan.unet_lr == pytest.approx(1e-4)
    spec = family_spec(ModelFamily.FLUX)
    assert spec.blocks_to_swap(14 * 1024) == 16
    assert spec.blocks_to_swap(10 * 1024) == 22
    assert spec.blocks_to_swap(32 * 1024) == 0


def test_flux_plan_refuses_gpus_below_the_swap_floor(tmp_path: Path) -> None:
    with pytest.raises(TrainingPlanningError, match="free VRAM"):
        plan_training(
            _project(tmp_path),
            STATISTICS,
            (_gpu(6 * 1024),),
            load_preset_profile(PresetKind.CHARACTER),
            model=ModelSelection(family=ModelFamily.FLUX, prediction=PredictionType.FLOW),
        )


def test_sd1_plan_uses_sd1_resolutions_and_rejects_sdxl_only_sizes(tmp_path: Path) -> None:
    profile = load_preset_profile(PresetKind.CHARACTER)
    selection = ModelSelection(family=ModelFamily.SD1)

    plan = plan_training(
        _project(tmp_path), STATISTICS, (_gpu(12 * 1024),), profile, model=selection
    )
    assert plan.resolution == 768
    assert plan.train_text_encoder

    with pytest.raises(TrainingPlanningError, match="supports training resolutions"):
        plan_training(
            _project(tmp_path, advanced=AdvancedOverrides(resolution=1024)),
            STATISTICS,
            (_gpu(12 * 1024),),
            profile,
            model=selection,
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


def test_select_model_honors_layout_and_allows_only_flux_chroma_switch(tmp_path: Path) -> None:
    flux = inspect_base_model(
        _checkpoint(tmp_path / "flux.safetensors", FLUX_KEYS), compute_hash=False
    )
    sdxl = inspect_base_model(
        _checkpoint(tmp_path / "sdxl.safetensors", SDXL_KEYS), compute_hash=False
    )

    assert select_model(_project(tmp_path), flux).family is ModelFamily.FLUX
    chroma = select_model(_project(tmp_path, model_family=ModelFamily.CHROMA), flux)
    assert chroma.family is ModelFamily.CHROMA
    with pytest.raises(TrainingPlanningError, match="look like sdxl"):
        select_model(_project(tmp_path, model_family=ModelFamily.LUMINA), sdxl)
    forced = select_model(_project(tmp_path, prediction_type=PredictionType.V_PREDICTION), sdxl)
    assert forced.prediction is PredictionType.V_PREDICTION and forced.zero_terminal_snr
    with pytest.raises(TrainingPlanningError, match="could not be detected"):
        select_model(_project(tmp_path), None)


def test_missing_components_respects_embedded_and_provided_files(tmp_path: Path) -> None:
    lumina = inspect_base_model(
        _checkpoint(tmp_path / "neta-lumina.safetensors", LUMINA_KEYS), compute_hash=False
    )
    selection = select_model(_project(tmp_path), lumina)
    assert missing_components(_project(tmp_path), selection, lumina) == (
        ComponentRole.GEMMA2,
        ComponentRole.AE,
    )
    gemma = tmp_path / "gemma2.safetensors"
    gemma.write_bytes(b"x")
    project = _project(tmp_path, model_components=ModelComponents(gemma2=gemma))
    assert missing_components(project, selection, lumina) == (ComponentRole.AE,)

    sd3 = inspect_base_model(_checkpoint(tmp_path / "sd3.safetensors", SD3_KEYS))
    assert missing_components(_project(tmp_path), select_model(_project(tmp_path), sd3), sd3) == ()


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


def test_flux_command_uses_flux_entrypoint_components_and_memory_flags(tmp_path: Path) -> None:
    components = {}
    for role in (ComponentRole.CLIP_L, ComponentRole.T5XXL, ComponentRole.AE):
        path = tmp_path / f"{role.value}.safetensors"
        path.write_text("x", encoding="utf-8")
        components[role.value] = path
    plan = _plan(
        model_family=ModelFamily.FLUX,
        train_text_encoder=False,
        cache_text_encoder_outputs=True,
        cache_text_encoder_outputs_to_disk=True,
        cache_latents_to_disk=True,
        blocks_to_swap=16,
        fp8_base=True,
        max_data_loader_workers=2,
        shuffle_caption=False,
    )

    command = build_sd_scripts_command(
        **_command_inputs(tmp_path, "flux_train_network.py"),  # type: ignore[arg-type]
        plan=plan,
        components=ModelComponents.model_validate(components),
    )
    argv = command.argv

    assert argv[6].endswith("flux_train_network.py")
    assert "--network_module=networks.lora_flux" in argv
    assert "--network_train_unet_only" in argv
    assert not any(item.startswith("--text_encoder_lr") for item in argv)
    assert f"--clip_l={components['clip_l']}" in argv
    assert f"--t5xxl={components['t5xxl']}" in argv
    assert f"--ae={components['ae']}" in argv
    for flag in (
        "--timestep_sampling=flux_shift",
        "--model_prediction_type=raw",
        "--guidance_scale=1.0",
        "--fp8_base",
        "--blocks_to_swap=16",
        "--cache_latents_to_disk",
        "--cache_text_encoder_outputs_to_disk",
        "--persistent_data_loader_workers",
    ):
        assert flag in argv
    assert "--no_half_vae" not in argv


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

    stray = tmp_path / "t5.safetensors"
    stray.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="does not use component"):
        build_sd_scripts_command(
            **inputs,  # type: ignore[arg-type]
            plan=_plan(),
            components=ModelComponents(t5xxl=stray),
        )


def test_anima_command_uses_memory_saving_vae_options(tmp_path: Path) -> None:
    qwen3 = tmp_path / "qwen3.safetensors"
    vae = tmp_path / "qwen_image_vae.safetensors"
    for path in (qwen3, vae):
        path.write_text("x", encoding="utf-8")
    command = build_sd_scripts_command(
        **_command_inputs(tmp_path, "anima_train_network.py"),  # type: ignore[arg-type]
        plan=_plan(model_family=ModelFamily.ANIMA, train_text_encoder=False, sdpa=False),
        components=ModelComponents(qwen3=qwen3, vae=vae),
    )

    assert f"--qwen3={qwen3}" in command.argv
    assert f"--vae={vae}" in command.argv
    assert "--network_module=networks.lora_anima" in command.argv
    assert "--qwen_image_vae_2d" in command.argv
    assert "--vae_disable_cache" in command.argv
    assert "--sdpa" not in command.argv


def test_vram_estimate_drops_with_block_swap_and_fp8_and_sdxl_is_unchanged() -> None:
    assert (
        estimate_training_vram_mb(resolution=1024, batch_size=1, network_dim=32, precision="bf16")
        == 10240
    )
    full = estimate_training_vram_mb(
        resolution=1024,
        batch_size=1,
        network_dim=16,
        precision="bf16",
        model_family=ModelFamily.FLUX,
    )
    reduced = estimate_training_vram_mb(
        resolution=1024,
        batch_size=1,
        network_dim=16,
        precision="bf16",
        model_family=ModelFamily.FLUX,
        blocks_to_swap=16,
        fp8_base=True,
    )
    assert reduced < full
    assert reduced <= 12 * 1024


def test_every_family_spec_is_internally_consistent() -> None:
    for family, spec in FAMILY_SPECS.items():
        assert spec.family is family
        assert spec.training_script.endswith("_network.py")
        assert spec.network_module.startswith("networks.")
        assert not set(spec.required_components) & set(spec.optional_components)
        assert family_spec(family.value) is spec
        assert tuple(sorted(spec.resolution_candidates, reverse=True)) == (
            spec.resolution_candidates
        )
