"""Base-model families LoRA Factory trains.

The supported scope is deliberately narrow: **SDXL** checkpoints (with the
Illustrious-XL line, NoobAI-XL ε / v-prediction, Animagine XL and the SDXL base
model as the illustration targets) and **Anima** (CircleStone Labs' 2B
MiniTrainDIT).  Each family maps to one unmodified sd-scripts v0.11.1 entrypoint;
this module keeps the per-family differences in one table so planning, command
construction, sampling and the GUI cannot disagree.  Other layouts (SD 1.x/2.x,
SD3, FLUX.1, Chroma, Lumina) are recognised by the inspector only so that it can
explain why they are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ModelFamily(StrEnum):
    SDXL = "sdxl"
    ANIMA = "anima"


class PredictionType(StrEnum):
    EPSILON = "epsilon"
    V_PREDICTION = "v_prediction"
    FLOW = "flow"


class ComponentRole(StrEnum):
    """Companion files a family may need besides the main checkpoint.

    The value is also the sd-scripts option name (``--qwen3`` / ``--vae``).
    """

    QWEN3 = "qwen3"
    VAE = "vae"


COMPONENT_LABELS: dict[ComponentRole, str] = {
    ComponentRole.QWEN3: "Qwen3 0.6B text encoder",
    ComponentRole.VAE: "Qwen-Image VAE",
}


@dataclass(frozen=True, slots=True)
class SwapStep:
    """Use ``blocks_to_swap`` when live free VRAM is below ``below_free_mb``."""

    below_free_mb: int
    blocks_to_swap: int


@dataclass(frozen=True, slots=True)
class FamilySpec:
    """Static, auditable description of one base-model family."""

    family: ModelFamily
    label: str
    examples: str
    training_script: str
    network_module: str
    sampling_script: str
    resolution_candidates: tuple[int, ...]
    required_components: tuple[ComponentRole, ...]
    optional_components: tuple[ComponentRole, ...]
    trains_text_encoder: bool
    caches_text_encoder_outputs: bool
    supports_sdpa_flag: bool
    supports_no_half_vae: bool
    supports_fp8_base: bool
    fp8_below_free_mb: int
    swap_ladder: tuple[SwapStep, ...]
    base_vram_mb: int
    minimum_free_vram_mb: int
    extra_training_args: tuple[str, ...]
    default_unet_lr: float | None
    sample_resolution: int
    sample_steps: int
    sample_cfg: float
    batched_sampling: bool

    @property
    def flow_matching(self) -> bool:
        return self.family is not ModelFamily.SDXL

    @property
    def supports_v_prediction(self) -> bool:
        return self.family is ModelFamily.SDXL

    @property
    def doctor_module(self) -> str:
        return self.training_script.removesuffix(".py")

    def blocks_to_swap(self, free_vram_mb: int) -> int:
        """Return the smallest swap count that the free VRAM requires."""

        selected = 0
        for step in self.swap_ladder:
            if free_vram_mb < step.below_free_mb:
                selected = max(selected, step.blocks_to_swap)
        return selected


_TRANSFORMER_2B_SWAP = (
    SwapStep(14 * 1024, 8),
    SwapStep(10 * 1024, 16),
)

FAMILY_SPECS: dict[ModelFamily, FamilySpec] = {
    ModelFamily.SDXL: FamilySpec(
        family=ModelFamily.SDXL,
        label="SDXL",
        examples="Illustrious-XL, NoobAI-XL (ε / v-pred), Animagine XL, SDXL 1.0",
        training_script="sdxl_train_network.py",
        network_module="networks.lora",
        sampling_script="sdxl_gen_img.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(),
        optional_components=(),
        trains_text_encoder=True,
        caches_text_encoder_outputs=False,
        supports_sdpa_flag=True,
        supports_no_half_vae=True,
        supports_fp8_base=False,
        fp8_below_free_mb=0,
        swap_ladder=(),
        base_vram_mb=6144,
        minimum_free_vram_mb=6144,
        extra_training_args=(),
        default_unet_lr=None,
        sample_resolution=1024,
        sample_steps=24,
        sample_cfg=5.0,
        batched_sampling=True,
    ),
    ModelFamily.ANIMA: FamilySpec(
        family=ModelFamily.ANIMA,
        label="Anima",
        examples="Anima Base v1.0 (recommended for LoRA training)",
        training_script="anima_train_network.py",
        network_module="networks.lora_anima",
        sampling_script="anima_minimal_inference.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(ComponentRole.QWEN3, ComponentRole.VAE),
        optional_components=(),
        trains_text_encoder=False,
        caches_text_encoder_outputs=True,
        supports_sdpa_flag=False,
        supports_no_half_vae=False,
        supports_fp8_base=False,
        fp8_below_free_mb=0,
        swap_ladder=_TRANSFORMER_2B_SWAP,
        base_vram_mb=9216,
        minimum_free_vram_mb=6144,
        extra_training_args=(
            "--timestep_sampling=sigmoid",
            "--discrete_flow_shift=1.0",
            "--qwen_image_vae_2d",
            "--vae_chunk_size=64",
            "--vae_disable_cache",
        ),
        default_unet_lr=1e-4,
        sample_resolution=1024,
        sample_steps=30,
        sample_cfg=4.0,
        batched_sampling=False,
    ),
}

SUPPORTED_SCOPE_TEXT = "SDXL (Illustrious-XL, NoobAI-XL, Animagine XL, SDXL 1.0) and Anima"


def family_spec(family: ModelFamily | str) -> FamilySpec:
    return FAMILY_SPECS[ModelFamily(family)]


def supported_family_summary() -> tuple[tuple[str, str], ...]:
    """Return ``(label, examples)`` pairs for help text and documentation."""

    return tuple((spec.label, spec.examples) for spec in FAMILY_SPECS.values())
