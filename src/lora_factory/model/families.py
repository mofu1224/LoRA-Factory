"""Base-model families supported by the pinned sd-scripts runtime.

LoRA Factory targets the base models that the illustration community treats as
high quality: SDXL derivatives (Illustrious-XL, NoobAI-XL epsilon and
v-prediction, Pony Diffusion V6 XL, Animagine XL), anime SD 1.x checkpoints,
FLUX.1 / Chroma, Stable Diffusion 3.5, Lumina Image 2.0 (Neta Lumina,
NetaYume Lumina) and Anima.  Every family maps to one unmodified sd-scripts
v0.11.1 entrypoint; this module keeps the per-family differences in one table
so planning, command construction, sampling, and the GUI cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ModelFamily(StrEnum):
    SD1 = "sd1"
    SDXL = "sdxl"
    SD3 = "sd3"
    FLUX = "flux"
    CHROMA = "chroma"
    LUMINA = "lumina"
    ANIMA = "anima"


class PredictionType(StrEnum):
    EPSILON = "epsilon"
    V_PREDICTION = "v_prediction"
    FLOW = "flow"


class ComponentRole(StrEnum):
    """Companion files a family may need besides the main checkpoint."""

    CLIP_L = "clip_l"
    CLIP_G = "clip_g"
    T5XXL = "t5xxl"
    AE = "ae"
    GEMMA2 = "gemma2"
    QWEN3 = "qwen3"
    VAE = "vae"


COMPONENT_LABELS: dict[ComponentRole, str] = {
    ComponentRole.CLIP_L: "CLIP-L text encoder",
    ComponentRole.CLIP_G: "CLIP-G text encoder",
    ComponentRole.T5XXL: "T5-XXL text encoder",
    ComponentRole.AE: "FLUX autoencoder (ae)",
    ComponentRole.GEMMA2: "Gemma 2 2B text encoder",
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
        return self.family not in {ModelFamily.SD1, ModelFamily.SDXL}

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


_FLUX_SWAP = (
    SwapStep(24 * 1024, 8),
    SwapStep(15 * 1024, 16),
    SwapStep(11 * 1024, 22),
    SwapStep(9 * 1024, 28),
)
_TRANSFORMER_2B_SWAP = (
    SwapStep(14 * 1024, 8),
    SwapStep(10 * 1024, 16),
)
_SD3_SWAP = (
    SwapStep(24 * 1024, 16),
    SwapStep(16 * 1024, 24),
    SwapStep(12 * 1024, 32),
)

FAMILY_SPECS: dict[ModelFamily, FamilySpec] = {
    ModelFamily.SD1: FamilySpec(
        family=ModelFamily.SD1,
        label="Stable Diffusion 1.x",
        examples="Anime SD 1.5 checkpoints",
        training_script="train_network.py",
        network_module="networks.lora",
        sampling_script="gen_img.py",
        resolution_candidates=(768, 640, 512),
        required_components=(),
        optional_components=(),
        trains_text_encoder=True,
        caches_text_encoder_outputs=False,
        supports_sdpa_flag=True,
        supports_no_half_vae=True,
        supports_fp8_base=False,
        fp8_below_free_mb=0,
        swap_ladder=(),
        base_vram_mb=3584,
        minimum_free_vram_mb=4096,
        extra_training_args=("--clip_skip=2",),
        default_unet_lr=None,
        sample_resolution=512,
        sample_steps=24,
        sample_cfg=7.0,
        batched_sampling=True,
    ),
    ModelFamily.SDXL: FamilySpec(
        family=ModelFamily.SDXL,
        label="SDXL",
        examples="Illustrious-XL, NoobAI-XL (ε / v-pred), Pony V6 XL, Animagine XL",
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
    ModelFamily.SD3: FamilySpec(
        family=ModelFamily.SD3,
        label="Stable Diffusion 3 / 3.5",
        examples="SD 3.5 Large / Medium",
        training_script="sd3_train_network.py",
        network_module="networks.lora_sd3",
        sampling_script="sd3_minimal_inference.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(),
        optional_components=(ComponentRole.CLIP_L, ComponentRole.CLIP_G, ComponentRole.T5XXL),
        trains_text_encoder=False,
        caches_text_encoder_outputs=True,
        supports_sdpa_flag=True,
        supports_no_half_vae=False,
        supports_fp8_base=True,
        fp8_below_free_mb=20 * 1024,
        swap_ladder=_SD3_SWAP,
        base_vram_mb=12288,
        minimum_free_vram_mb=8192,
        extra_training_args=("--weighting_scheme=uniform",),
        default_unet_lr=1e-4,
        sample_resolution=1024,
        sample_steps=28,
        sample_cfg=5.0,
        batched_sampling=False,
    ),
    ModelFamily.FLUX: FamilySpec(
        family=ModelFamily.FLUX,
        label="FLUX.1",
        examples="FLUX.1 dev and fine-tunes",
        training_script="flux_train_network.py",
        network_module="networks.lora_flux",
        sampling_script="flux_minimal_inference.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(ComponentRole.CLIP_L, ComponentRole.T5XXL, ComponentRole.AE),
        optional_components=(),
        trains_text_encoder=False,
        caches_text_encoder_outputs=True,
        supports_sdpa_flag=True,
        supports_no_half_vae=False,
        supports_fp8_base=True,
        fp8_below_free_mb=30 * 1024,
        swap_ladder=_FLUX_SWAP,
        base_vram_mb=16384,
        minimum_free_vram_mb=7680,
        extra_training_args=(
            "--guidance_scale=1.0",
            "--timestep_sampling=flux_shift",
            "--model_prediction_type=raw",
        ),
        default_unet_lr=1e-4,
        sample_resolution=1024,
        sample_steps=24,
        sample_cfg=1.0,
        batched_sampling=False,
    ),
    ModelFamily.CHROMA: FamilySpec(
        family=ModelFamily.CHROMA,
        label="Chroma",
        examples="Chroma1-Base / Chroma1-HD",
        training_script="flux_train_network.py",
        network_module="networks.lora_flux",
        sampling_script="flux_minimal_inference.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(ComponentRole.T5XXL, ComponentRole.AE),
        optional_components=(),
        trains_text_encoder=False,
        caches_text_encoder_outputs=True,
        supports_sdpa_flag=True,
        supports_no_half_vae=False,
        supports_fp8_base=True,
        fp8_below_free_mb=30 * 1024,
        swap_ladder=_FLUX_SWAP,
        base_vram_mb=15360,
        minimum_free_vram_mb=7680,
        extra_training_args=(
            "--model_type=chroma",
            "--guidance_scale=0.0",
            "--timestep_sampling=sigmoid",
            "--model_prediction_type=raw",
            "--apply_t5_attn_mask",
        ),
        default_unet_lr=1e-4,
        sample_resolution=1024,
        sample_steps=26,
        sample_cfg=4.0,
        batched_sampling=False,
    ),
    ModelFamily.LUMINA: FamilySpec(
        family=ModelFamily.LUMINA,
        label="Lumina Image 2.0",
        examples="Neta Lumina, NetaYume Lumina",
        training_script="lumina_train_network.py",
        network_module="networks.lora_lumina",
        sampling_script="lumina_minimal_inference.py",
        resolution_candidates=(1024, 896, 768),
        required_components=(ComponentRole.GEMMA2, ComponentRole.AE),
        optional_components=(),
        trains_text_encoder=False,
        caches_text_encoder_outputs=True,
        supports_sdpa_flag=False,
        supports_no_half_vae=False,
        supports_fp8_base=True,
        fp8_below_free_mb=10 * 1024,
        swap_ladder=_TRANSFORMER_2B_SWAP,
        base_vram_mb=10240,
        minimum_free_vram_mb=6144,
        extra_training_args=(
            "--timestep_sampling=nextdit_shift",
            "--discrete_flow_shift=6.0",
            "--model_prediction_type=raw",
            "--system_prompt=You are an assistant designed to generate high-quality images "
            "based on user prompts.",
        ),
        default_unet_lr=1e-4,
        sample_resolution=1024,
        sample_steps=30,
        sample_cfg=4.0,
        batched_sampling=False,
    ),
    ModelFamily.ANIMA: FamilySpec(
        family=ModelFamily.ANIMA,
        label="Anima",
        examples="Anima preview / base",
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


def family_spec(family: ModelFamily | str) -> FamilySpec:
    return FAMILY_SPECS[ModelFamily(family)]


def supported_family_summary() -> tuple[tuple[str, str], ...]:
    """Return ``(label, examples)`` pairs for help text and documentation."""

    return tuple((spec.label, spec.examples) for spec in FAMILY_SPECS.values())
