"""Base-model families LoRA Factory trains.

The supported scope is deliberately narrow: **SDXL** checkpoints (with the
Illustrious-XL line, NoobAI-XL ε / v-prediction, Animagine XL and the SDXL base
model as the illustration targets) and **Anima** (CircleStone Labs' 2B
MiniTrainDIT).  Each family maps to one unmodified sd-scripts v0.11.1 entrypoint.

This module is the single place that knows how families differ.  Detection,
prediction parameterisation, resolution and batch planning, VRAM estimates,
trainer arguments and sampler arguments are all declared in :data:`FAMILY_SPECS`;
the inspector, planner, batch probe, sampler and GUI only read the spec.  Adding
a family therefore means adding one :class:`ModelFamily` member and one
:class:`FamilySpec` entry (see ``docs/developer-guide.md``).  Downloadable
checkpoints of an existing family are data, not code: they live in
``resources/models/base_models.yaml``.

Other layouts (SD 1.x/2.x, SD3, FLUX.1, Chroma, Lumina) are recognised only so
that the inspector can explain why they are rejected.
"""

from __future__ import annotations

from collections.abc import Callable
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

    The value is also the sd-scripts training option name (``--qwen3`` /
    ``--vae``) and the field name in ``ModelComponents``.
    """

    QWEN3 = "qwen3"
    VAE = "vae"


COMPONENT_LABELS: dict[ComponentRole, str] = {
    ComponentRole.QWEN3: "Qwen3 0.6B text encoder",
    ComponentRole.VAE: "Qwen-Image VAE",
}

# Every value ``config.models.TrainingResolution`` accepts.
TRAINING_RESOLUTIONS: tuple[int, ...] = (512, 640, 768, 896, 1024)


class SamplerStyle(StrEnum):
    """Command-line shape of the family's sd-scripts sampling script."""

    # ``*_gen_img.py``: ``--ckpt``, ``--prompt``/``--from_file``, ``--network_*`` options.
    GEN_IMG = "gen_img"
    # ``*_minimal_inference.py``: one process per image, components passed as options.
    MINIMAL_INFERENCE = "minimal_inference"


# Tensor-layout detection ------------------------------------------------------------

_DIFFUSION_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.", "model.", "unet.")
_UNET_PREFIXES = ("model.diffusion_model.", "unet.", "diffusion_model.")


def _strip_prefix(key: str) -> str:
    for prefix in _DIFFUSION_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


@dataclass(frozen=True, slots=True)
class TensorLayout:
    """Lower-cased tensor names of one checkpoint, with matching helpers.

    ``keys`` keep their namespace (``model.diffusion_model.…``); ``stripped``
    drop the diffusion-model prefix so single-file and split checkpoints match
    the same markers.
    """

    keys: tuple[str, ...]
    stripped: tuple[str, ...]

    @classmethod
    def from_keys(cls, keys: tuple[str, ...]) -> TensorLayout:
        lowered = tuple(key.lower() for key in keys)
        return cls(keys=lowered, stripped=tuple(_strip_prefix(key) for key in lowered))

    def has(self, *markers: str) -> bool:
        """True when any key contains any marker."""

        return any(marker in key for key in self.keys for marker in markers)

    def has_stripped(self, *markers: str) -> bool:
        return any(marker in key for key in self.stripped for marker in markers)

    def has_prefix(self, *prefixes: str) -> bool:
        return any(key.startswith(prefixes) for key in self.keys)

    @property
    def has_unet(self) -> bool:
        return self.has_prefix(*_UNET_PREFIXES)


# A detector returns the evidence lines that identify the layout, or ``()``.
LayoutDetector = Callable[[TensorLayout], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class RejectedLayout:
    """A known layout outside the supported scope, named in the rejection message."""

    label: str
    detect: Callable[[TensorLayout], bool]


# Layouts with a distinct transformer architecture.  They are checked *before* the
# supported families because some of them also carry SDXL-like namespaces (SD3
# single files embed ``text_encoders.clip_g.``).
REJECTED_LAYOUTS: tuple[RejectedLayout, ...] = (
    RejectedLayout(
        "Stable Diffusion 3 / 3.5",
        lambda layout: (
            layout.has_stripped("joint_blocks.") and layout.has_stripped("context_embedder.")
        ),
    ),
    RejectedLayout(
        "Chroma",
        lambda layout: (
            layout.has_stripped("double_blocks.")
            and layout.has_stripped("single_blocks.")
            and layout.has_stripped("distilled_guidance_layer.")
        ),
    ),
    RejectedLayout(
        "FLUX.1",
        lambda layout: (
            layout.has_stripped("double_blocks.") and layout.has_stripped("single_blocks.")
        ),
    ),
    RejectedLayout(
        "Lumina Image 2.0",
        lambda layout: (
            layout.has_stripped("cap_embedder.") and layout.has_stripped("context_refiner.")
        ),
    ),
)

# UNet layouts checked *after* the supported families: diffusers-format SDXL also
# has ``text_encoder.``, so SD 1.x must only match once SDXL has been ruled out.
REJECTED_FALLBACK_LAYOUTS: tuple[RejectedLayout, ...] = (
    RejectedLayout(
        "Stable Diffusion 1.x",
        lambda layout: (
            layout.has_unet and layout.has("cond_stage_model.transformer.", "text_encoder.")
        ),
    ),
    RejectedLayout(
        "Stable Diffusion 2.x",
        lambda layout: layout.has_unet and layout.has("cond_stage_model.model."),
    ),
)


def _detect_sdxl(layout: TensorLayout) -> tuple[str, ...]:
    if layout.has_unet and layout.has(
        "conditioner.embedders.1.", "text_encoder_2.", "text_encoders.clip_g."
    ):
        return (
            "UNet/diffusion model tensor namespace found",
            "SDXL second text encoder tensor namespace found",
        )
    return ()


def _detect_anima(layout: TensorLayout) -> tuple[str, ...]:
    if layout.has_stripped("llm_adapter.") or (
        layout.has_stripped("adaln_modulation_self_attn") and layout.has_stripped("x_embedder.")
    ):
        return ("MiniTrainDIT blocks with LLM adapter found (Anima)",)
    return ()


# Planning tables --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SwapStep:
    """Use ``blocks_to_swap`` when live free VRAM is below ``below_free_mb``."""

    below_free_mb: int
    blocks_to_swap: int


@dataclass(frozen=True, slots=True)
class ResolutionCap:
    """Cap the automatic resolution at ``resolution`` when free VRAM is below the limit."""

    below_free_mb: int
    resolution: int


@dataclass(frozen=True, slots=True)
class BatchStep:
    """Batch size ``batch_size`` for resolutions up to ``max_resolution``.

    Steps for the same bucket are tried in declaration order; the first whose
    ``min_free_mb`` is met wins, otherwise the batch size is one.
    """

    max_resolution: int
    min_free_mb: int
    batch_size: int


@dataclass(frozen=True, slots=True)
class FamilySpec:
    """Static, auditable description of one base-model family."""

    family: ModelFamily
    label: str
    examples: str
    # Shown in "LoRA Factory trains …" messages.
    scope_label: str
    # Shown when no supported layout matched ("…the {layout_description}…").
    layout_description: str
    detect: LayoutDetector
    # First entry is the default; FLOW must stand alone.
    prediction_types: tuple[PredictionType, ...]
    training_script: str
    network_module: str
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
    # Planner: the preset profile's resolution list applies only when True.
    resolution_from_profile: bool
    vram_resolution_caps: tuple[ResolutionCap, ...]
    # Cap the resolution at this value when network_dim >= HIGH_RANK_DIM (None: no cap).
    high_rank_resolution_cap: int | None
    batch_steps: tuple[BatchStep, ...]
    # Halve the automatic batch size for ranks above 32.
    batch_scales_with_rank: bool
    # Measured base reservation per resolution; empty uses the transformer estimate.
    vram_by_resolution: tuple[tuple[int, int], ...]
    # Sampling.
    sampler: SamplerStyle
    sampling_script: str
    sample_resolution: int
    sample_steps: int
    sample_cfg: float
    batched_sampling: bool
    # GEN_IMG only: script (and its extra options) used for v-prediction checkpoints.
    v_prediction_sampling_script: str = ""
    v_prediction_sampling_args: tuple[str, ...] = ()
    # MINIMAL_INFERENCE only.
    sampling_checkpoint_flag: str = ""
    sampling_component_flags: tuple[tuple[ComponentRole, str], ...] = ()
    sampling_extra_args: tuple[str, ...] = ()

    @property
    def default_prediction(self) -> PredictionType:
        return self.prediction_types[0]

    @property
    def flow_matching(self) -> bool:
        return PredictionType.FLOW in self.prediction_types

    @property
    def supports_v_prediction(self) -> bool:
        return PredictionType.V_PREDICTION in self.prediction_types

    @property
    def prediction_selectable(self) -> bool:
        """True when the user (or the inspector) may choose among several parameterisations."""

        return len(self.prediction_types) > 1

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

    def resolution_cap(self, free_vram_mb: int, network_dim: int) -> int:
        """Largest automatic training resolution the live free VRAM allows."""

        cap = max(self.resolution_candidates)
        for step in self.vram_resolution_caps:
            if free_vram_mb < step.below_free_mb:
                cap = min(cap, step.resolution)
        if self.high_rank_resolution_cap is not None and network_dim >= HIGH_RANK_DIM:
            cap = min(cap, self.high_rank_resolution_cap)
        return cap

    def batch_size(self, resolution: int, free_vram_mb: int, network_dim: int) -> int:
        """Automatic batch size before the live probe confirms it."""

        buckets = sorted({step.max_resolution for step in self.batch_steps})
        bucket = next((value for value in buckets if resolution <= value), None)
        batch = next(
            (
                step.batch_size
                for step in self.batch_steps
                if step.max_resolution == bucket and free_vram_mb >= step.min_free_mb
            ),
            1,
        )
        if self.batch_scales_with_rank and network_dim > 32:
            batch //= 2
        return max(1, batch)

    def base_reservation_mb(
        self, resolution: int, *, blocks_to_swap: int = 0, fp8_base: bool = False
    ) -> int:
        """Conservative VRAM reservation for batch one at ``resolution``."""

        if self.vram_by_resolution:
            table = dict(self.vram_by_resolution)
            if resolution not in table:
                raise ValueError(f"{self.label} has no VRAM estimate for {resolution}px")
            return table[resolution]
        pixel_scale = (resolution * resolution) / (1024 * 1024)
        activation = round(self.base_vram_mb * 0.35 * pixel_scale)
        weights = self.base_vram_mb - round(self.base_vram_mb * 0.35)
        if fp8_base:
            weights //= 2
        # Each swapped block moves a slice of the weights to system RAM.
        weights = max(weights // 4, weights - blocks_to_swap * 256)
        return max(self.minimum_free_vram_mb // 2, weights + activation)


HIGH_RANK_DIM = 64

_TRANSFORMER_2B_SWAP = (
    SwapStep(14 * 1024, 8),
    SwapStep(10 * 1024, 16),
)

FAMILY_SPECS: dict[ModelFamily, FamilySpec] = {
    ModelFamily.SDXL: FamilySpec(
        family=ModelFamily.SDXL,
        label="SDXL",
        examples="Illustrious-XL, NoobAI-XL (ε / v-pred), Animagine XL, SDXL 1.0",
        scope_label="SDXL (Illustrious-XL, NoobAI-XL, Animagine XL, SDXL 1.0)",
        layout_description="SDXL UNet with dual text encoders",
        detect=_detect_sdxl,
        prediction_types=(PredictionType.EPSILON, PredictionType.V_PREDICTION),
        training_script="sdxl_train_network.py",
        network_module="networks.lora",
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
        resolution_from_profile=True,
        vram_resolution_caps=(ResolutionCap(10 * 1024, 768), ResolutionCap(16 * 1024, 896)),
        high_rank_resolution_cap=896,
        batch_steps=(
            BatchStep(768, 20 * 1024, 4),
            BatchStep(768, 10 * 1024, 2),
            BatchStep(896, 24 * 1024, 4),
            BatchStep(896, 14 * 1024, 2),
            BatchStep(1024, 20 * 1024, 2),
        ),
        batch_scales_with_rank=True,
        vram_by_resolution=((512, 4096), (640, 5120), (768, 6144), (896, 8192), (1024, 10240)),
        sampler=SamplerStyle.GEN_IMG,
        sampling_script="sdxl_gen_img.py",
        sample_resolution=1024,
        sample_steps=24,
        sample_cfg=5.0,
        batched_sampling=True,
        # sdxl_gen_img.py has no v-prediction switch; gen_img.py --sdxl does.
        v_prediction_sampling_script="gen_img.py",
        v_prediction_sampling_args=("--sdxl",),
    ),
    ModelFamily.ANIMA: FamilySpec(
        family=ModelFamily.ANIMA,
        label="Anima",
        examples="Anima Base v1.0 (recommended for LoRA training)",
        scope_label="Anima",
        layout_description="Anima DiT layout",
        detect=_detect_anima,
        prediction_types=(PredictionType.FLOW,),
        training_script="anima_train_network.py",
        network_module="networks.lora_anima",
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
        resolution_from_profile=False,
        # The 2B DiT trades VRAM for block swapping instead of resolution.
        vram_resolution_caps=(ResolutionCap(8 * 1024, 768),),
        high_rank_resolution_cap=None,
        # Transformer: one image per step; the effective batch comes from accumulation.
        batch_steps=(BatchStep(768, 40 * 1024, 2),),
        batch_scales_with_rank=False,
        vram_by_resolution=(),
        sampler=SamplerStyle.MINIMAL_INFERENCE,
        sampling_script="anima_minimal_inference.py",
        sample_resolution=1024,
        sample_steps=30,
        sample_cfg=4.0,
        batched_sampling=False,
        sampling_checkpoint_flag="--dit",
        sampling_component_flags=(
            (ComponentRole.VAE, "--vae"),
            (ComponentRole.QWEN3, "--text_encoder"),
        ),
        sampling_extra_args=(
            "--qwen_image_vae_2d",
            "--vae_chunk_size",
            "64",
            "--vae_disable_cache",
        ),
    ),
}


def _scope_text(specs: dict[ModelFamily, FamilySpec]) -> str:
    labels = [spec.scope_label for spec in specs.values()]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " and " + labels[-1]


SUPPORTED_SCOPE_TEXT = _scope_text(FAMILY_SPECS)


def family_spec(family: ModelFamily | str) -> FamilySpec:
    return FAMILY_SPECS[ModelFamily(family)]


def supported_family_summary() -> tuple[tuple[str, str], ...]:
    """Return ``(label, examples)`` pairs for help text and documentation."""

    return tuple((spec.label, spec.examples) for spec in FAMILY_SPECS.values())


def detect_family(
    layout: TensorLayout,
) -> tuple[ModelFamily | None, tuple[str, ...], str | None]:
    """Return ``(family, evidence, rejected_label)`` for one tensor layout.

    Names and metadata are never consulted; only tensor namespaces decide.
    """

    for rejected in REJECTED_LAYOUTS:
        if rejected.detect(layout):
            return None, (), rejected.label
    for family, spec in FAMILY_SPECS.items():
        evidence = spec.detect(layout)
        if evidence:
            return family, evidence, None
    for rejected in REJECTED_FALLBACK_LAYOUTS:
        if rejected.detect(layout):
            return None, (), rejected.label
    return None, (), None


def family_spec_problems(
    specs: dict[ModelFamily, FamilySpec] = FAMILY_SPECS,
) -> list[str]:
    """Return every inconsistency in the family registry (empty when valid).

    Checked at import time so a half-registered family fails immediately
    instead of at the first training or sampling run.
    """

    problems: list[str] = []
    missing = [family.value for family in ModelFamily if family not in specs]
    if missing:
        problems.append(f"ModelFamily members without a FamilySpec: {', '.join(missing)}")
    unlabeled = [role.value for role in ComponentRole if role not in COMPONENT_LABELS]
    if unlabeled:
        problems.append(f"ComponentRole members without a label: {', '.join(unlabeled)}")
    for key, spec in specs.items():
        name = key.value
        if spec.family is not key:
            problems.append(f"{name}: spec.family is {spec.family.value}")
        predictions = spec.prediction_types
        if not predictions or len(set(predictions)) != len(predictions):
            problems.append(f"{name}: prediction_types must be non-empty and unique")
        if PredictionType.FLOW in predictions and len(predictions) != 1:
            problems.append(f"{name}: flow matching cannot be combined with other predictions")
        if not spec.resolution_candidates or not set(spec.resolution_candidates) <= set(
            TRAINING_RESOLUTIONS
        ):
            problems.append(f"{name}: resolution_candidates must be within {TRAINING_RESOLUTIONS}")
        caps = {step.resolution for step in spec.vram_resolution_caps}
        if spec.high_rank_resolution_cap is not None:
            caps.add(spec.high_rank_resolution_cap)
        if not caps <= set(spec.resolution_candidates):
            problems.append(f"{name}: resolution caps must be resolution candidates")
        if spec.vram_by_resolution and not set(spec.resolution_candidates) <= {
            resolution for resolution, _ in spec.vram_by_resolution
        }:
            problems.append(f"{name}: vram_by_resolution must cover every resolution candidate")
        if set(spec.required_components) & set(spec.optional_components):
            problems.append(f"{name}: a component cannot be both required and optional")
        if spec.minimum_free_vram_mb <= 0 or spec.base_vram_mb <= 0:
            problems.append(f"{name}: VRAM figures must be positive")
        if not spec.training_script.endswith(".py") or not spec.sampling_script.endswith(".py"):
            problems.append(f"{name}: training and sampling scripts must be .py entrypoints")
        if spec.sampler is SamplerStyle.GEN_IMG:
            if spec.sampling_checkpoint_flag or spec.sampling_component_flags:
                problems.append(f"{name}: gen_img sampling takes no component options")
            if spec.required_components:
                problems.append(f"{name}: gen_img sampling cannot pass required components")
            if spec.v_prediction_sampling_script and not spec.supports_v_prediction:
                problems.append(f"{name}: v-prediction sampler set without v-prediction support")
        else:
            if spec.batched_sampling:
                problems.append(f"{name}: only gen_img sampling can batch prompts")
            if not spec.sampling_checkpoint_flag:
                problems.append(f"{name}: minimal inference needs sampling_checkpoint_flag")
            flagged = {role for role, _flag in spec.sampling_component_flags}
            unflagged = [role.value for role in spec.required_components if role not in flagged]
            if unflagged:
                problems.append(
                    f"{name}: required components without a sampling option: "
                    + ", ".join(unflagged)
                )
            if spec.supports_v_prediction:
                problems.append(f"{name}: minimal inference sampling has no v-prediction switch")
    return problems


def _validate_registry() -> None:
    problems = family_spec_problems()
    if problems:
        raise RuntimeError("Invalid base-model family registry: " + "; ".join(problems))


_validate_registry()
