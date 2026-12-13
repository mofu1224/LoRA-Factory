"""Pydantic models used at application and process boundaries."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lora_factory.config.validation import validate_trigger_word_collision
from lora_factory.model.families import (
    SUPPORTED_SCOPE_TEXT,
    ComponentRole,
    ModelFamily,
    PredictionType,
)

TrainingResolution = Literal[512, 640, 768, 896, 1024]

GPU_UUID_PATTERN = re.compile(r"^GPU-[0-9a-fA-F-]{8,}$")
WINDOWS_FORBIDDEN = set('<>:"/\\|?*')
WINDOWS_RESERVED_DEVICE_PATTERN = re.compile(
    r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)",
    re.IGNORECASE,
)


def _validate_windows_path_component(
    value: str,
    *,
    label: str,
    max_length: int,
    component_kind: str,
) -> str:
    contains_control_character = any(ord(char) < 32 for char in value)
    value = value.strip()
    if not value or len(value) > max_length:
        raise ValueError(f"{label} must contain 1-{max_length} characters")
    if (
        contains_control_character
        or any(char in WINDOWS_FORBIDDEN for char in value)
        or value.endswith((" ", "."))
        or WINDOWS_RESERVED_DEVICE_PATTERN.match(value)
    ):
        raise ValueError(f"{label} contains characters invalid in a Windows {component_kind}")
    return value


class FrozenModel(BaseModel):
    """Immutable boundary model."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


class PresetKind(StrEnum):
    CHARACTER = "character"
    STYLE = "style"


class BackendMode(StrEnum):
    FAKE = "fake"
    REAL = "real"


class CodexRefinementMode(StrEnum):
    AUTO = "auto"
    REVIEW = "review"


class TriggerWordMode(StrEnum):
    MANUAL = "manual"
    CODEX_SUGGEST = "codex_suggest"


def validate_trigger_word(value: str, *, allow_empty: bool = False) -> str:
    """Normalize and validate the caption token selected by the user."""

    value = value.strip()
    if not value:
        if allow_empty:
            return ""
        raise ValueError("Trigger Word is required")
    if len(value) > 64:
        raise ValueError("Trigger Word must not exceed 64 characters")
    if any(char in value for char in ("\n", "\r", ",", ";", "|")):
        raise ValueError("Trigger Word cannot contain newlines or caption separators")
    if value != " ".join(value.split()):
        raise ValueError("Trigger Word cannot contain repeated whitespace")
    validate_trigger_word_collision(value)
    return value


class DestinationKind(StrEnum):
    A1111 = "a1111"
    FORGE = "forge"
    COMFYUI = "comfyui"


class DestinationConfig(FrozenModel):
    kind: DestinationKind
    root: Path
    enabled: bool = True


class ProjectDraft(FrozenModel):
    """Name-only project record created before training inputs are configured."""

    schema_version: int = 1
    status: Literal["draft"] = "draft"
    project_id: str
    lora_name: str

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: str) -> str:
        return _validate_windows_path_component(
            value,
            label="project_id",
            max_length=80,
            component_kind="directory",
        )

    @field_validator("lora_name")
    @classmethod
    def validate_lora_name(cls, value: str) -> str:
        return _validate_windows_path_component(
            value,
            label="LoRA name",
            max_length=128,
            component_kind="filename",
        )


_RETIRED_COMPONENT_KEYS = frozenset({"clip_l", "clip_g", "t5xxl", "ae", "gemma2"})


class ModelComponents(FrozenModel):
    """Companion files for families whose checkpoint omits some parts (e.g. Anima).

    There is one field per ``ComponentRole``, named after the role's value; the
    module refuses to import if the two drift apart.
    """

    qwen3: Path | None = None
    vae: Path | None = None

    @model_validator(mode="before")
    @classmethod
    def drop_retired_empty_roles(cls, value: Any) -> Any:
        """Accept project files written when SD3/FLUX/Lumina roles still existed.

        Empty retired roles are dropped; a filled one belongs to a family that is no
        longer supported and stays a validation error.
        """

        if not isinstance(value, dict):
            return value
        retired = {key: item for key, item in value.items() if key in _RETIRED_COMPONENT_KEYS}
        filled = sorted(key for key, item in retired.items() if item not in (None, ""))
        if filled:
            raise ValueError(
                f"Component {filled[0]!r} belongs to a base-model family that is no longer "
                f"supported ({SUPPORTED_SCOPE_TEXT} only)"
            )
        return {key: item for key, item in value.items() if key not in _RETIRED_COMPONENT_KEYS}

    def get(self, role: ComponentRole) -> Path | None:
        value: Path | None = getattr(self, role.value)
        return value

    def provided(self) -> dict[ComponentRole, Path]:
        return {role: path for role in ComponentRole if (path := self.get(role)) is not None}


def _check_component_fields() -> None:
    roles = {role.value for role in ComponentRole}
    fields = set(ModelComponents.model_fields)
    if roles != fields:
        raise RuntimeError(
            "ModelComponents fields must match ComponentRole values: "
            f"missing {sorted(roles - fields)}, unexpected {sorted(fields - roles)}"
        )


_check_component_fields()


class AdvancedOverrides(FrozenModel):
    resolution: TrainingResolution | None = None
    network_dim: Annotated[int | None, Field(ge=4, le=256)] = None
    network_alpha: Annotated[int | None, Field(ge=1, le=256)] = None
    batch_size: Annotated[int | None, Field(ge=1, le=32)] = None
    gradient_accumulation: Annotated[int | None, Field(ge=1, le=64)] = None
    repeats: Annotated[int | None, Field(ge=1, le=100)] = None
    epochs: Annotated[int | None, Field(ge=1, le=100)] = None
    unet_lr: Annotated[float | None, Field(gt=0, le=0.1)] = None
    text_encoder_lr: Annotated[float | None, Field(gt=0, le=0.1)] = None
    optimizer: str | None = None
    precision: Literal["bf16", "fp16", "fp32"] | None = None
    recursive_import: bool | None = None


class ProjectConfig(FrozenModel):
    schema_version: int = 1
    project_id: str
    lora_name: str
    preset: PresetKind
    trigger_token: str
    base_model: Path
    input_paths: tuple[Path, ...]
    selected_gpu_uuids: tuple[str, ...]
    output_root: Path
    backend_mode: BackendMode = BackendMode.REAL
    quality_mode: bool = False
    allow_without_codex: bool = True
    codex_refinement_mode: CodexRefinementMode = CodexRefinementMode.AUTO
    trigger_word_mode: TriggerWordMode = TriggerWordMode.CODEX_SUGGEST
    advanced: AdvancedOverrides = Field(default_factory=AdvancedOverrides)
    locked_fields: frozenset[str] = Field(default_factory=frozenset)
    model_family: ModelFamily | None = None
    prediction_type: PredictionType | None = None
    model_components: ModelComponents = Field(default_factory=ModelComponents)

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: str) -> str:
        return _validate_windows_path_component(
            value,
            label="project_id",
            max_length=80,
            component_kind="directory",
        )

    @field_validator("lora_name")
    @classmethod
    def validate_lora_name(cls, value: str) -> str:
        return _validate_windows_path_component(
            value,
            label="LoRA name",
            max_length=128,
            component_kind="filename",
        )

    @field_validator("prediction_type")
    @classmethod
    def validate_prediction_override(cls, value: PredictionType | None) -> PredictionType | None:
        if value is PredictionType.FLOW:
            raise ValueError("Flow matching is implied by the model family and cannot be forced")
        return value

    @field_validator("trigger_token")
    @classmethod
    def validate_trigger_token(cls, value: str) -> str:
        return validate_trigger_word(value, allow_empty=True)

    @field_validator("selected_gpu_uuids")
    @classmethod
    def validate_gpu_pool(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("At least one CUDA GPU must be selected")
        if len(set(value)) != len(value):
            raise ValueError("Selected GPU UUIDs must be unique")
        invalid = [item for item in value if not GPU_UUID_PATTERN.match(item)]
        if invalid:
            raise ValueError(f"Invalid NVIDIA GPU UUID: {invalid[0]}")
        return value

    @field_validator("input_paths")
    @classmethod
    def validate_inputs(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if not value:
            raise ValueError("At least one image file or folder is required")
        return value

    @model_validator(mode="after")
    def validate_locks(self) -> ProjectConfig:
        if self.trigger_word_mode is TriggerWordMode.MANUAL:
            validate_trigger_word(self.trigger_token)
        valid = set(AdvancedOverrides.model_fields)
        unknown = set(self.locked_fields) - valid
        if unknown:
            raise ValueError(f"Unknown locked setting: {sorted(unknown)[0]}")
        for key in self.locked_fields:
            if getattr(self.advanced, key) is None:
                raise ValueError(f"Locked setting {key!r} requires an explicit override")
        return self


class DatasetStatistics(FrozenModel):
    accepted_count: Annotated[int, Field(ge=0)]
    validation_count: Annotated[int, Field(ge=0)] = 0
    short_side_p10: Annotated[int, Field(ge=0)] = 0
    short_side_median: Annotated[int, Field(ge=0)] = 0
    area_median: Annotated[int, Field(ge=0)] = 0
    aspect_ratio_min: Annotated[float, Field(gt=0)] = 1.0
    aspect_ratio_max: Annotated[float, Field(gt=0)] = 1.0
    diversity_score: Annotated[float, Field(ge=0, le=1)] = 0.5


class GpuCapability(FrozenModel):
    uuid: str
    index: Annotated[int, Field(ge=0)]
    name: str
    total_vram_mb: Annotated[int, Field(gt=0)]
    free_vram_mb: Annotated[int, Field(ge=0)]
    capability_major: Annotated[int, Field(ge=0)]
    capability_minor: Annotated[int, Field(ge=0)]
    bf16_supported: bool
    compatible: bool = True
    compatibility_reason: str = ""


class TrainingPlan(FrozenModel):
    resolution: TrainingResolution
    enable_bucket: bool = True
    bucket_no_upscale: bool = True
    random_crop: bool = False
    flip_aug: bool = False
    color_aug: bool = False
    batch_size: Annotated[int, Field(ge=1)]
    gradient_accumulation: Annotated[int, Field(ge=1)]
    repeats: Annotated[int, Field(ge=1)]
    epochs: Annotated[int, Field(ge=1)]
    estimated_steps: Annotated[int, Field(ge=1)]
    save_every_n_epochs: Annotated[int, Field(ge=1)] = 1
    network_dim: Annotated[int, Field(ge=4)]
    network_alpha: Annotated[int, Field(ge=1)]
    unet_lr: Annotated[float, Field(gt=0)]
    text_encoder_lr: Annotated[float, Field(gt=0)]
    optimizer: str
    scheduler: str = "constant"
    precision: Literal["bf16", "fp16", "fp32"]
    no_half_vae: bool = False
    sdpa: bool = True
    gradient_checkpointing: bool = True
    cache_latents: bool = True
    cache_text_encoder_outputs: bool = False
    shuffle_caption: bool = True
    keep_tokens: Literal[1, 2]
    validation_enabled: bool
    validation_image_count: Annotated[int, Field(ge=0)] = 0
    validation_seed: int = 42
    training_gpu_uuid: str
    estimated_disk_mb: Annotated[int, Field(ge=1)]
    provenance: dict[str, str] = Field(default_factory=dict)
    model_family: ModelFamily = ModelFamily.SDXL
    v_parameterization: bool = False
    zero_terminal_snr: bool = False
    train_text_encoder: bool = True
    blocks_to_swap: Annotated[int, Field(ge=0, le=60)] = 0
    fp8_base: bool = False
    cache_latents_to_disk: bool = False
    cache_text_encoder_outputs_to_disk: bool = False
    max_data_loader_workers: Annotated[int, Field(ge=0, le=16)] = 0


class AssistantProvider(StrEnum):
    """Service that reviews captions, plans and checkpoints (all advisory)."""

    CODEX_CLI = "codex_cli"
    CLAUDE_CLI = "claude_cli"
    ANTIGRAVITY_CLI = "antigravity_cli"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    OPENAI_COMPATIBLE = "openai_compatible"
    NONE = "none"


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_CLI_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}$")


class AssistantSettings(FrozenModel):
    """Non-secret AI provider selection; API keys never live in this model."""

    provider: AssistantProvider = AssistantProvider.CODEX_CLI
    model: Annotated[str, Field(max_length=200)] = ""
    effort: Annotated[str, Field(max_length=32)] = ""
    base_url: Annotated[str, Field(max_length=500)] = ""
    api_key_env: Annotated[str, Field(max_length=64)] = ""
    executable: Annotated[str, Field(max_length=500)] = ""
    send_images: bool = True

    @field_validator("model", "effort", "base_url", "api_key_env", "executable")
    @classmethod
    def strip_text(cls, value: str) -> str:
        if any(ord(char) < 32 for char in value):
            raise ValueError("Assistant settings cannot contain control characters")
        return value.strip()

    @field_validator("model", "effort")
    @classmethod
    def validate_cli_token(cls, value: str) -> str:
        # Model IDs and effort levels are passed to CLIs as single arguments.
        if value and not _CLI_TOKEN.match(value):
            raise ValueError("Model and effort may only contain letters, digits and . _ - : / @")
        return value

    @field_validator("executable")
    @classmethod
    def validate_executable(cls, value: str) -> str:
        if value and not value.lower().endswith(".exe") and "." in Path(value).name:
            raise ValueError("A custom CLI path must point to an executable (.exe) file")
        return value

    @field_validator("api_key_env")
    @classmethod
    def validate_env_name(cls, value: str) -> str:
        if value and not _ENV_NAME.match(value):
            raise ValueError("API key variable must be a plain environment variable name")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        if not value:
            return value
        parts = urlsplit(value)
        if parts.scheme not in {"https", "http"} or not parts.hostname:
            raise ValueError("Base URL must be an http(s) URL")
        if parts.username or parts.password:
            raise ValueError("Base URL must not embed credentials")
        if parts.scheme == "http" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Plain http is allowed only for a local server (localhost)")
        return value.rstrip("/")


class AppSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)

    schema_version: int = 1
    projects_root: Path
    managed_runtime_root: Path
    codex_runtime_root: Path
    destinations: list[DestinationConfig] = Field(default_factory=list)
    telemetry_interval_seconds: Annotated[float, Field(ge=1, le=60)] = 5.0
    max_sample_images_per_pass: Annotated[int, Field(ge=8, le=512)] = 96
    codex_required: bool = False
    codex_timeout_seconds: Annotated[int, Field(ge=10, le=1800)] = 180
    codex_startup_timeout_seconds: Annotated[int, Field(ge=5, le=600)] = 45
    codex_idle_timeout_seconds: Annotated[int, Field(ge=10, le=1200)] = 120
    codex_retry_backoff_seconds: Annotated[float, Field(ge=0, le=30)] = 1.0
    ui_theme: Literal["light", "dark"] = "light"
    assistant: AssistantSettings = Field(default_factory=AssistantSettings)
    quick_start_preset: Annotated[str, Field(max_length=80)] = ""
    quick_start_gpu_uuid: Annotated[str, Field(max_length=80)] = ""


class QuickStartRequest(FrozenModel):
    """Everything the one-click flow needs; the rest is planned automatically."""

    preset_id: Annotated[str, Field(min_length=1, max_length=80)]
    training_preset: PresetKind = PresetKind.CHARACTER
    input_paths: tuple[Path, ...]
    gpu_uuid: str
    lora_name: str = ""
    trigger_token: str = ""
    quality_mode: bool = False
    backend_mode: BackendMode = BackendMode.REAL

    @field_validator("input_paths")
    @classmethod
    def validate_inputs(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if not value:
            raise ValueError("Add at least one image file or folder")
        return value

    @field_validator("gpu_uuid")
    @classmethod
    def validate_gpu(cls, value: str) -> str:
        if not GPU_UUID_PATTERN.match(value):
            raise ValueError("Choose a compatible NVIDIA GPU")
        return value

    @field_validator("lora_name")
    @classmethod
    def validate_optional_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        return _validate_windows_path_component(
            value, label="LoRA name", max_length=80, component_kind="filename"
        )

    @field_validator("trigger_token")
    @classmethod
    def validate_optional_trigger(cls, value: str) -> str:
        return validate_trigger_word(value, allow_empty=True)


class ResolvedConfig(FrozenModel):
    values: dict[str, Any]
    provenance: dict[str, str]
    locked_fields: frozenset[str]
