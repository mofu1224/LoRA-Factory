"""Pinned base-model presets for the one-click Quick Start.

Every preset names immutable Hugging Face files: the repository commit, the
repository-relative path, the byte size and the SHA-256 published by the Hub's
LFS pointer.  The downloader refuses anything that does not match, so a preset
always trains on exactly the same weights.  Licenses differ per model; the
GUI shows the license name and links to the model card before downloading.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import quote

from lora_factory.model.families import ComponentRole, ModelFamily, PredictionType


class PresetGroup(StrEnum):
    ILLUSTRIOUS = "illustrious"
    SDXL = "sdxl"
    ANIMA = "anima"


GROUP_LABELS: dict[PresetGroup, str] = {
    PresetGroup.ILLUSTRIOUS: "Illustrious (SDXL)",
    PresetGroup.SDXL: "SDXL",
    PresetGroup.ANIMA: "Anima",
}


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """One immutable file of a Hugging Face model repository."""

    repo_id: str
    revision: str
    path: str
    size: int
    sha256: str
    role: ComponentRole | None = None

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/"
            f"{quote(self.path, safe='/')}"
        )


@dataclass(frozen=True, slots=True)
class BaseModelPreset:
    preset_id: str
    label: str
    group: PresetGroup
    family: ModelFamily
    prediction: PredictionType
    summary: str
    license_name: str
    model_card_url: str
    files: tuple[RemoteFile, ...]
    recommended: bool = False

    @property
    def checkpoint(self) -> RemoteFile:
        return next(item for item in self.files if item.role is None)

    @property
    def components(self) -> tuple[RemoteFile, ...]:
        return tuple(item for item in self.files if item.role is not None)

    @property
    def download_bytes(self) -> int:
        return sum(item.size for item in self.files)


_ILLUSTRIOUS_V01 = "OnomaAIResearch/Illustrious-xl-early-release-v0"
_ILLUSTRIOUS_V20 = "OnomaAIResearch/Illustrious-XL-v2.0"
_NOOBAI_EPS = "Laxhar/noobai-XL-1.1"
_NOOBAI_VPRED = "Laxhar/noobai-XL-Vpred-1.0"
_ANIMAGINE = "cagliostrolab/animagine-xl-4.0"
_SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
_ANIMA = "circlestone-labs/Anima"
_ANIMA_REVISION = "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101"
_FAIR_AI = "Fair AI Public License 1.0-SD"


def _card(repo_id: str) -> str:
    return f"https://huggingface.co/{repo_id}"


BASE_MODEL_PRESETS: tuple[BaseModelPreset, ...] = (
    BaseModelPreset(
        preset_id="illustrious-xl-v0.1",
        label="Illustrious-XL v0.1",
        group=PresetGroup.ILLUSTRIOUS,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary=(
            "The original Illustrious base. LoRAs trained here work on most Illustrious "
            "derivatives (WAI, NoobAI ε and others). Recommended default."
        ),
        license_name=_FAIR_AI,
        model_card_url=_card(_ILLUSTRIOUS_V01),
        files=(
            RemoteFile(
                _ILLUSTRIOUS_V01,
                "dca0dac303e6dc4b0c31d8001bc685b89b5d0204",
                "Illustrious-XL-v0.1.safetensors",
                6938040760,
                "3e15ba00387db678ab4a099f75771c4f5ac67fda9e7100a01d263eaf30145aa9",
            ),
        ),
        recommended=True,
    ),
    BaseModelPreset(
        preset_id="illustrious-xl-v2.0",
        label="Illustrious-XL v2.0",
        group=PresetGroup.ILLUSTRIOUS,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary="Newer Illustrious base with higher native resolution and better prompts.",
        license_name="CreativeML Open RAIL-M",
        model_card_url=_card(_ILLUSTRIOUS_V20),
        files=(
            RemoteFile(
                _ILLUSTRIOUS_V20,
                "69459c1fe6f46db41ab31e6114f05acc0e06bcaa",
                "Illustrious-XL-v2.0.safetensors",
                6938040674,
                "c2a1a3eaa13d4c107dc7e00c3fe830cab427aa026362740ea094745b3422a331",
            ),
        ),
    ),
    BaseModelPreset(
        preset_id="noobai-xl-eps-1.1",
        label="NoobAI-XL ε 1.1",
        group=PresetGroup.ILLUSTRIOUS,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary="Illustrious-based anime model trained on Danbooru and e621 (ε-prediction).",
        license_name=_FAIR_AI,
        model_card_url=_card(_NOOBAI_EPS),
        files=(
            RemoteFile(
                _NOOBAI_EPS,
                "814a274af2b8097c0828819d561ec74c7d0c6cea",
                "NoobAI-XL-v1.1.safetensors",
                7105349958,
                "6681e8e4b134c81f16533acedb0d406d7e5e366e1624b4105178c64d00b05d51",
            ),
        ),
    ),
    BaseModelPreset(
        preset_id="noobai-xl-vpred-1.0",
        label="NoobAI-XL v-pred 1.0",
        group=PresetGroup.ILLUSTRIOUS,
        family=ModelFamily.SDXL,
        prediction=PredictionType.V_PREDICTION,
        summary=(
            "v-prediction NoobAI with zero terminal SNR: richer colours and contrast. "
            "Use the LoRA with v-pred models only."
        ),
        license_name=_FAIR_AI,
        model_card_url=_card(_NOOBAI_VPRED),
        files=(
            RemoteFile(
                _NOOBAI_VPRED,
                "66aa55e3469c27c29a89813cd35dd95fb7485fa1",
                "NoobAI-XL-Vpred-v1.0.safetensors",
                7105350110,
                "ea349eeae87ca8d25ba902c93810f7ca83e5c82f920edf12f273af004ae02819",
            ),
        ),
    ),
    BaseModelPreset(
        preset_id="animagine-xl-4.0",
        label="Animagine XL 4.0",
        group=PresetGroup.SDXL,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary="SDXL anime model retrained from SDXL 1.0 (not Illustrious-based).",
        license_name="CreativeML Open RAIL++-M",
        model_card_url=_card(_ANIMAGINE),
        files=(
            RemoteFile(
                _ANIMAGINE,
                "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
                "animagine-xl-4.0.safetensors",
                6938434056,
                "1d5b43ff75b6ab598502d4c779d2fbfa3dceca51c60c3b609640a60772333916",
            ),
        ),
    ),
    BaseModelPreset(
        preset_id="sdxl-base-1.0",
        label="SDXL 1.0 base",
        group=PresetGroup.SDXL,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary="Stability AI's general SDXL base model.",
        license_name="CreativeML Open RAIL++-M",
        model_card_url=_card(_SDXL_BASE),
        files=(
            RemoteFile(
                _SDXL_BASE,
                "462165984030d82259a11f4367a4eed129e94a7b",
                "sd_xl_base_1.0.safetensors",
                6938078334,
                "31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b",
            ),
        ),
    ),
    BaseModelPreset(
        preset_id="anima-base-v1.0",
        label="Anima Base v1.0",
        group=PresetGroup.ANIMA,
        family=ModelFamily.ANIMA,
        prediction=PredictionType.FLOW,
        summary=(
            "2B anime DiT by CircleStone Labs and Comfy Org. The model card recommends "
            "training LoRAs on this Base version. Downloads the Qwen3 encoder and VAE too."
        ),
        license_name="CircleStone Labs Non-Commercial License",
        model_card_url=_card(_ANIMA),
        files=(
            RemoteFile(
                _ANIMA,
                _ANIMA_REVISION,
                "split_files/diffusion_models/anima-base-v1.0.safetensors",
                4182218328,
                "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
            ),
            RemoteFile(
                _ANIMA,
                _ANIMA_REVISION,
                "split_files/text_encoders/qwen_3_06b_base.safetensors",
                1192135096,
                "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
                ComponentRole.QWEN3,
            ),
            RemoteFile(
                _ANIMA,
                _ANIMA_REVISION,
                "split_files/vae/qwen_image_vae.safetensors",
                253806246,
                "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
                ComponentRole.VAE,
            ),
        ),
    ),
)

DEFAULT_PRESET_ID = "illustrious-xl-v0.1"


def preset_by_id(
    preset_id: str, presets: tuple[BaseModelPreset, ...] = BASE_MODEL_PRESETS
) -> BaseModelPreset:
    for preset in presets:
        if preset.preset_id == preset_id:
            return preset
    raise KeyError(f"Unknown base-model preset: {preset_id}")
