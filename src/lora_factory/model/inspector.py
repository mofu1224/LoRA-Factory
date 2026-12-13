"""Bounded safetensors header inspection for the supported base-model families.

The family detectors are declared in :mod:`lora_factory.model.families`.  Other
diffusion layouts are still recognised so the user gets a precise "not
supported" reason instead of a generic parsing failure.
"""

from __future__ import annotations

import json
import re
import struct
from itertools import pairwise
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lora_factory.model.compatibility import ModelCompatibility
from lora_factory.model.families import (
    FAMILY_SPECS,
    SUPPORTED_SCOPE_TEXT,
    ComponentRole,
    ModelFamily,
    PredictionType,
    TensorLayout,
    detect_family,
    family_spec,
)
from lora_factory.model.hashes import cached_sha256_file

_MAX_HEADER_BYTES = 128 * 1024 * 1024
_KEY_SAMPLE_LIMIT = 64

# Lineage hints shown to the user.  They never change how a model is trained;
# the tensor layout decides the family.
_LINEAGE_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"noobai"), "NoobAI-XL"),
    (re.compile(r"illustrious"), "Illustrious-XL"),
    (re.compile(r"pony"), "Pony Diffusion"),
    (re.compile(r"animagine"), "Animagine XL"),
    # "anima" must not match inside "animagine".
    (re.compile(r"anima(?!gine)"), "Anima"),
)
_V_PREDICTION_VALUES = {"v", "v_prediction", "v-prediction", "vpred", "v_pred", "v-pred"}
_V_PREDICTION_NAME_HINTS = ("vpred", "v-pred", "v_pred", "v-prediction", "v_prediction")


class ModelInspectionError(RuntimeError):
    """Raised when a model is unreadable or not a valid safetensors file."""


class ModelInspection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str
    file_size: int = Field(ge=0)
    tensor_count: int = Field(ge=0)
    key_sample: tuple[str, ...]
    metadata: dict[str, str]
    architecture_family: str
    family: ModelFamily | None = None
    is_sdxl: bool
    possible_illustrious: bool
    lineage: tuple[str, ...] = ()
    embedded_vae: bool
    embedded_components: tuple[ComponentRole, ...] = ()
    prediction_type: str | None
    v_prediction: bool = False
    zero_terminal_snr: bool = False
    compatibility: ModelCompatibility
    evidence: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def supported(self) -> bool:
        return self.family is not None and self.compatibility is not ModelCompatibility.UNSUPPORTED

    @property
    def resolved_prediction(self) -> PredictionType:
        if self.family is not None:
            spec = family_spec(self.family)
            if self.v_prediction and spec.supports_v_prediction:
                return PredictionType.V_PREDICTION
            return spec.default_prediction
        return PredictionType.V_PREDICTION if self.v_prediction else PredictionType.EPSILON


def _read_header(path: Path) -> tuple[dict[str, Any], int, int]:
    file_size = path.stat().st_size
    if file_size < 10:
        raise ModelInspectionError("Safetensors file is too small to contain a header")
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ModelInspectionError("Unable to read safetensors header length")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size <= 1 or header_size > _MAX_HEADER_BYTES:
            raise ModelInspectionError(f"Invalid safetensors header size: {header_size}")
        if 8 + header_size > file_size:
            raise ModelInspectionError("Safetensors header extends beyond end of file")
        raw_header = stream.read(header_size)
    try:
        payload = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelInspectionError(f"Invalid safetensors JSON header: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelInspectionError("Safetensors header must be a JSON object")
    return payload, file_size, header_size


def _validate_tensor_entries(
    header: dict[str, Any], *, file_size: int, header_size: int
) -> tuple[tuple[str, ...], dict[str, str]]:
    metadata_raw = header.get("__metadata__", {})
    if not isinstance(metadata_raw, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in metadata_raw.items()
    ):
        raise ModelInspectionError("Safetensors metadata must map strings to strings")
    metadata = dict(metadata_raw)
    tensor_keys: list[str] = []
    data_size = file_size - 8 - header_size
    ranges: list[tuple[int, int, str]] = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not isinstance(value, dict):
            raise ModelInspectionError("Safetensors tensor entries must be named objects")
        offsets = value.get("data_offsets")
        shape = value.get("shape")
        dtype = value.get("dtype")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) for offset in offsets)
            or not isinstance(shape, list)
            or not all(isinstance(dimension, int) and dimension >= 0 for dimension in shape)
            or not isinstance(dtype, str)
        ):
            raise ModelInspectionError(f"Malformed tensor metadata for {key!r}")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ModelInspectionError(f"Tensor {key!r} has out-of-bounds data offsets")
        ranges.append((start, end, key))
        tensor_keys.append(key)
    for previous, current in pairwise(sorted(ranges)):
        if previous[1] > current[0]:
            raise ModelInspectionError(
                f"Tensor data ranges overlap: {previous[2]!r} and {current[2]!r}"
            )
    return tuple(sorted(tensor_keys)), metadata


def _prediction_type(metadata: dict[str, str]) -> str | None:
    for key, value in metadata.items():
        normalized_key = key.lower().replace("-", "_")
        if normalized_key in {"prediction_type", "modelspec.prediction_type", "ss_prediction_type"}:
            return value
    return None


def _detect_family(lowered: tuple[str, ...]) -> tuple[ModelFamily | None, list[str], list[str]]:
    """Classify by tensor namespaces only; names and metadata are never trusted here.

    The family detectors live in :data:`FAMILY_SPECS`; this function only turns
    the result into user-facing evidence and warnings.
    """

    layout = TensorLayout.from_keys(lowered)
    family, detected_evidence, rejected = detect_family(layout)
    evidence = list(detected_evidence)
    warnings: list[str] = []
    if rejected is not None:
        if layout.has_unet:
            evidence.append("UNet/diffusion model tensor namespace found")
        evidence.append(f"{rejected} tensor layout found")
        warnings.append(f"{rejected} is not supported; LoRA Factory trains {SUPPORTED_SCOPE_TEXT}")
    elif family is None:
        if layout.has_unet:
            evidence.append("UNet/diffusion model tensor namespace found")
        expected = ", ".join(spec.layout_description for spec in FAMILY_SPECS.values())
        warnings.append(
            f"No supported tensor layout was found (expected: {expected}); "
            f"LoRA Factory trains {SUPPORTED_SCOPE_TEXT}"
        )
    return family, evidence, warnings


def _embedded_components(
    family: ModelFamily | None, lowered: tuple[str, ...]
) -> tuple[ComponentRole, ...]:
    """Anima checkpoints never embed the Qwen3 encoder or the Qwen-Image VAE."""

    del family, lowered
    return ()


def inspect_base_model(path: Path, *, compute_hash: bool = True) -> ModelInspection:
    """Inspect metadata and key names without materializing any model tensor.

    ``compute_hash=False`` keeps the inspection to a header read, which the GUI
    and planner use on multi-gigabyte checkpoints; the preflight stage keeps
    the full SHA-256 (memoized per path, size, and modification time).
    """

    if path.suffix.lower() != ".safetensors":
        raise ModelInspectionError("Base-model inspection accepts .safetensors files only")
    if not path.is_file():
        raise ModelInspectionError(f"Model file does not exist: {path}")
    header, file_size, header_size = _read_header(path)
    tensor_keys, metadata = _validate_tensor_entries(
        header, file_size=file_size, header_size=header_size
    )
    lowered_keys = tuple(key.lower() for key in tensor_keys)
    family, evidence, warnings = _detect_family(lowered_keys)
    embedded_vae = any(key.startswith(("first_stage_model.", "vae.")) for key in lowered_keys)
    metadata_text = " ".join([path.stem, *metadata.keys(), *metadata.values()]).lower()
    lineage = tuple(
        dict.fromkeys(label for marker, label in _LINEAGE_HINTS if marker.search(metadata_text))
    )
    possible_illustrious = "illustrious" in metadata_text
    prediction = _prediction_type(metadata)
    v_prediction = False
    zero_terminal_snr = False
    if family is not None and family_spec(family).supports_v_prediction:
        stem = path.stem.lower()
        if "v_pred" in lowered_keys:
            v_prediction = True
            evidence.append("v_pred marker tensor found")
        elif prediction is not None and prediction.lower() in _V_PREDICTION_VALUES:
            v_prediction = True
            evidence.append("safetensors metadata declares v-prediction")
        elif any(hint in stem for hint in _V_PREDICTION_NAME_HINTS):
            v_prediction = True
            warnings.append(
                "v-prediction was inferred from the file name; confirm it with the model card"
            )
        zero_terminal_snr = v_prediction or "ztsnr" in lowered_keys
    if lineage:
        evidence.append("Filename or metadata mentions " + ", ".join(lineage))
    if not metadata:
        warnings.append("Checkpoint has no safetensors metadata")

    if family is None:
        compatibility = ModelCompatibility.UNSUPPORTED
    elif lineage or v_prediction:
        compatibility = ModelCompatibility.COMPATIBLE_WITH_WARNING
        warnings.append("Model lineage is heuristic; the tensor layout is the hard gate")
    else:
        compatibility = ModelCompatibility.COMPATIBLE

    return ModelInspection(
        path=path,
        sha256=cached_sha256_file(path) if compute_hash else "",
        file_size=file_size,
        tensor_count=len(tensor_keys),
        key_sample=tensor_keys[:_KEY_SAMPLE_LIMIT],
        metadata=metadata,
        architecture_family=family.value if family is not None else "unknown",
        family=family,
        is_sdxl=family is ModelFamily.SDXL,
        possible_illustrious=possible_illustrious,
        lineage=lineage,
        embedded_vae=embedded_vae,
        embedded_components=_embedded_components(family, lowered_keys),
        prediction_type=prediction,
        v_prediction=v_prediction,
        zero_terminal_snr=zero_terminal_snr,
        compatibility=compatibility,
        evidence=tuple(evidence),
        warnings=tuple(warnings),
    )


def inspect_sdxl_safetensors(path: Path) -> ModelInspection:
    """Backward-compatible name kept for callers written before multi-family support."""

    return inspect_base_model(path)
