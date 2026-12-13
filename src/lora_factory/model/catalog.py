"""Pinned base-model presets for the one-click Quick Start.

The presets are data: ``resources/models/base_models.yaml``.  Every preset names
immutable Hugging Face files: the repository commit, the repository-relative
path, the byte size and the SHA-256 published by the Hub's LFS pointer.  The
downloader refuses anything that does not match, so a preset always trains on
exactly the same weights.  Licenses differ per model; the GUI shows the license
name and links to the model card before downloading.

The catalog is validated against the family registry when it is loaded: a
preset must name a registered family, one of that family's prediction types,
and exactly the companion files the family needs.  Adding a checkpoint of a
supported family therefore needs no code change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Annotated, Any
from urllib.parse import quote

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from lora_factory.model.families import (
    ComponentRole,
    ModelFamily,
    PredictionType,
    family_spec,
)

CATALOG_RESOURCE = "base_models.yaml"
_HF_ROOT = "https://huggingface.co/"


class CatalogError(ValueError):
    """Raised when the base-model catalog is malformed or inconsistent."""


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
        return f"{_HF_ROOT}{self.repo_id}/resolve/{self.revision}/{quote(self.path, safe='/')}"


@dataclass(frozen=True, slots=True)
class BaseModelPreset:
    preset_id: str
    label: str
    group: str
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


@dataclass(frozen=True, slots=True)
class BaseModelCatalog:
    presets: tuple[BaseModelPreset, ...]
    group_labels: dict[str, str]
    default_preset_id: str


# YAML schema -------------------------------------------------------------------------

_SLUG = r"^[a-z0-9][a-z0-9._-]{0,63}$"
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _FileEntry(_Entry):
    path: str
    size: Annotated[int, Field(gt=0)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    role: ComponentRole | None = None
    # Optional per-file override for presets assembled from several repositories.
    repo: str | None = None
    revision: Annotated[str | None, Field(pattern=r"^[0-9a-f]{40}$")] = None

    @field_validator("path")
    @classmethod
    def _relative_safetensors(cls, value: str) -> str:
        parts = value.split("/")
        if (
            not value.endswith(".safetensors")
            or "\\" in value
            or value.startswith("/")
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError(f"file path must be a relative .safetensors path: {value!r}")
        return value

    @field_validator("repo")
    @classmethod
    def _repo_id(cls, value: str | None) -> str | None:
        if value is not None and not _REPO.fullmatch(value):
            raise ValueError(f"repo must look like 'owner/name': {value!r}")
        return value


class _PresetEntry(_Entry):
    id: Annotated[str, Field(pattern=_SLUG)]
    label: Annotated[str, Field(min_length=1, max_length=80)]
    group: str
    family: ModelFamily
    prediction: PredictionType
    summary: Annotated[str, Field(min_length=1)]
    license: Annotated[str, Field(min_length=1)]
    recommended: bool = False
    repo: str
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    files: Annotated[tuple[_FileEntry, ...], Field(min_length=1)]

    @field_validator("repo")
    @classmethod
    def _repo_id(cls, value: str) -> str:
        if not _REPO.fullmatch(value):
            raise ValueError(f"repo must look like 'owner/name': {value!r}")
        return value


class _GroupEntry(_Entry):
    id: Annotated[str, Field(pattern=_SLUG)]
    label: Annotated[str, Field(min_length=1, max_length=60)]


class _CatalogFile(_Entry):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    default_preset: str
    groups: Annotated[tuple[_GroupEntry, ...], Field(min_length=1)]
    presets: Annotated[tuple[_PresetEntry, ...], Field(min_length=1)]


def _preset_problems(entry: _PresetEntry, group_ids: set[str]) -> list[str]:
    problems: list[str] = []
    name = entry.id
    if entry.group not in group_ids:
        problems.append(f"{name}: unknown group {entry.group!r}")
    spec = family_spec(entry.family)
    if entry.prediction not in spec.prediction_types:
        allowed = ", ".join(item.value for item in spec.prediction_types)
        problems.append(
            f"{name}: {spec.label} supports prediction {allowed}, not {entry.prediction.value}"
        )
    checkpoints = [item for item in entry.files if item.role is None]
    if len(checkpoints) != 1:
        problems.append(f"{name}: needs exactly one checkpoint file (a file without a role)")
    roles = [item.role for item in entry.files if item.role is not None]
    if len(set(roles)) != len(roles):
        problems.append(f"{name}: a component role is listed twice")
    provided = set(roles)
    missing = [role.value for role in spec.required_components if role not in provided]
    if missing:
        problems.append(f"{name}: {spec.label} also needs component file(s): {', '.join(missing)}")
    allowed_roles = {*spec.required_components, *spec.optional_components}
    unexpected = sorted(role.value for role in provided if role not in allowed_roles)
    if unexpected:
        problems.append(f"{name}: {spec.label} does not use component(s): {', '.join(unexpected)}")
    return problems


def _build_preset(entry: _PresetEntry) -> BaseModelPreset:
    return BaseModelPreset(
        preset_id=entry.id,
        label=entry.label,
        group=entry.group,
        family=entry.family,
        prediction=entry.prediction,
        summary=entry.summary,
        license_name=entry.license,
        model_card_url=f"{_HF_ROOT}{entry.repo}",
        files=tuple(
            RemoteFile(
                item.repo or entry.repo,
                item.revision or entry.revision,
                item.path,
                item.size,
                item.sha256,
                item.role,
            )
            for item in entry.files
        ),
        recommended=entry.recommended,
    )


def parse_base_model_catalog(text: str) -> BaseModelCatalog:
    """Parse and validate catalog YAML; raise :class:`CatalogError` listing every problem."""

    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise CatalogError(f"Base-model catalog is not valid YAML: {exc}") from exc
    try:
        document = _CatalogFile.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise CatalogError(f"Base-model catalog is invalid: {details}") from exc

    problems: list[str] = []
    group_order = [group.id for group in document.groups]
    if len(set(group_order)) != len(group_order):
        problems.append("group ids must be unique")
    preset_ids = [entry.id for entry in document.presets]
    duplicates = sorted({item for item in preset_ids if preset_ids.count(item) > 1})
    if duplicates:
        problems.append(f"duplicate preset id(s): {', '.join(duplicates)}")
    if document.default_preset not in preset_ids:
        problems.append(f"default_preset {document.default_preset!r} is not a preset id")
    for entry in document.presets:
        problems.extend(_preset_problems(entry, set(group_order)))
    used_groups = {entry.group for entry in document.presets}
    empty = [group for group in group_order if group not in used_groups]
    if empty:
        problems.append(f"group(s) without presets: {', '.join(empty)}")
    if problems:
        raise CatalogError("Base-model catalog is inconsistent: " + "; ".join(problems))

    # Keep presets of one group together (the GUI prints one heading per group run).
    rank = {group: index for index, group in enumerate(group_order)}
    ordered = sorted(document.presets, key=lambda entry: rank[entry.group])
    return BaseModelCatalog(
        presets=tuple(_build_preset(entry) for entry in ordered),
        group_labels={group.id: group.label for group in document.groups},
        default_preset_id=document.default_preset,
    )


def load_base_model_catalog() -> BaseModelCatalog:
    """Load the packaged catalog."""

    resource = files("lora_factory.resources.models").joinpath(CATALOG_RESOURCE)
    return parse_base_model_catalog(resource.read_text(encoding="utf-8"))


_CATALOG = load_base_model_catalog()

BASE_MODEL_PRESETS: tuple[BaseModelPreset, ...] = _CATALOG.presets
GROUP_LABELS: dict[str, str] = _CATALOG.group_labels
DEFAULT_PRESET_ID: str = _CATALOG.default_preset_id


def preset_by_id(
    preset_id: str, presets: tuple[BaseModelPreset, ...] = BASE_MODEL_PRESETS
) -> BaseModelPreset:
    for preset in presets:
        if preset.preset_id == preset_id:
            return preset
    raise KeyError(f"Unknown base-model preset: {preset_id}")
