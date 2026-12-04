"""Pinned base-model presets and the resumable, hash-verified downloader."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from lora_factory.core.cancellation import CancellationToken, CancelledError
from lora_factory.model.catalog import (
    BASE_MODEL_PRESETS,
    DEFAULT_PRESET_ID,
    BaseModelPreset,
    PresetGroup,
    RemoteFile,
    preset_by_id,
)
from lora_factory.model.downloads import DownloadProgress, ModelDownloadError, ModelStore
from lora_factory.model.families import ComponentRole, ModelFamily, PredictionType, family_spec

_SHA = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")


def test_catalog_covers_illustrious_sdxl_and_anima_with_pinned_files() -> None:
    groups = {preset.group for preset in BASE_MODEL_PRESETS}
    assert groups == {PresetGroup.ILLUSTRIOUS, PresetGroup.SDXL, PresetGroup.ANIMA}
    assert len({preset.preset_id for preset in BASE_MODEL_PRESETS}) == len(BASE_MODEL_PRESETS)
    assert preset_by_id(DEFAULT_PRESET_ID).recommended
    for preset in BASE_MODEL_PRESETS:
        assert preset.checkpoint.path.endswith(".safetensors")
        assert preset.model_card_url.startswith("https://huggingface.co/")
        assert preset.license_name
        for item in preset.files:
            assert _SHA.match(item.sha256), item
            assert _REVISION.match(item.revision), item
            assert item.size > 100 * 1024 * 1024
            assert item.url.startswith(f"https://huggingface.co/{item.repo_id}/resolve/")
        required = set(family_spec(preset.family).required_components)
        assert {item.role for item in preset.components} == required
        if preset.family is ModelFamily.ANIMA:
            assert preset.prediction is PredictionType.FLOW
        else:
            assert preset.prediction is not PredictionType.FLOW
    anima = preset_by_id("anima-base-v1.0")
    assert {item.role for item in anima.components} == {ComponentRole.QWEN3, ComponentRole.VAE}
    assert preset_by_id("noobai-xl-vpred-1.0").prediction is PredictionType.V_PREDICTION
    with pytest.raises(KeyError):
        preset_by_id("flux-dev")


@dataclass
class _Response:
    payload: bytes
    status: int = 200
    cursor: int = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.payload)
        block = self.payload[self.cursor : self.cursor + size]
        self.cursor += len(block)
        return block


@dataclass
class _Server:
    files: dict[str, bytes]
    honour_range: bool = True
    calls: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    fail_after: int | None = None

    @contextmanager
    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Iterator[_Response]:
        del timeout
        self.calls.append((url, dict(headers)))
        data = self.files[url]
        offset = 0
        status = 200
        if self.honour_range and "Range" in headers:
            offset = int(headers["Range"].removeprefix("bytes=").rstrip("-"))
            status = 206
        payload = data[offset:]
        if self.fail_after is not None:
            payload = payload[: self.fail_after]
        yield _Response(payload, status)


def _preset(tmp_path: Path, *contents: bytes) -> tuple[BaseModelPreset, dict[str, bytes]]:
    roles: list[ComponentRole | None] = [None, ComponentRole.QWEN3, ComponentRole.VAE]
    files = tuple(
        RemoteFile(
            "owner/repo",
            "a" * 40,
            f"dir/file{index}.safetensors",
            len(content),
            hashlib.sha256(content).hexdigest(),
            roles[index],
        )
        for index, content in enumerate(contents)
    )
    preset = BaseModelPreset(
        preset_id="test",
        label="Test model",
        group=PresetGroup.ANIMA if len(contents) == 3 else PresetGroup.SDXL,
        family=ModelFamily.ANIMA if len(contents) == 3 else ModelFamily.SDXL,
        prediction=PredictionType.FLOW if len(contents) == 3 else PredictionType.EPSILON,
        summary="",
        license_name="test",
        model_card_url="https://huggingface.co/owner/repo",
        files=files,
    )
    return preset, {item.url: content for item, content in zip(files, contents, strict=True)}


def test_replaced_cached_file_of_the_same_size_is_never_reused(tmp_path: Path) -> None:
    content = b"checkpoint" * 50
    preset, files = _preset(tmp_path, content)
    server = _Server(files)
    store = ModelStore(tmp_path / "models", transport=server, chunk_bytes=64)
    target = store.ensure(preset).base_model
    calls = len(server.calls)

    # Same size, different bytes (a corrupted or swapped file at the cached path).
    # A coarse filesystem clock may even keep the modification time, so the GUI
    # status can still say "downloaded"; ensure() must not trust it.
    target.write_bytes(b"X" * len(content))

    resolved = store.ensure(preset)

    assert len(server.calls) == calls + 1  # the pinned file was fetched again
    assert resolved.base_model.read_bytes() == content
    assert store.is_ready(preset)


def test_ensure_shares_its_verified_hash_with_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lora_factory.model.hashes as hashes

    content = b"checkpoint" * 50
    preset, files = _preset(tmp_path, content)
    store = ModelStore(tmp_path / "models", transport=_Server(files), chunk_bytes=64)
    target = store.ensure(preset).base_model

    def no_second_read(path: Path, **_kwargs: object) -> str:
        raise AssertionError(f"{path} was hashed twice")

    monkeypatch.setattr(hashes, "sha256_file", no_second_read)
    assert hashes.cached_sha256_file(target) == hashlib.sha256(content).hexdigest()


def test_verified_file_without_a_record_is_hashed_once_and_kept(tmp_path: Path) -> None:
    content = b"checkpoint" * 50
    preset, files = _preset(tmp_path, content)
    server = _Server(files)
    store = ModelStore(tmp_path / "models", transport=server, chunk_bytes=64)
    target = store.path_for(preset.checkpoint)
    target.parent.mkdir(parents=True)
    target.write_bytes(content)  # e.g. downloaded by an older version (no record yet)
    assert not store.is_ready(preset)

    store.ensure(preset)

    assert server.calls == []  # matched the pinned SHA-256: nothing downloaded
    assert store.is_ready(preset)


def test_ensure_downloads_verifies_reports_progress_and_reuses(tmp_path: Path) -> None:
    preset, files = _preset(tmp_path, b"checkpoint" * 50, b"encoder" * 20, b"vae" * 10)
    server = _Server(files)
    store = ModelStore(tmp_path / "models", transport=server, chunk_bytes=64)
    events: list[DownloadProgress] = []

    resolved = store.ensure(preset, progress=events.append)

    assert resolved.base_model.read_bytes() == b"checkpoint" * 50
    assert resolved.base_model.is_relative_to(tmp_path / "models" / "owner--repo")
    assert resolved.components.qwen3 is not None and resolved.components.vae is not None
    assert resolved.components.vae.read_bytes() == b"vae" * 10
    assert events[-1].fraction == pytest.approx(1.0)
    assert [event.overall_done for event in events] == sorted(e.overall_done for e in events)
    assert store.is_ready(preset) and store.missing_bytes(preset) == 0
    assert not list((tmp_path / "models").rglob("*.part"))

    calls = len(server.calls)
    store.ensure(preset)
    assert len(server.calls) == calls


def test_interrupted_download_resumes_with_range(tmp_path: Path) -> None:
    content = bytes(range(256)) * 8
    preset, files = _preset(tmp_path, content)
    server = _Server(files, fail_after=700)
    store = ModelStore(tmp_path / "models", transport=server, chunk_bytes=100)

    with pytest.raises(ModelDownloadError, match="start again to resume"):
        store.ensure(preset)
    # A connection that ends early keeps its part so the next start resumes it.
    assert not store.is_ready(preset)
    part = store.path_for(preset.checkpoint).with_name("file0.safetensors.part")
    assert part.read_bytes() == content[:700]

    server.fail_after = None
    store.ensure(preset)

    assert server.calls[-1][1]["Range"] == "bytes=700-"
    assert store.path_for(preset.checkpoint).read_bytes() == content


def test_server_ignoring_range_restarts_from_zero(tmp_path: Path) -> None:
    content = b"0123456789" * 30
    preset, files = _preset(tmp_path, content)
    store = ModelStore(
        tmp_path / "models", transport=_Server(files, honour_range=False), chunk_bytes=50
    )
    part = store.path_for(preset.checkpoint).with_name("file0.safetensors.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(content[:120])

    store.ensure(preset)

    assert store.path_for(preset.checkpoint).read_bytes() == content


def test_hash_mismatch_is_rejected_and_nothing_is_installed(tmp_path: Path) -> None:
    preset, files = _preset(tmp_path, b"expected-bytes")
    tampered = dict.fromkeys(files, b"tampered-bytes")
    store = ModelStore(tmp_path / "models", transport=_Server(tampered))

    with pytest.raises(ModelDownloadError, match="failed verification"):
        store.ensure(preset)

    assert not store.path_for(preset.checkpoint).exists()
    assert not list((tmp_path / "models").rglob("*.part"))


def test_cancellation_keeps_the_partial_file_for_resume(tmp_path: Path) -> None:
    content = b"x" * 1000
    preset, files = _preset(tmp_path, content)
    token = CancellationToken()
    store = ModelStore(tmp_path / "models", transport=_Server(files), chunk_bytes=100)

    def cancel_midway(progress: DownloadProgress) -> None:
        if progress.file_done >= 300:
            token.cancel()

    with pytest.raises(CancelledError):
        store.ensure(preset, progress=cancel_midway, cancellation=token)

    part = store.path_for(preset.checkpoint).with_name("file0.safetensors.part")
    assert 0 < part.stat().st_size < len(content)
    assert not store.is_ready(preset)


def test_insufficient_disk_space_is_reported_before_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset, files = _preset(tmp_path, b"y" * 64)
    server = _Server(files)
    store = ModelStore(tmp_path / "models", transport=server)
    monkeypatch.setattr(
        "lora_factory.model.downloads.shutil.disk_usage",
        lambda _path: type("Usage", (), {"free": 10})(),
    )

    with pytest.raises(ModelDownloadError, match="free space"):
        store.ensure(preset)
    assert server.calls == []


def test_hf_token_is_sent_only_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset, files = _preset(tmp_path, b"z" * 32)
    server = _Server(files)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ModelStore(tmp_path / "a", transport=server).ensure(preset)
    assert "Authorization" not in server.calls[-1][1]

    monkeypatch.setenv("HF_TOKEN", "hf_test_value")
    ModelStore(tmp_path / "b", transport=server).ensure(preset)
    assert server.calls[-1][1]["Authorization"] == "Bearer hf_test_value"


def test_network_and_http_errors_explain_the_next_step(tmp_path: Path) -> None:
    import io
    import urllib.error

    preset, files = _preset(tmp_path, b"q" * 400)

    @contextmanager
    def gated(url: str, headers: Mapping[str, str], timeout: float) -> Iterator[_Response]:
        del headers, timeout
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        yield _Response(b"")

    with pytest.raises(ModelDownloadError, match="HF_TOKEN"):
        ModelStore(tmp_path / "a", transport=gated).ensure(preset)

    @dataclass
    class _Dropping:
        payload: bytes
        status: int = 206
        sent: bool = False

        def read(self, size: int = -1) -> bytes:
            if self.sent:
                raise ConnectionResetError("peer reset")
            self.sent = True
            return self.payload[:150]

    @contextmanager
    def dropping(url: str, headers: Mapping[str, str], timeout: float) -> Iterator[_Dropping]:
        del headers, timeout
        yield _Dropping(files[url])

    store = ModelStore(tmp_path / "b", transport=dropping, chunk_bytes=150)
    with pytest.raises(ModelDownloadError, match="network error"):
        store.ensure(preset)
    part = store.path_for(preset.checkpoint).with_name("file0.safetensors.part")
    assert part.stat().st_size == 150  # kept for the next resume


def test_default_transport_refuses_plain_http(tmp_path: Path) -> None:
    from lora_factory.model.downloads import _urllib_transport

    with pytest.raises(ModelDownloadError, match="non-HTTPS"):
        _urllib_transport("http://example.invalid/model.safetensors", {}, 1.0)
