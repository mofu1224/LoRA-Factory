"""Resumable, hash-verified downloads of pinned base-model presets.

Files land in ``<app>/models/<owner>--<repo>/<revision>/<path>`` so the store
stays inside the portable application folder.  A download is written to a
``.part`` file, resumed with an HTTP ``Range`` request after an interruption,
and only renamed into place after its size and SHA-256 match the catalog.
Every :meth:`ModelStore.ensure` (the start of a Quick Start) hashes the cached
files again in full, so a replaced or silently corrupted file of the same size
is deleted and fetched again instead of being trained on.  Modification times
cannot prove this (coarse clocks, timestamp-preserving copies, bit rot), so the
``<file>.verified.json`` record only drives the "downloaded" status shown in the
GUI.  The fresh digest is shared with the preflight through the hash cache, so
each file is read once per run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from lora_factory.config.models import ModelComponents
from lora_factory.core.cancellation import CancellationToken
from lora_factory.model.catalog import BaseModelPreset, RemoteFile
from lora_factory.model.hashes import remember_sha256

_CHUNK_BYTES = 4 * 1024 * 1024
_DISK_MARGIN_BYTES = 512 * 1024 * 1024
_USER_AGENT = "LoRA-Factory model downloader"


class ModelDownloadError(RuntimeError):
    """A preset file could not be downloaded or failed verification."""


class DownloadResponse(Protocol):
    status: int

    def read(self, size: int = -1) -> bytes: ...


Transport = Callable[[str, Mapping[str, str], float], AbstractContextManager[DownloadResponse]]


def _urllib_transport(
    url: str, headers: Mapping[str, str], timeout: float
) -> AbstractContextManager[DownloadResponse]:
    if not url.startswith("https://"):
        raise ModelDownloadError(f"Refusing a non-HTTPS model URL: {url}")
    request = urllib.request.Request(url, headers=dict(headers))  # noqa: S310 - https only.
    response: AbstractContextManager[DownloadResponse] = urllib.request.urlopen(  # noqa: S310
        request, timeout=timeout
    )
    return response


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    file_name: str
    file_index: int
    file_count: int
    file_done: int
    file_total: int
    overall_done: int
    overall_total: int

    @property
    def fraction(self) -> float:
        return self.overall_done / self.overall_total if self.overall_total else 1.0


ProgressCallback = Callable[[DownloadProgress], None]


@dataclass(frozen=True, slots=True)
class ResolvedPreset:
    base_model: Path
    components: ModelComponents


def _safe_relative(file: RemoteFile) -> Path:
    owner_repo = file.repo_id.replace("/", "--")
    parts = [owner_repo, file.revision[:12], *file.path.split("/")]
    for part in parts:
        if not part or part in {".", ".."} or any(char in part for char in '<>:"\\|?*'):
            raise ModelDownloadError(f"Unsafe preset file path: {file.repo_id}/{file.path}")
    return Path(*parts)


class ModelStore:
    """Portable store for preset files with resumable, verified downloads."""

    def __init__(
        self,
        root: Path,
        *,
        transport: Transport | None = None,
        token_environment: str = "HF_TOKEN",  # noqa: S107 - a variable name, not a secret.
        timeout_seconds: float = 60.0,
        chunk_bytes: int = _CHUNK_BYTES,
    ) -> None:
        self.root = root
        self._transport = transport or _urllib_transport
        self._token_environment = token_environment
        self._timeout = timeout_seconds
        self._chunk = chunk_bytes

    def path_for(self, file: RemoteFile) -> Path:
        return self.root / _safe_relative(file)

    def is_present(self, file: RemoteFile) -> bool:
        """Cheap status for the GUI: a file whose verification record still matches.

        Not a guarantee; :meth:`ensure` re-hashes before the file is used.
        """

        path = self.path_for(file)
        try:
            stat = path.stat()
            record = json.loads(self._record_path(file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            stat.st_size == file.size
            and isinstance(record, dict)
            and record.get("sha256") == file.sha256
            and record.get("size") == file.size
            and record.get("mtime_ns") == stat.st_mtime_ns
        )

    def _record_path(self, file: RemoteFile) -> Path:
        target = self.path_for(file)
        return target.with_name(target.name + ".verified.json")

    def _write_record(self, file: RemoteFile) -> None:
        path = self.path_for(file)
        stat = path.stat()
        record = {"sha256": file.sha256, "size": file.size, "mtime_ns": stat.st_mtime_ns}
        self._record_path(file).write_text(json.dumps(record), encoding="utf-8")
        remember_sha256(path, file.sha256)  # the preflight reuses this verified digest

    def _verify(self, file: RemoteFile, cancellation: CancellationToken) -> bool:
        """Hash a cached file in full; keep it only if it matches the pinned SHA-256."""

        path = self.path_for(file)
        if not path.is_file():
            return False
        if path.stat().st_size == file.size:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(self._chunk), b""):
                    cancellation.raise_if_cancelled()
                    digest.update(block)
            if digest.hexdigest() == file.sha256:
                self._write_record(file)
                return True
        # Replaced or corrupted: never train on it; download the pinned file again.
        path.unlink()
        self._record_path(file).unlink(missing_ok=True)
        return False

    def missing_bytes(self, preset: BaseModelPreset) -> int:
        return sum(item.size for item in preset.files if not self.is_present(item))

    def is_ready(self, preset: BaseModelPreset) -> bool:
        return self.missing_bytes(preset) == 0

    def resolve(self, preset: BaseModelPreset) -> ResolvedPreset:
        if not self.is_ready(preset):
            raise ModelDownloadError(f"{preset.label} has not been downloaded yet")
        components = {
            item.role.value: self.path_for(item) for item in preset.components if item.role
        }
        return ResolvedPreset(
            base_model=self.path_for(preset.checkpoint),
            components=ModelComponents.model_validate(components),
        )

    def ensure(
        self,
        preset: BaseModelPreset,
        *,
        progress: ProgressCallback | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ResolvedPreset:
        """Download every missing file of ``preset`` and return the local paths."""

        token = cancellation or CancellationToken()
        missing = [item for item in preset.files if not self._verify(item, token)]
        if missing:
            self.root.mkdir(parents=True, exist_ok=True)
            needed = sum(item.size - self._part_size(item) for item in missing)
            free = shutil.disk_usage(self.root).free
            if free < needed + _DISK_MARGIN_BYTES:
                raise ModelDownloadError(
                    f"{preset.label} needs {needed / 1024**3:.1f} GiB more free space in "
                    f"{self.root} (only {free / 1024**3:.1f} GiB free)"
                )
        overall_total = preset.download_bytes
        finished = sum(item.size for item in preset.files if item not in missing)
        for index, item in enumerate(preset.files, start=1):
            if item not in missing:
                continue
            self._download(
                item,
                cancellation=token,
                report=self._reporter(
                    progress,
                    item=item,
                    index=index,
                    count=len(preset.files),
                    base=finished,
                    total=overall_total,
                ),
            )
            finished += item.size
        return self.resolve(preset)

    @staticmethod
    def _reporter(
        progress: ProgressCallback | None,
        *,
        item: RemoteFile,
        index: int,
        count: int,
        base: int,
        total: int,
    ) -> Callable[[int], None]:
        def report(done: int) -> None:
            if progress is not None:
                progress(
                    DownloadProgress(
                        file_name=item.filename,
                        file_index=index,
                        file_count=count,
                        file_done=done,
                        file_total=item.size,
                        overall_done=base + done,
                        overall_total=total,
                    )
                )

        return report

    def _part_path(self, file: RemoteFile) -> Path:
        target = self.path_for(file)
        return target.with_name(target.name + ".part")

    def _part_size(self, file: RemoteFile) -> int:
        part = self._part_path(file)
        return part.stat().st_size if part.is_file() else 0

    def _headers(self, offset: int) -> dict[str, str]:
        headers = {"User-Agent": _USER_AGENT}
        token = os.environ.get(self._token_environment, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if offset:
            headers["Range"] = f"bytes={offset}-"
        return headers

    def _download(
        self,
        file: RemoteFile,
        *,
        cancellation: CancellationToken,
        report: Callable[[int], None],
    ) -> None:
        target = self.path_for(file)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = self._part_path(file)
        offset = self._part_size(file)
        if offset > file.size:
            part.unlink()
            offset = 0
        digest = hashlib.sha256()
        if offset:
            with part.open("rb") as existing:
                for block in iter(lambda: existing.read(self._chunk), b""):
                    digest.update(block)
        if offset < file.size:
            try:
                digest, offset = self._fetch(file, part, offset, digest, cancellation, report)
            except urllib.error.HTTPError as error:
                hint = (
                    " (this model needs a Hugging Face login: set HF_TOKEN)"
                    if error.code in {401, 403}
                    else ""
                )
                raise ModelDownloadError(
                    f"{file.filename}: the server answered HTTP {error.code}{hint}"
                ) from error
            except OSError as error:
                raise ModelDownloadError(
                    f"{file.filename}: network error ({type(error).__name__}); start again to "
                    "resume from the downloaded part"
                ) from error
        size = part.stat().st_size
        if size < file.size:
            # The connection ended early; keep the part so the next start resumes it.
            raise ModelDownloadError(
                f"{file.filename}: the download stopped at {size / 1024**3:.2f} of "
                f"{file.size / 1024**3:.2f} GiB; start again to resume"
            )
        if size != file.size or digest.hexdigest() != file.sha256:
            part.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"{file.filename} failed verification (size {size} / expected {file.size}); "
                "the damaged file was removed, start again to re-download it"
            )
        os.replace(part, target)
        self._write_record(file)

    def _fetch(
        self,
        file: RemoteFile,
        part: Path,
        offset: int,
        digest: Any,
        cancellation: CancellationToken,
        report: Callable[[int], None],
    ) -> tuple[Any, int]:
        with self._transport(file.url, self._headers(offset), self._timeout) as response:
            status = int(getattr(response, "status", 200))
            if status not in {200, 206}:
                raise ModelDownloadError(f"{file.filename}: HTTP {status}")
            if offset and status == 200:
                # The server ignored Range; start over instead of appending twice.
                offset = 0
                digest = hashlib.sha256()
            mode = "ab" if offset else "wb"
            done = offset
            report(done)
            with part.open(mode) as stream:
                for block in _chunks(response, self._chunk):
                    cancellation.raise_if_cancelled()
                    stream.write(block)
                    digest.update(block)
                    done += len(block)
                    if done > file.size:
                        break
                    report(done)
        return digest, offset


def _chunks(response: DownloadResponse, size: int) -> Iterator[bytes]:
    while True:
        block = response.read(size)
        if not block:
            return
        yield block
