"""API-key storage that never writes a plain-text secret.

Keys are encrypted with the Windows Data Protection API (``CryptProtectData``)
for the current Windows user and stored as ``data/secrets/<provider>.dpapi``
inside the portable folder.  Copying the folder to another account or PC does
not carry a usable key.  On other platforms only environment variables work.
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path

from lora_factory.config.models import AssistantProvider

_ENTROPY = b"LoRA-Factory assistant API key v1"


class CredentialStoreError(RuntimeError):
    """The secret store is unavailable or the stored value is unusable."""


class _Blob(ctypes.Structure):
    _fields_ = (("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char)))


def _blob(data: bytes) -> tuple[_Blob, ctypes.Array[ctypes.c_char]]:
    buffer = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer


def _crypt(data: bytes, *, protect: bool) -> bytes:
    if sys.platform != "win32":
        raise CredentialStoreError("Saved API keys need Windows; use an environment variable")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    source, _source_buffer = _blob(data)
    entropy, _entropy_buffer = _blob(_ENTROPY)
    output = _Blob()
    function = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # CRYPTPROTECT_UI_FORBIDDEN = 0x1: never show a prompt.
    succeeded = function(
        ctypes.byref(source),
        None,
        ctypes.byref(entropy),
        None,
        None,
        0x1,
        ctypes.byref(output),
    )
    if not succeeded:
        raise CredentialStoreError(
            f"Windows could not {'encrypt' if protect else 'decrypt'} the API key "
            f"(error {ctypes.get_last_error()})"
        )
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        kernel32.LocalFree(output.pbData)


class CredentialStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def available() -> bool:
        return sys.platform == "win32"

    def _path(self, provider: AssistantProvider) -> Path:
        return self.root / f"{AssistantProvider(provider).value}.dpapi"

    def has_key(self, provider: AssistantProvider) -> bool:
        return self._path(provider).is_file()

    def save(self, provider: AssistantProvider, secret: str) -> None:
        value = secret.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise CredentialStoreError("The API key is empty or contains control characters")
        encrypted = _crypt(value.encode("utf-8"), protect=True)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(provider)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(encrypted)
        os.replace(temporary, path)

    def load(self, provider: AssistantProvider) -> str | None:
        path = self._path(provider)
        if not path.is_file():
            return None
        try:
            return _crypt(path.read_bytes(), protect=False).decode("utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise CredentialStoreError(f"The saved API key cannot be read: {error}") from error

    def delete(self, provider: AssistantProvider) -> None:
        self._path(provider).unlink(missing_ok=True)
