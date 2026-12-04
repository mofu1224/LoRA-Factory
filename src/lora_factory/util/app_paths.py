"""Location-independent application paths for the portable source checkout.

Every writable location is derived from :func:`application_root`, so a copied or
renamed checkout keeps all of its state inside its own folder.  The paths never
consult ``LOCALAPPDATA``, ``APPDATA`` or the user profile.
"""

from __future__ import annotations

import os
from pathlib import Path


def repository_root() -> Path:
    """Return the checkout that holds the source and data files."""

    return Path(__file__).resolve().parents[3]


def application_root() -> Path:
    """Return the folder that owns the portable runtime and user data.

    LoRA Factory runs from its cloned repository, so this is the repository root:
    the folder a user copies to move the application.
    """

    return repository_root()


def data_root_in(root: Path) -> Path:
    return root / "data"


def settings_path_in(root: Path) -> Path:
    return data_root_in(root) / "settings.json"


def codex_scratch_root_in(root: Path) -> Path:
    return data_root_in(root) / "codex-scratch"


def managed_runtime_root_in(root: Path) -> Path:
    return root / "runtime"


def toolchain_root_in(root: Path) -> Path:
    return root / "tools"


def models_root_in(root: Path) -> Path:
    """Downloaded base-model presets (several GiB each)."""

    return root / "models"


def secrets_root_in(root: Path) -> Path:
    """Per-user DPAPI-encrypted provider API keys."""

    return data_root_in(root) / "secrets"


def cache_root_in(root: Path) -> Path:
    return root / "cache"


def python_root_in(root: Path) -> Path:
    """Return the directory that holds uv-managed interpreters."""

    return root / "python"


def data_root() -> Path:
    return data_root_in(application_root())


def settings_path() -> Path:
    return settings_path_in(application_root())


def codex_scratch_root() -> Path:
    return codex_scratch_root_in(application_root())


def managed_runtime_root() -> Path:
    return managed_runtime_root_in(application_root())


def toolchain_root() -> Path:
    return toolchain_root_in(application_root())


def cache_root() -> Path:
    return cache_root_in(application_root())


def python_root() -> Path:
    return python_root_in(application_root())


def same_location(left: Path, right: Path) -> bool:
    """Compare two paths the way Windows resolves them (case-insensitive)."""

    return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(
        os.path.normpath(str(right))
    )
