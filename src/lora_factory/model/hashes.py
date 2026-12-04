"""Streaming hashes for large model files."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

_CACHE_LIMIT = 32
_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_cache_lock = threading.Lock()


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    buffer = bytearray(chunk_size)
    view = memoryview(buffer)
    with path.open("rb", buffering=0) as stream:
        while read := stream.readinto(view):
            digest.update(view[:read])
    return digest.hexdigest()


def _cache_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve(strict=True)).casefold(), stat.st_size, stat.st_mtime_ns)


def cached_sha256_file(path: Path) -> str:
    """Hash a large file once per (path, size, mtime) within this process.

    Base checkpoints are 2-24 GiB; the preflight, the CLI inspector, and resume
    paths used to rehash the same unchanged file on every call.  A changed size
    or modification time invalidates the entry, so edits are never masked.
    """

    key = _cache_key(path)
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
    digest = sha256_file(path)
    if _cache_key(path) != key:
        # The file changed while it was being read; do not memoize a torn hash.
        return digest
    with _cache_lock:
        _cache[key] = digest
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
    return digest


def remember_sha256(path: Path, digest: str) -> None:
    """Record a hash that was just computed from the full file contents.

    Overwrites any entry for the same (path, size, mtime): a coarse filesystem clock
    can give a replaced file the same key, and the fresh digest is the truth.
    """

    key = _cache_key(path)
    with _cache_lock:
        _cache[key] = digest
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)


def clear_hash_cache() -> None:
    with _cache_lock:
        _cache.clear()
