"""Memory-bounded image loading for thumbnails and previews."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImageReader, QPixmap

_CACHE_LIMIT = 512
_thumbnail_cache: OrderedDict[tuple[str, int, int, int, int], QPixmap] = OrderedDict()


def load_scaled_pixmap(path: Path, bounds: QSize) -> QPixmap:
    """Decode an image directly at (at most) ``bounds`` while keeping its aspect ratio.

    ``QPixmap(path)`` decodes the full-resolution image first; a 4K training PNG
    costs ~48 MiB before it is scaled to a 96 px icon.  ``QImageReader`` with a
    scaled size lets the decoder skip that intermediate buffer, and the bounded
    cache stops category switches from decoding every thumbnail again.
    """

    try:
        stat = path.stat()
    except OSError:
        return QPixmap()
    key = (str(path), stat.st_size, stat.st_mtime_ns, bounds.width(), bounds.height())
    cached = _thumbnail_cache.get(key)
    if cached is not None:
        _thumbnail_cache.move_to_end(key)
        return cached
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    source = reader.size()
    if source.isValid() and (source.width() > bounds.width() or source.height() > bounds.height()):
        reader.setScaledSize(source.scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if image.isNull():
        return QPixmap()
    pixmap = QPixmap.fromImage(image)
    _thumbnail_cache[key] = pixmap
    while len(_thumbnail_cache) > _CACHE_LIMIT:
        _thumbnail_cache.popitem(last=False)
    return pixmap


def clear_thumbnail_cache() -> None:
    _thumbnail_cache.clear()
