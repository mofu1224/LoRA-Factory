"""One-screen Quick Start: choose a base-model preset, drop images, train.

Everything else (name, trigger word, captions, plan, evaluation) is decided by
the pipeline.  When "start automatically" is on, adding images arms a short,
cancellable countdown so an accidental drop never starts a multi-gigabyte
download without a moment to undo it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lora_factory.config.models import BackendMode, PresetKind, QuickStartRequest
from lora_factory.gui.contracts import GpuView
from lora_factory.gui.theme import set_role
from lora_factory.training.profiles import load_preset_profile

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_PRESET_ROLE = Qt.ItemDataRole.UserRole


def count_images(paths: Iterable[Path]) -> int:
    """Count supported images in files and folders (subfolders included) without decoding.

    Quick Start imports dropped folders recursively, so the count matches what
    the pipeline will see.
    """

    total = 0
    for path in paths:
        if path.is_file():
            total += path.suffix.lower() in IMAGE_SUFFIXES
        elif path.is_dir():
            try:
                total += sum(
                    1
                    for child in path.rglob("*")
                    if child.suffix.lower() in IMAGE_SUFFIXES and child.is_file()
                )
            except OSError:
                continue
    return total


def _gib(value: object) -> str:
    """Decimal gigabytes, the unit model cards and download pages use."""

    try:
        return f"{int(str(value)) / 1000**3:.1f} GB"
    except ValueError:
        return "?"


class DropZone(QFrame):
    """Accepts dropped image files and folders."""

    paths_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        self.setProperty("dragActive", False)

    def _set_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._set_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_active(False)
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()


class QuickStartView(QWidget):
    start_requested = Signal(object)
    advanced_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._backend_mode = BackendMode.REAL
        self._paths: list[Path] = []
        self._gpus: list[GpuView] = []
        self._countdown_remaining = 0
        self.auto_start_delay_seconds = 5
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Quick start")
        title.setObjectName("quickStartTitle")
        title.setProperty("role", "title")
        outer.addWidget(title)
        intro = QLabel(
            "Pick a base model and add your images. LoRA Factory downloads the model if "
            "needed, captions, plans, trains, and picks the best checkpoint automatically."
        )
        intro.setProperty("role", "muted")
        intro.setWordWrap(True)
        outer.addWidget(intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        contents = QWidget()
        contents.setMaximumWidth(1080)
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(0, 8, 16, 16)

        layout.addWidget(self._section("1  Base model"))
        self.preset_list = QListWidget()
        self.preset_list.setObjectName("presetList")
        self.preset_list.setMinimumHeight(220)
        self.preset_list.currentItemChanged.connect(self._preset_changed)
        layout.addWidget(self.preset_list)
        self.preset_details = QLabel("Choose a base model.")
        self.preset_details.setObjectName("presetDetails")
        self.preset_details.setProperty("role", "summary")
        self.preset_details.setWordWrap(True)
        self.preset_details.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self.preset_details.setOpenExternalLinks(True)
        layout.addWidget(self.preset_details)

        layout.addWidget(self._section("2  What to learn"))
        self.training_preset = QComboBox()
        self.training_preset.setObjectName("quickTrainingPreset")
        self.training_preset.addItem("Character (a person, mascot or outfit)", PresetKind.CHARACTER)
        self.training_preset.addItem("Style (an art style or look)", PresetKind.STYLE)
        self.training_preset.currentIndexChanged.connect(self._refresh_summary)
        layout.addWidget(self.training_preset)

        layout.addWidget(self._section("3  Images"))
        self.drop_zone = DropZone()
        drop_layout = QVBoxLayout(self.drop_zone)
        drop_layout.setContentsMargins(20, 18, 20, 18)
        drop_title = QLabel("Drop images or a folder here")
        drop_title.setObjectName("dropZoneTitle")
        drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(drop_title)
        drop_hint = QLabel(
            "PNG, JPEG or WEBP, subfolders included. Originals are copied and never changed."
        )
        drop_hint.setProperty("role", "muted")
        drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(drop_hint)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.add_folder_button = QPushButton("Add folder…")
        self.add_folder_button.setObjectName("quickAddFolder")
        self.add_folder_button.clicked.connect(self._choose_folder)
        self.add_files_button = QPushButton("Add images…")
        self.add_files_button.setObjectName("quickAddFiles")
        self.add_files_button.clicked.connect(self._choose_files)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("quickClearImages")
        self.clear_button.clicked.connect(self.clear_images)
        for button in (self.add_folder_button, self.add_files_button, self.clear_button):
            buttons.addWidget(button)
        buttons.addStretch()
        drop_layout.addLayout(buttons)
        self.image_summary = QLabel("No images yet.")
        self.image_summary.setObjectName("quickImageSummary")
        self.image_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self.image_summary)
        self.drop_zone.paths_dropped.connect(self.add_paths)
        layout.addWidget(self.drop_zone)

        layout.addWidget(self._section("Options"))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.lora_name = QLineEdit()
        self.lora_name.setObjectName("quickLoraName")
        self.lora_name.setPlaceholderText("Optional: taken from the image folder name")
        form.addRow("LoRA name", self.lora_name)
        self.trigger_token = QLineEdit()
        self.trigger_token.setObjectName("quickTriggerToken")
        self.trigger_token.setPlaceholderText("Optional: chosen automatically")
        form.addRow("Trigger word", self.trigger_token)
        self.gpu = QComboBox()
        self.gpu.setObjectName("quickGpu")
        form.addRow("GPU", self.gpu)
        self.quality_mode = QCheckBox("Quality mode (more evaluation; takes longer)")
        self.quality_mode.setObjectName("quickQualityMode")
        form.addRow("", self.quality_mode)
        self.auto_start = QCheckBox("Start automatically after images are added")
        self.auto_start.setObjectName("quickAutoStart")
        self.auto_start.setChecked(True)
        form.addRow("", self.auto_start)
        layout.addLayout(form)

        self.message = QLabel()
        self.message.setObjectName("quickMessage")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        self.start_button = QPushButton("Start training")
        self.start_button.setObjectName("quickStart")
        self.start_button.setProperty("primary", True)
        self.start_button.setMinimumHeight(42)
        self.start_button.clicked.connect(self.request_start)
        self.cancel_countdown_button = QPushButton("Cancel")
        self.cancel_countdown_button.setObjectName("quickCancelCountdown")
        self.cancel_countdown_button.clicked.connect(self.cancel_countdown)
        self.cancel_countdown_button.setVisible(False)
        self.advanced_button = QPushButton("Detailed project settings…")
        self.advanced_button.setObjectName("quickAdvanced")
        self.advanced_button.clicked.connect(self.advanced_requested)
        actions.addWidget(self.start_button, 1)
        actions.addWidget(self.cancel_countdown_button)
        actions.addWidget(self.advanced_button)
        layout.addLayout(actions)
        layout.addStretch()
        scroll.setWidget(contents)
        outer.addWidget(scroll)

    @staticmethod
    def _section(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "section")
        return label

    # Data -----------------------------------------------------------------------------

    def set_backend_mode(self, backend_mode: BackendMode) -> None:
        self._backend_mode = backend_mode

    def set_presets(self, values: Sequence[Mapping[str, Any]]) -> None:
        selected = self.selected_preset_id()
        self.preset_list.clear()
        default_row = -1
        group = ""
        for value in values:
            group_label = str(value.get("group_label", ""))
            if group_label and group_label != group:
                group = group_label
                header = QListWidgetItem(group_label.upper())
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                header_font = header.font()
                header_font.setBold(True)
                header.setFont(header_font)
                self.preset_list.addItem(header)
            missing = int(value.get("missing_bytes", 0) or 0)
            state = "Downloaded" if missing == 0 else f"Downloads {_gib(missing)}"
            badge = " · Recommended" if value.get("recommended") else ""
            item = QListWidgetItem(f"  {value.get('label', '')}{badge}  —  {state}")
            item.setData(_PRESET_ROLE, dict(value))
            item.setToolTip(str(value.get("summary", "")))
            self.preset_list.addItem(item)
            preset_id = str(value.get("preset_id", ""))
            if preset_id == selected or (not selected and value.get("default")):
                default_row = self.preset_list.count() - 1
        if default_row < 0:
            default_row = next(
                (
                    row
                    for row in range(self.preset_list.count())
                    if self.preset_list.item(row).data(_PRESET_ROLE)
                ),
                -1,
            )
        if default_row >= 0:
            self.preset_list.setCurrentRow(default_row)

    def selected_preset(self) -> dict[str, Any] | None:
        item = self.preset_list.currentItem()
        data = item.data(_PRESET_ROLE) if item is not None else None
        return dict(data) if isinstance(data, Mapping) else None

    def selected_preset_id(self) -> str:
        preset = self.selected_preset()
        return str(preset.get("preset_id", "")) if preset else ""

    def select_preset(self, preset_id: str) -> None:
        for row in range(self.preset_list.count()):
            data = self.preset_list.item(row).data(_PRESET_ROLE)
            if isinstance(data, Mapping) and data.get("preset_id") == preset_id:
                self.preset_list.setCurrentRow(row)
                return

    def set_gpus(self, values: Iterable[object], preferred_uuid: str = "") -> None:
        self._gpus = [GpuView.from_value(value) for value in values]
        self.gpu.clear()
        compatible = [gpu for gpu in self._gpus if gpu.compatible]
        for gpu in compatible:
            self.gpu.addItem(
                f"CUDA {gpu.index}: {gpu.name} — {gpu.free_vram_mb / 1024:.1f} GB free",
                gpu.uuid,
            )
        if not compatible:
            self.gpu.addItem("No compatible NVIDIA GPU found", "")
            return
        preferred = self.gpu.findData(preferred_uuid) if preferred_uuid else -1
        if preferred < 0:
            best = max(compatible, key=lambda gpu: (gpu.free_vram_mb, gpu.total_vram_mb))
            preferred = self.gpu.findData(best.uuid)
        self.gpu.setCurrentIndex(max(preferred, 0))

    def add_paths(self, paths: Iterable[str | Path]) -> None:
        known = {str(path) for path in self._paths}
        added = False
        for raw in paths:
            path = Path(raw)
            if str(path) not in known and (path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES):
                self._paths.append(path)
                known.add(str(path))
                added = True
        self._refresh_summary()
        if added and self.auto_start.isChecked():
            self.arm_auto_start()

    def clear_images(self) -> None:
        self.cancel_countdown()
        self._paths.clear()
        self._refresh_summary()

    def input_paths(self) -> tuple[Path, ...]:
        return tuple(self._paths)

    def image_count(self) -> int:
        return count_images(self._paths)

    def minimum_images(self) -> int:
        kind = self.training_preset.currentData()
        return load_preset_profile(PresetKind(kind)).quality_gate.hard_minimum

    # Start ----------------------------------------------------------------------------

    def build_request(self) -> QuickStartRequest:
        if self.selected_preset() is None:
            raise ValueError("Choose a base model.")
        count = self.image_count()
        minimum = self.minimum_images()
        if count < minimum:
            raise ValueError(f"Add at least {minimum} images for this LoRA type (found {count}).")
        gpu_uuid = str(self.gpu.currentData() or "")
        if not gpu_uuid:
            raise ValueError("No compatible NVIDIA GPU is available. Open Setup to check it.")
        return QuickStartRequest(
            preset_id=self.selected_preset_id(),
            training_preset=self.training_preset.currentData(),
            input_paths=self.input_paths(),
            gpu_uuid=gpu_uuid,
            lora_name=self.lora_name.text(),
            trigger_token=self.trigger_token.text(),
            quality_mode=self.quality_mode.isChecked(),
            backend_mode=self._backend_mode,
        )

    def request_start(self) -> None:
        self.cancel_countdown()
        try:
            request = self.build_request()
        except ValidationError as error:
            set_role(self.message, "error")
            self.message.setText(
                "Please fix: " + "; ".join(str(item["msg"]) for item in error.errors())
            )
            return
        except ValueError as error:
            set_role(self.message, "error")
            self.message.setText(str(error))
            return
        set_role(self.message, "success")
        self.message.setText("Starting…")
        self.start_requested.emit(request)

    def arm_auto_start(self) -> None:
        try:
            self.build_request()
        except (ValidationError, ValueError) as error:
            set_role(self.message, "error")
            self.message.setText(str(error).splitlines()[0])
            return
        if self.auto_start_delay_seconds <= 0:
            self.request_start()
            return
        self._countdown_remaining = self.auto_start_delay_seconds
        self.cancel_countdown_button.setVisible(True)
        self._show_countdown()
        self._timer.start()

    def countdown_active(self) -> bool:
        return self._timer.isActive()

    def cancel_countdown(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            set_role(self.message, "muted")
            self.message.setText("Automatic start cancelled. Press Start training when ready.")
        self.cancel_countdown_button.setVisible(False)

    def _tick(self) -> None:
        self._countdown_remaining -= 1
        if self._countdown_remaining <= 0:
            self._timer.stop()
            self.cancel_countdown_button.setVisible(False)
            self.request_start()
            return
        self._show_countdown()

    def _show_countdown(self) -> None:
        set_role(self.message, "success")
        self.message.setText(
            f"Training starts automatically in {self._countdown_remaining} s. "
            "Press Cancel to change something first."
        )

    def set_busy(self, busy: bool) -> None:
        if busy:
            self.cancel_countdown()
        for widget in (
            self.start_button,
            self.preset_list,
            self.add_folder_button,
            self.add_files_button,
            self.clear_button,
        ):
            widget.setEnabled(not busy)
        self.drop_zone.setAcceptDrops(not busy)
        self.start_button.setText("Running…" if busy else "Start training")

    # Presentation ---------------------------------------------------------------------

    def _preset_changed(self, *_args: object) -> None:
        preset = self.selected_preset()
        if preset is None:
            self.preset_details.setText("Choose a base model.")
            return
        missing = int(preset.get("missing_bytes", 0) or 0)
        download = "already downloaded" if missing == 0 else f"{_gib(missing)} download on start"
        prediction = {
            "epsilon": "ε-prediction",
            "v_prediction": "v-prediction",
            "flow": "flow matching",
        }.get(str(preset.get("prediction", "")), str(preset.get("prediction", "")))
        card = str(preset.get("model_card_url", ""))
        # Rich-text link colours are fixed when the text is set, so take the current
        # theme's text colour explicitly (re-rendered on every theme change).
        link_color = self.preset_details.palette().color(QPalette.ColorRole.WindowText).name()
        self.preset_details.setText(
            f"<b>{preset.get('label', '')}</b> — {str(preset.get('family', '')).upper()}, "
            f"{prediction}, {download}<br>{preset.get('summary', '')}<br>"
            f"License: {preset.get('license_name', '')}"
            + (f' · <a href="{card}" style="color:{link_color}">model card</a>' if card else "")
        )

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in {QEvent.Type.PaletteChange, QEvent.Type.StyleChange}:
            self._preset_changed()

    def _refresh_summary(self, *_args: object) -> None:
        if not self._paths:
            self.image_summary.setText("No images yet.")
            return
        count = self.image_count()
        folders = sum(1 for path in self._paths if path.is_dir())
        files = len(self._paths) - folders
        parts = []
        if folders:
            parts.append(f"{folders} folder{'s' if folders != 1 else ''}")
        if files:
            parts.append(f"{files} file{'s' if files != 1 else ''}")
        self.image_summary.setText(f"{count} images from {' and '.join(parts)}")

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose training image folder")
        if path:
            self.add_paths((path,))

    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose training images", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if paths:
            self.add_paths(paths)
