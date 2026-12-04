"""Settings page: AI assistant provider and Stable Diffusion destinations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lora_factory.gui.theme import set_role

DESTINATIONS = (
    ("a1111", "AUTOMATIC1111 LoRA folder"),
    ("forge", "Forge LoRA folder"),
    ("comfyui", "ComfyUI LoRA folder"),
)


class AssistantSettingsPanel(QWidget):
    """Provider selection for the advisory AI reviews; keys are stored DPAPI-encrypted."""

    save_requested = Signal(object)
    key_save_requested = Signal(str, str)
    key_delete_requested = Signal(str)
    test_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._providers: dict[str, dict[str, Any]] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        section = QLabel("AI assistant")
        section.setProperty("role", "section")
        layout.addWidget(section)
        explanation = QLabel(
            "Reviews tags, the training plan and the final checkpoint. Its advice is always "
            "checked by local rules, and training continues with local rules when it is "
            "unavailable. Only sanitized data and resized, metadata-free image copies are sent."
        )
        explanation.setWordWrap(True)
        explanation.setProperty("role", "muted")
        layout.addWidget(explanation)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.provider = QComboBox()
        self.provider.setObjectName("assistantProvider")
        self.provider.currentIndexChanged.connect(self._provider_changed)
        form.addRow("Provider", self.provider)
        self.model = QLineEdit()
        self.model.setObjectName("assistantModel")
        form.addRow("Model", self.model)
        self.base_url = QLineEdit()
        self.base_url.setObjectName("assistantBaseUrl")
        form.addRow("API base URL", self.base_url)
        self.api_key_env = QLineEdit()
        self.api_key_env.setObjectName("assistantKeyEnv")
        form.addRow("Key variable", self.api_key_env)
        key_row = QWidget()
        key_layout = QHBoxLayout(key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        self.api_key = QLineEdit()
        self.api_key.setObjectName("assistantApiKey")
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("Paste a key to save it for this Windows user")
        self.save_key_button = QPushButton("Save key")
        self.save_key_button.setObjectName("assistantSaveKey")
        self.save_key_button.clicked.connect(self._save_key)
        self.delete_key_button = QPushButton("Remove saved key")
        self.delete_key_button.setObjectName("assistantDeleteKey")
        self.delete_key_button.clicked.connect(
            lambda: self.key_delete_requested.emit(self.selected_provider())
        )
        key_layout.addWidget(self.api_key, 1)
        key_layout.addWidget(self.save_key_button)
        key_layout.addWidget(self.delete_key_button)
        form.addRow("API key", key_row)
        self.send_images = QCheckBox("Send resized image copies (needed for tag refinement)")
        self.send_images.setObjectName("assistantSendImages")
        self.send_images.setChecked(True)
        form.addRow("", self.send_images)
        layout.addLayout(form)
        self.status = QLabel()
        self.status.setObjectName("assistantStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.save_button = QPushButton("Save AI settings")
        self.save_button.setObjectName("assistantSave")
        self.save_button.clicked.connect(lambda: self.save_requested.emit(self.values()))
        self.test_button = QPushButton("Test connection")
        self.test_button.setObjectName("assistantTest")
        self.test_button.clicked.connect(self.test_requested)
        actions.addWidget(self.save_button)
        actions.addWidget(self.test_button)
        actions.addStretch()
        layout.addLayout(actions)

    def set_providers(self, values: Iterable[Mapping[str, Any]]) -> None:
        current = self.selected_provider()
        self.provider.blockSignals(True)
        self.provider.clear()
        self._providers.clear()
        for value in values:
            provider = str(value.get("provider", ""))
            self._providers[provider] = dict(value)
            self.provider.addItem(str(value.get("label", provider)), provider)
        index = self.provider.findData(current)
        self.provider.setCurrentIndex(max(index, 0))
        self.provider.blockSignals(False)
        self._provider_changed()

    def set_state(self, state: Mapping[str, Any]) -> None:
        provider = str(state.get("provider", ""))
        index = self.provider.findData(provider)
        if index >= 0:
            self.provider.blockSignals(True)
            self.provider.setCurrentIndex(index)
            self.provider.blockSignals(False)
        self.model.setText(str(state.get("model", "")))
        self.base_url.setText(str(state.get("base_url", "")))
        self.api_key_env.setText(str(state.get("api_key_env", "")))
        self.send_images.setChecked(bool(state.get("send_images", True)))
        self._provider_changed(keep_text=True)
        if "detail" in state:
            set_role(self.status, "success" if state.get("ready") else "error")
            ready = "Ready" if state.get("ready") else "Not ready"
            self.status.setText(f"{ready}: {state.get('label', '')} — {state.get('detail', '')}")

    def selected_provider(self) -> str:
        return str(self.provider.currentData() or "")

    def values(self) -> dict[str, Any]:
        return {
            "provider": self.selected_provider(),
            "model": self.model.text().strip(),
            "base_url": self.base_url.text().strip(),
            "api_key_env": self.api_key_env.text().strip(),
            "send_images": self.send_images.isChecked(),
        }

    def show_message(self, message: str, *, error: bool = False) -> None:
        set_role(self.status, "error" if error else "success")
        self.status.setText(message)

    def set_busy(self, busy: bool) -> None:
        for button in (
            self.save_button,
            self.test_button,
            self.save_key_button,
            self.delete_key_button,
        ):
            button.setEnabled(not busy)

    def _save_key(self) -> None:
        secret = self.api_key.text()
        self.api_key.clear()
        if secret.strip():
            self.key_save_requested.emit(self.selected_provider(), secret)

    def _provider_changed(self, *_args: object, keep_text: bool = False) -> None:
        info = self._providers.get(self.selected_provider(), {})
        configurable = info.get("provider") not in {"codex_cli", "none", None}
        for widget in (self.model, self.base_url, self.api_key_env, self.api_key):
            widget.setEnabled(configurable)
        self.save_key_button.setEnabled(configurable)
        self.delete_key_button.setEnabled(configurable and bool(info.get("key_saved")))
        self.send_images.setEnabled(info.get("provider") != "none")
        if not keep_text:
            self.model.clear()
            self.base_url.clear()
            self.api_key_env.clear()
        self.model.setPlaceholderText(
            str(info.get("default_model") or info.get("model_hint") or "Not used")
        )
        self.base_url.setPlaceholderText(str(info.get("default_base_url") or "Not used"))
        self.api_key_env.setPlaceholderText(str(info.get("default_key_env") or "Not used"))
        saved = " A key is saved." if info.get("key_saved") else ""
        self.api_key.setPlaceholderText(
            ("Paste a key to save it for this Windows user." + saved)
            if configurable
            else "Not used"
        )


class SettingsView(QWidget):
    """Manage explicit, allowlisted output copy destinations."""

    save_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._paths: dict[str, QLineEdit] = {}
        self._enabled: dict[str, QCheckBox] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Scroll so the AI and destination sections stay reachable at the minimum
        # window height.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        contents = QWidget()
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(0, 0, 12, 0)
        scroll.setWidget(contents)
        outer.addWidget(scroll)
        title = QLabel("Settings")
        title.setProperty("role", "title")
        layout.addWidget(title)
        self.assistant = AssistantSettingsPanel()
        layout.addWidget(self.assistant)
        destinations_title = QLabel("LoRA destinations")
        destinations_title.setProperty("role", "section")
        layout.addWidget(destinations_title)
        explanation = QLabel(
            "Register one or more Stable Diffusion LoRA folders. Copy actions use Application "
            "Services and never overwrite a different file silently."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        for kind, label in DESTINATIONS:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            enabled = QCheckBox("Enabled")
            enabled.setObjectName(f"destinationEnabled_{kind}")
            path = QLineEdit()
            path.setObjectName(f"destinationPath_{kind}")
            browse = QPushButton("Browse…")
            browse.clicked.connect(
                lambda checked=False, destination=kind: self._choose(destination)
            )
            row_layout.addWidget(enabled)
            row_layout.addWidget(path)
            row_layout.addWidget(browse)
            form.addRow(label, row)
            self._enabled[kind] = enabled
            self._paths[kind] = path
        layout.addLayout(form)
        self.status = QLabel()
        self.status.setObjectName("settingsStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        save = QPushButton("Save destinations")
        save.setObjectName("saveDestinations")
        save.clicked.connect(lambda: self.save_requested.emit(self.destinations()))
        layout.addWidget(save)
        layout.addStretch()

    def set_destinations(self, values: Iterable[Mapping[str, object] | object]) -> None:
        for raw in values:
            if isinstance(raw, Mapping):
                kind = str(raw.get("kind", ""))
                root = raw.get("root", raw.get("path", ""))
                enabled = bool(raw.get("enabled", True))
            else:
                kind = str(getattr(raw, "kind", ""))
                root = getattr(raw, "root", getattr(raw, "path", ""))
                enabled = bool(getattr(raw, "enabled", True))
            kind = kind.rsplit(".", maxsplit=1)[-1].casefold()
            if kind in self._paths:
                self._paths[kind].setText(str(root))
                self._enabled[kind].setChecked(enabled)

    def destinations(self) -> list[dict[str, object]]:
        values: list[dict[str, object]] = []
        for kind, _ in DESTINATIONS:
            raw_path = self._paths[kind].text().strip()
            if not raw_path:
                continue
            values.append(
                {
                    "kind": kind,
                    "root": Path(raw_path),
                    "enabled": self._enabled[kind].isChecked(),
                }
            )
        return values

    def saved(self) -> None:
        set_role(self.status, "success")
        self.status.setText("Destinations saved.")

    def save_failed(self, message: str) -> None:
        set_role(self.status, "error")
        self.status.setText(message)

    def _choose(self, kind: str) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Choose LoRA destination", self._paths[kind].text()
        )
        if selected:
            self._paths[kind].setText(selected)
