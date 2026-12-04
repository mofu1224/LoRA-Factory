"""Settings page: AI assistant provider and Stable Diffusion destinations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtGui import QStandardItemModel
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
    """Choose the AI provider (CLI or API), then its model and reasoning effort.

    CLI providers are selectable only when the CLI is installed on this PC.
    Selecting a provider asks the application to list its models and effort
    levels (``models_requested``); the lists arrive through ``set_models``.
    """

    save_requested = Signal(object)
    key_save_requested = Signal(str, str)
    key_delete_requested = Signal(str)
    test_requested = Signal()
    models_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._providers: dict[str, dict[str, Any]] = {}
        self._catalog: dict[str, Any] = {}
        self._pending_model = ""
        self._pending_effort = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        section = QLabel("AI assistant")
        section.setProperty("role", "section")
        layout.addWidget(section)
        explanation = QLabel(
            "Reviews tags, the training plan and the final checkpoint. Use a CLI you are "
            "signed in to (Codex, Claude Code, Antigravity) or an API key. Its advice is always "
            "checked by local rules, and training continues with local rules when it is "
            "unavailable. Only sanitized data and resized, metadata-free image copies are sent."
        )
        explanation.setWordWrap(True)
        explanation.setProperty("role", "muted")
        layout.addWidget(explanation)
        self._form = QFormLayout()
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.provider = QComboBox()
        self.provider.setObjectName("assistantProvider")
        self.provider.currentIndexChanged.connect(self._provider_changed)
        self._form.addRow("Provider", self.provider)

        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        self.model = QComboBox()
        self.model.setObjectName("assistantModel")
        self.model.setEditable(True)
        self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model.currentIndexChanged.connect(self._model_changed)
        self.refresh_models_button = QPushButton("Refresh list")
        self.refresh_models_button.setObjectName("assistantRefreshModels")
        self.refresh_models_button.clicked.connect(self.request_models)
        model_layout.addWidget(self.model, 1)
        model_layout.addWidget(self.refresh_models_button)
        self._form.addRow("Model", model_row)
        self.effort = QComboBox()
        self.effort.setObjectName("assistantEffort")
        self._form.addRow("Effort", self.effort)
        self.models_status = QLabel()
        self.models_status.setObjectName("assistantModelsStatus")
        self.models_status.setProperty("role", "muted")
        # One line: a wrapped label in an empty-label form row collapses to a narrow column.
        self.models_status.setWordWrap(False)
        self._form.addRow("", self.models_status)

        self.executable = QLineEdit()
        self.executable.setObjectName("assistantExecutable")
        self._form.addRow("CLI path", self.executable)
        self.base_url = QLineEdit()
        self.base_url.setObjectName("assistantBaseUrl")
        self._form.addRow("API base URL", self.base_url)
        self.api_key_env = QLineEdit()
        self.api_key_env.setObjectName("assistantKeyEnv")
        self._form.addRow("Key variable", self.api_key_env)
        self._key_row = QWidget()
        key_layout = QHBoxLayout(self._key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        self.api_key = QLineEdit()
        self.api_key.setObjectName("assistantApiKey")
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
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
        self._form.addRow("API key", self._key_row)
        self.send_images = QCheckBox("Send resized image copies (needed for tag refinement)")
        self.send_images.setObjectName("assistantSendImages")
        self.send_images.setChecked(True)
        self._form.addRow("", self.send_images)
        layout.addLayout(self._form)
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

    # Providers ------------------------------------------------------------------------

    def set_providers(self, values: Iterable[Mapping[str, Any]]) -> None:
        current = self.selected_provider()
        self.provider.blockSignals(True)
        self.provider.clear()
        self._providers.clear()
        item_model = self.provider.model()
        for value in values:
            provider = str(value.get("provider", ""))
            self._providers[provider] = dict(value)
            installed = bool(value.get("installed", True))
            label = str(value.get("label", provider))
            self.provider.addItem(label if installed else f"{label} — not installed", provider)
            if not installed and isinstance(item_model, QStandardItemModel):
                item = item_model.item(self.provider.count() - 1)
                if item is not None:
                    item.setEnabled(False)
                    item.setToolTip(str(value.get("install_hint", "")))
        index = self.provider.findData(current)
        self.provider.setCurrentIndex(max(index, 0))
        self.provider.blockSignals(False)
        self._apply_provider_layout(keep_text=True)

    def provider_installed(self, provider: str) -> bool:
        return bool(self._providers.get(provider, {}).get("installed", True))

    def set_state(self, state: Mapping[str, Any]) -> None:
        provider = str(state.get("provider", ""))
        index = self.provider.findData(provider)
        if index >= 0:
            self.provider.blockSignals(True)
            self.provider.setCurrentIndex(index)
            self.provider.blockSignals(False)
        self._pending_model = str(state.get("model", ""))
        self._pending_effort = str(state.get("effort", ""))
        self.model.setEditText(self._pending_model)
        self._fill_efforts(self._catalog_efforts_for(self._pending_model), self._pending_effort)
        self.base_url.setText(str(state.get("base_url", "")))
        self.api_key_env.setText(str(state.get("api_key_env", "")))
        self.executable.setText(str(state.get("executable", "")))
        self.send_images.setChecked(bool(state.get("send_images", True)))
        self._apply_provider_layout(keep_text=True)
        if "detail" in state:
            set_role(self.status, "success" if state.get("ready") else "error")
            ready = "ready" if state.get("ready") else "not ready"
            self.status.setText(
                f"Saved setting ({ready}): {state.get('label', '')} — {state.get('detail', '')}"
            )

    def selected_provider(self) -> str:
        return str(self.provider.currentData() or "")

    def selected_model(self) -> str:
        text = self.model.currentText().strip()
        index = self.model.findText(text)
        if index >= 0:
            # A listed entry: its data is the model ID ("" for "Default").
            return str(self.model.itemData(index) or "")
        return text.split(" — ", 1)[0].strip()  # a model ID typed by hand

    def selected_effort(self) -> str:
        return str(self.effort.currentData() or "")

    def values(self) -> dict[str, Any]:
        return {
            "provider": self.selected_provider(),
            "model": self.selected_model(),
            "effort": self.selected_effort(),
            "base_url": self.base_url.text().strip(),
            "api_key_env": self.api_key_env.text().strip(),
            "executable": self.executable.text().strip(),
            "send_images": self.send_images.isChecked(),
        }

    # Models and effort ----------------------------------------------------------------

    def request_models(self) -> None:
        info = self._providers.get(self.selected_provider(), {})
        if self.selected_provider() == "none":
            self.models_status.setText("No AI is used.")
            return
        if not info.get("installed", True):
            self.models_status.setText(str(info.get("install_hint", "Not installed.")))
            return
        self.models_status.setText("Listing models…")
        self.refresh_models_button.setEnabled(False)
        self.models_requested.emit(self.values())

    def set_models(self, catalog: Mapping[str, Any]) -> None:
        self.refresh_models_button.setEnabled(True)
        if str(catalog.get("provider", "")) != self.selected_provider():
            return  # an answer for a provider the user has already left
        self._catalog = dict(catalog)
        wanted = self.selected_model() or self._pending_model
        models = [item for item in catalog.get("models", ()) if isinstance(item, Mapping)]
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem("Default (provider setting)", "")
        for item in models:
            model_id = str(item.get("id", ""))
            label = str(item.get("label", model_id))
            self.model.addItem(model_id if label == model_id else f"{model_id} — {label}", model_id)
        index = self.model.findData(wanted) if wanted else 0
        if index >= 0:
            self.model.setCurrentIndex(index)
        else:
            self.model.setEditText(wanted)  # a custom model ID typed by the user
        self.model.blockSignals(False)
        self._fill_efforts(
            self._catalog_efforts_for(wanted), self.selected_effort() or self._pending_effort
        )
        error = str(catalog.get("error", ""))
        if error:
            self.models_status.setText(error)
        else:
            source = str(catalog.get("source", ""))
            self.models_status.setText(
                f"{len(models)} models available. You can also type a model ID."
            )
            self.models_status.setToolTip(f"Listed with: {source}" if source else "")

    def set_models_failed(self, message: str) -> None:
        self.refresh_models_button.setEnabled(True)
        self.models_status.setText(f"Could not list models: {message}")

    def _catalog_efforts_for(self, model_id: str) -> tuple[tuple[str, ...], str]:
        for item in self._catalog.get("models", ()):
            if isinstance(item, Mapping) and item.get("id") == model_id and item.get("efforts"):
                return tuple(str(level) for level in item["efforts"]), str(
                    item.get("default_effort", "")
                )
        return tuple(str(level) for level in self._catalog.get("efforts", ())), ""

    def _fill_efforts(self, choices: tuple[tuple[str, ...], str], wanted: str) -> None:
        efforts, default = choices
        self.effort.clear()
        self.effort.addItem(f"Default ({default})" if default else "Default", "")
        for level in efforts:
            self.effort.addItem(level, level)
        if wanted and self.effort.findData(wanted) < 0:
            self.effort.addItem(wanted, wanted)  # keep a saved value the list no longer has
        self.effort.setCurrentIndex(max(self.effort.findData(wanted), 0))
        self.effort.setEnabled(bool(efforts) or bool(wanted))

    def _model_changed(self, *_args: object) -> None:
        self._fill_efforts(self._catalog_efforts_for(self.selected_model()), self.selected_effort())

    # Layout ---------------------------------------------------------------------------

    def show_message(self, message: str, *, error: bool = False) -> None:
        set_role(self.status, "error" if error else "success")
        self.status.setText(message)

    def set_busy(self, busy: bool) -> None:
        for button in (
            self.save_button,
            self.save_key_button,
            self.delete_key_button,
        ):
            button.setEnabled(not busy)
        # "None" never calls an AI, so there is nothing to test.
        self.test_button.setEnabled(not busy and self.selected_provider() != "none")

    def _save_key(self) -> None:
        secret = self.api_key.text()
        self.api_key.clear()
        if secret.strip():
            self.key_save_requested.emit(self.selected_provider(), secret)

    def _provider_changed(self, *_args: object) -> None:
        self._catalog = {}
        self._pending_model = ""
        self._pending_effort = ""
        self._apply_provider_layout(keep_text=False)
        self.request_models()

    def _apply_provider_layout(self, *, keep_text: bool) -> None:
        info = self._providers.get(self.selected_provider(), {})
        provider = info.get("provider")
        is_cli = bool(info.get("is_cli"))
        uses_api = provider not in {"none", None} and not is_cli
        disabled = provider == "none"
        for row in (self.base_url, self.api_key_env, self._key_row):
            self._form.setRowVisible(row, uses_api)
        self._form.setRowVisible(self.executable, is_cli)
        for widget in (self.model, self.effort, self.refresh_models_button, self.test_button):
            widget.setEnabled(not disabled)
        self.send_images.setEnabled(not disabled)
        self.delete_key_button.setEnabled(uses_api and bool(info.get("key_saved")))
        if not keep_text:
            self.model.clear()
            self.model.setEditText("")
            self.effort.clear()
            self.base_url.clear()
            self.api_key_env.clear()
            self.executable.clear()
            self.models_status.clear()
        line_edit = self.model.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(
                str(info.get("default_model") or info.get("model_hint") or "Not used")
            )
        self.base_url.setPlaceholderText(str(info.get("default_base_url") or "Not used"))
        self.api_key_env.setPlaceholderText(str(info.get("default_key_env") or "Not used"))
        self.executable.setPlaceholderText("Found automatically on PATH")
        saved = " A key is saved." if info.get("key_saved") else ""
        self.api_key.setPlaceholderText("Paste a key to save it for this Windows user." + saved)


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
