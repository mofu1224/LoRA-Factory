"""Rebuilt GUI shell: theme, non-blocking startup, and family-aware project editing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSize, Qt
from safetensors.numpy import save_file

from lora_factory.application import service as application_service
from lora_factory.application.service import LoRAFactoryController, default_app_settings
from lora_factory.config.models import AppSettings, ProjectConfig
from lora_factory.gui.images import clear_thumbnail_cache, load_scaled_pixmap
from lora_factory.gui.main_window import MainWindow
from lora_factory.gui.theme import DARK, LIGHT, build_stylesheet
from lora_factory.model.families import ComponentRole, ModelFamily

GPU_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class ShellController:
    def __init__(self, *, theme: str = "light", fail_save: bool = False) -> None:
        self.settings = SimpleNamespace(ui_theme=theme, destinations=())
        self.saved_themes: list[str] = []
        self.fail_save = fail_save
        self.setup_calls = 0

    def discover_gpus(self) -> Sequence[object]:
        return (
            {
                "uuid": GPU_UUID,
                "index": 0,
                "name": "RTX 5070 Ti",
                "total_vram_mb": 16384,
                "free_vram_mb": 15000,
                "capability_major": 12,
                "capability_minor": 0,
                "compatible": True,
            },
        )

    def setup_checks(self) -> Sequence[Mapping[str, Any]]:
        self.setup_calls += 1
        return ({"name": "Managed Training Runtime", "status": "ok", "detail": "ready"},)

    def recent_projects(self) -> Sequence[Mapping[str, Any]]:
        return ()

    def save_ui_theme(self, theme: str) -> None:
        if self.fail_save:
            raise OSError("settings.json is read-only")
        self.saved_themes.append(theme)


def _window(qtbot: Any, controller: object, **kwargs: Any) -> MainWindow:
    window = MainWindow(controller, **kwargs)  # type: ignore[arg-type]
    qtbot.addWidget(window)
    return window


def test_theme_is_restored_toggled_saved_and_rolled_back(qtbot: Any) -> None:
    controller = ShellController(theme="dark")
    window = _window(qtbot, controller)

    assert window.theme == "dark"
    assert window.theme_toggle.isChecked()
    assert window.theme_toggle.accessibleName() == "Switch to light theme"
    assert DARK.background in window.styleSheet()

    qtbot.mouseClick(window.theme_toggle, Qt.MouseButton.LeftButton)
    assert window.theme == "light"
    assert controller.saved_themes == ["light"]
    assert LIGHT.background in window.styleSheet()

    window.theme_toggle.setFocus()
    qtbot.keyClick(window.theme_toggle, Qt.Key.Key_Return)
    assert window.theme == "dark"
    assert controller.saved_themes == ["light", "dark"]

    failing = ShellController(theme="light", fail_save=True)
    other = _window(qtbot, failing)
    qtbot.mouseClick(other.theme_toggle, Qt.MouseButton.LeftButton)
    assert other.theme == "light"
    assert not other.theme_toggle.isChecked()
    assert "Could not save the theme" in other.statusBar().currentMessage()


def test_both_themes_style_every_role_without_hue() -> None:
    for palette in (LIGHT, DARK):
        sheet = build_stylesheet(palette)
        for selector in ('role="title"', 'role="error"', 'primary="true"', 'nav="true"'):
            assert selector in sheet
        for value in (palette.background, palette.surface, palette.text, palette.border):
            red, green, blue = value[1:3], value[3:5], value[5:7]
            assert red == green == blue


def test_background_startup_paints_first_and_routes_after_probes(qtbot: Any) -> None:
    controller = ShellController()
    window = _window(qtbot, controller, background_startup=True)
    window.show()

    with qtbot.waitSignal(window.startup_finished, timeout=5000):
        pass

    assert controller.setup_calls == 1
    assert window.setup_view.ready
    assert window.pages.currentWidget() is window.project_editor
    assert window.project_button.isChecked()
    assert window.project_editor._gpu_checkboxes[GPU_UUID].isEnabled()


def test_navigation_buttons_follow_the_current_page(qtbot: Any) -> None:
    window = _window(qtbot, ShellController())
    window.show()

    qtbot.mouseClick(window.dataset_button, Qt.MouseButton.LeftButton)
    assert window.pages.currentWidget() is window.dataset_review
    assert window.dataset_button.isChecked()
    window.pages.setCurrentWidget(window.settings_view)
    assert window.settings_button.isChecked()
    assert not window.dataset_button.isChecked()


def test_project_editor_detects_anima_and_requires_its_components(
    qtbot: Any, tmp_path: Path
) -> None:
    model = tmp_path / "anima-base-v1.0.safetensors"
    save_file(
        {
            "net.blocks.0.self_attn.q_proj.weight": np.zeros((1,), dtype=np.float32),
            "net.llm_adapter.out_proj.weight": np.zeros((1,), dtype=np.float32),
        },
        model,
    )
    window = _window(qtbot, ShellController())
    window.show()
    editor = window.project_editor
    editor.lora_name.setText("Anima LoRA")
    editor.trigger_token.setText("anima_token")
    editor.base_model.setText(str(model))
    editor.refresh_model_inspection()
    editor.add_training_paths((tmp_path,))
    editor.output_folder.setText(str(tmp_path / "out"))
    editor.select_gpu_automatically()

    assert "Family: Anima" in editor.model_summary.text()
    assert "flow" in editor.model_summary.text()
    for role in (ComponentRole.QWEN3, ComponentRole.VAE):
        assert editor._component_rows[role].isVisible()
    assert not editor.prediction_type.isVisible()

    editor.validate_and_start()
    assert "needs" in editor.validation_message.text()
    assert "Qwen3" in editor.validation_message.text()

    for role in (ComponentRole.QWEN3, ComponentRole.VAE):
        component = tmp_path / f"{role.value}.safetensors"
        component.write_bytes(b"x")
        editor._component_inputs[role].setText(str(component))
    with qtbot.waitSignal(editor.start_requested, timeout=1000) as emitted:
        editor.validate_and_start()
    config = emitted.args[0]
    assert isinstance(config, ProjectConfig)
    assert config.model_family is None
    assert config.prediction_type is None
    assert config.model_components.qwen3 == tmp_path / "qwen3.safetensors"

    editor.clear_form()
    assert editor._component_inputs[ComponentRole.QWEN3].text() == ""
    editor.load_project(config.model_dump(mode="json"))
    assert editor._component_inputs[ComponentRole.VAE].text() == str(tmp_path / "vae.safetensors")
    assert editor.selected_family() is ModelFamily.ANIMA


def test_project_editor_explains_out_of_scope_models(qtbot: Any, tmp_path: Path) -> None:
    model = tmp_path / "flux1-dev.safetensors"
    save_file(
        {
            "double_blocks.0.img_attn.qkv.weight": np.zeros((1,), dtype=np.float32),
            "single_blocks.0.linear1.weight": np.zeros((1,), dtype=np.float32),
        },
        model,
    )
    window = _window(qtbot, ShellController())
    editor = window.project_editor
    editor.base_model.setText(str(model))
    editor.refresh_model_inspection()

    summary = editor.model_summary.text()
    assert summary.startswith("UNSUPPORTED")
    assert "FLUX.1 is not supported" in summary
    editor.load_project({"lora_name": "old", "model_family": "flux"})
    assert editor.model_family.currentData() is None


def test_real_controller_persists_theme_in_portable_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app_root = tmp_path / "portable-app"
    monkeypatch.setattr(application_service, "application_root", lambda: app_root)
    controller = LoRAFactoryController(
        AppSettings(
            projects_root=app_root / "Project",
            managed_runtime_root=app_root / "runtime",
            codex_runtime_root=app_root / "data" / "codex-scratch",
        )
    )

    controller.save_ui_theme("dark")

    assert controller.settings.ui_theme == "dark"
    assert default_app_settings().ui_theme == "dark"
    with pytest.raises(ValueError, match="ui_theme"):
        controller.save_ui_theme("sepia")
    assert default_app_settings().ui_theme == "dark"


def test_thumbnails_are_decoded_at_icon_size(qtbot: Any, tmp_path: Path) -> None:
    del qtbot  # QApplication is required for QPixmap.
    clear_thumbnail_cache()
    large = tmp_path / "large.png"
    Image.new("RGB", (2400, 1600), (40, 40, 40)).save(large)

    pixmap = load_scaled_pixmap(large, QSize(96, 96))
    again = load_scaled_pixmap(large, QSize(96, 96))

    assert (pixmap.width(), pixmap.height()) == (96, 64)
    assert again.cacheKey() == pixmap.cacheKey()
    assert load_scaled_pixmap(tmp_path / "missing.png", QSize(96, 96)).isNull()
