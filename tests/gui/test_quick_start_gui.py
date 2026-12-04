"""Quick Start page, its automatic start, and the AI provider settings panel."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent

from lora_factory.config.models import BackendMode, PresetKind, QuickStartRequest
from lora_factory.gui.main_window import MainWindow
from lora_factory.gui.quick_start_view import QuickStartView, count_images

GPU_A = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
GPU_B = "GPU-bbbbbbbb-bbbb-cccc-dddd-eeeeeeeeeeee"

PRESETS = (
    {
        "preset_id": "illustrious-xl-v0.1",
        "label": "Illustrious-XL v0.1",
        "group": "illustrious",
        "group_label": "Illustrious (SDXL)",
        "family": "sdxl",
        "prediction": "epsilon",
        "summary": "Original Illustrious base.",
        "license_name": "Fair AI Public License 1.0-SD",
        "model_card_url": "https://huggingface.co/example/illustrious",
        "download_bytes": 6_938_040_760,
        "missing_bytes": 6_938_040_760,
        "recommended": True,
        "default": False,
    },
    {
        "preset_id": "anima-base-v1.0",
        "label": "Anima Base v1.0",
        "group": "anima",
        "group_label": "Anima",
        "family": "anima",
        "prediction": "flow",
        "summary": "2B anime DiT.",
        "license_name": "CircleStone Labs Non-Commercial License",
        "model_card_url": "https://huggingface.co/example/anima",
        "download_bytes": 5_628_159_670,
        "missing_bytes": 0,
        "recommended": False,
        "default": True,
    },
)

GPUS = (
    {
        "uuid": GPU_A,
        "index": 0,
        "name": "RTX 5070 Ti",
        "total_vram_mb": 16384,
        "free_vram_mb": 15000,
        "capability_major": 12,
        "capability_minor": 0,
        "compatible": True,
    },
    {
        "uuid": GPU_B,
        "index": 1,
        "name": "RTX 5080",
        "total_vram_mb": 16384,
        "free_vram_mb": 16000,
        "capability_major": 12,
        "capability_minor": 0,
        "compatible": True,
    },
)


def _idle(window: MainWindow) -> bool:
    return window._action_thread is None and window._models_thread is None


def _images(root: Path, count: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", (8, 8), (index, 0, 0)).save(root / f"{index}.png")
    (root / "notes.txt").write_text("ignored", encoding="utf-8")
    return root


class QuickController:
    def __init__(self) -> None:
        self.settings = SimpleNamespace(
            ui_theme="light", destinations=(), quick_start_gpu_uuid=GPU_A
        )
        self.requests: list[QuickStartRequest] = []
        self.thread_names: list[str] = []
        self.saved_assistant: list[dict[str, Any]] = []
        self.saved_keys: list[tuple[str, str]] = []
        self.state: dict[str, Any] = {
            "provider": "codex_cli",
            "model": "",
            "base_url": "",
            "api_key_env": "",
            "send_images": True,
            "label": "Codex CLI",
            "ready": True,
            "detail": "Checked by the Codex CLI setup checks",
            "remote": True,
        }

    def discover_gpus(self) -> Sequence[object]:
        return GPUS

    def setup_checks(self) -> Sequence[Mapping[str, Any]]:
        self.setup_calls = getattr(self, "setup_calls", 0) + 1
        return ({"name": "Managed Training Runtime", "status": "ok", "detail": "ready"},)

    def recent_projects(self) -> Sequence[Mapping[str, Any]]:
        return ()

    def model_presets(self) -> Sequence[Mapping[str, Any]]:
        return PRESETS

    def quick_start(
        self, request: QuickStartRequest, emit: Callable[[dict[str, Any]], None]
    ) -> Mapping[str, Any]:
        self.requests.append(request)
        self.thread_names.append(threading.current_thread().name)
        emit(
            {
                "event_type": "quick_start_project",
                "stage": "model_download",
                "message": "Created project",
                "details": {"project_id": "Quick Project"},
            }
        )
        return {"status": "completed", "project_id": "Quick Project", "final_model": "x"}

    def assistant_providers(self) -> Sequence[Mapping[str, Any]]:
        return (
            {
                "provider": "codex_cli",
                "label": "CLI · Codex",
                "remote": True,
                "is_cli": True,
                "installed": True,
            },
            {
                "provider": "claude_cli",
                "label": "CLI · Claude Code",
                "remote": True,
                "is_cli": True,
                "installed": True,
            },
            {
                "provider": "antigravity_cli",
                "label": "CLI · Antigravity (agy)",
                "remote": True,
                "is_cli": True,
                "installed": False,
                "install_hint": "Install the Antigravity CLI",
            },
            {
                "provider": "anthropic",
                "label": "Anthropic API (Claude)",
                "default_base_url": "https://api.anthropic.com/v1",
                "default_key_env": "ANTHROPIC_API_KEY",
                "default_model": "claude-sonnet-5-5",
                "requires_key": True,
                "remote": True,
                "key_saved": False,
            },
            {"provider": "ollama", "label": "Ollama (local)", "remote": False},
            {"provider": "none", "label": "None (local rules only)", "remote": False},
        )

    def assistant_state(self) -> Mapping[str, Any]:
        return dict(self.state)

    def save_assistant_settings(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        self.saved_assistant.append(dict(values))
        self.state.update(values)
        self.state["label"] = "Ollama (local)" if values["provider"] == "ollama" else "Other"
        self.state["remote"] = values["provider"] != "ollama"
        return dict(self.state)

    def save_assistant_key(self, provider: str, secret: str) -> Mapping[str, Any]:
        self.saved_keys.append((provider, secret))
        return dict(self.state)

    def test_assistant(self) -> Mapping[str, Any]:
        return {"provider": "codex_cli", "label": "Codex CLI", "ok": True, "duration_seconds": 1.2}

    def assistant_models(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        self.model_requests = [*getattr(self, "model_requests", []), dict(values)]
        if values["provider"] == "claude_cli":
            return {
                "provider": "claude_cli",
                "models": [
                    {"id": "opus", "label": "opus", "efforts": ["low", "high", "max"]},
                    {"id": "haiku", "label": "haiku", "efforts": []},
                ],
                "efforts": ["low", "medium", "high", "xhigh", "max"],
                "source": "claude --help",
                "error": "",
            }
        if values["provider"] == "codex_cli":
            return {
                "provider": "codex_cli",
                "models": [
                    {
                        "id": "gpt-test",
                        "label": "GPT Test",
                        "efforts": ["low", "medium", "high"],
                        "default_effort": "medium",
                    }
                ],
                "efforts": ["low", "medium", "high"],
                "source": "codex debug models",
                "error": "",
            }
        return {"provider": values["provider"], "models": [], "efforts": [], "error": ""}


def test_count_images_reads_files_folders_and_subfolders(tmp_path: Path) -> None:
    folder = _images(tmp_path / "set", 3)
    _images(folder / "10_extra", 2)
    single = tmp_path / "single.webp"
    Image.new("RGB", (4, 4)).save(single)
    assert count_images((folder, single, tmp_path / "missing.png")) == 6


def test_presets_are_grouped_and_default_follows_last_choice(qtbot: Any) -> None:
    view = QuickStartView()
    qtbot.addWidget(view)
    view.set_presets(PRESETS)

    texts = [view.preset_list.item(row).text() for row in range(view.preset_list.count())]
    assert texts[0] == "ILLUSTRIOUS (SDXL)"
    assert "Recommended" in texts[1] and "Downloads 6.9 GB" in texts[1]
    assert "Downloaded" in texts[3]
    assert view.selected_preset_id() == "anima-base-v1.0"
    assert "Non-Commercial" in view.preset_details.text()
    assert "flow matching" in view.preset_details.text()
    view.select_preset("illustrious-xl-v0.1")
    assert "6.9 GB download on start" in view.preset_details.text()


def test_gpu_choice_prefers_the_remembered_gpu(qtbot: Any) -> None:
    view = QuickStartView()
    qtbot.addWidget(view)
    view.set_gpus(GPUS, GPU_A)
    assert view.gpu.currentData() == GPU_A
    view.set_gpus(GPUS)
    assert view.gpu.currentData() == GPU_B  # most free VRAM when nothing is remembered
    view.set_gpus(())
    assert view.gpu.currentData() == ""


def test_dropping_images_arms_a_cancellable_countdown(qtbot: Any, tmp_path: Path) -> None:
    view = QuickStartView()
    qtbot.addWidget(view)
    view.set_presets(PRESETS)
    view.set_gpus(GPUS, GPU_A)
    folder = _images(tmp_path / "Hero", 8)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(folder))])
    drop = QDropEvent(
        QPointF(10, 10),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.drop_zone.dropEvent(drop)

    assert view.input_paths() == (folder,)
    assert view.image_summary.text() == "8 images from 1 folder"
    assert view.countdown_active()
    assert "starts automatically in 5 s" in view.message.text()
    view.cancel_countdown()
    assert not view.countdown_active()
    assert "cancelled" in view.message.text()


def test_too_few_images_never_auto_start(qtbot: Any, tmp_path: Path) -> None:
    view = QuickStartView()
    qtbot.addWidget(view)
    view.set_presets(PRESETS)
    view.set_gpus(GPUS)
    view.auto_start_delay_seconds = 0
    with qtbot.assertNotEmitted(view.start_requested):
        view.add_paths((_images(tmp_path / "few", 3),))
    assert "at least 8 images" in view.message.text()
    assert not view.countdown_active()

    view.training_preset.setCurrentIndex(view.training_preset.findData(PresetKind.STYLE))
    view.add_paths((_images(tmp_path / "more", 10),))
    assert "at least 16 images" in view.message.text()


def test_auto_start_emits_a_complete_request(qtbot: Any, tmp_path: Path) -> None:
    view = QuickStartView()
    qtbot.addWidget(view)
    view.set_presets(PRESETS)
    view.set_gpus(GPUS, GPU_A)
    view.set_backend_mode(BackendMode.FAKE)
    view.auto_start_delay_seconds = 0
    view.lora_name.setText("My Hero")
    folder = _images(tmp_path / "Hero", 8)

    with qtbot.waitSignal(view.start_requested, timeout=1000) as emitted:
        view.add_paths((folder,))

    request = emitted.args[0]
    assert isinstance(request, QuickStartRequest)
    assert request.preset_id == "anima-base-v1.0"
    assert request.input_paths == (folder,)
    assert request.gpu_uuid == GPU_A
    assert request.lora_name == "My Hero"
    assert request.backend_mode is BackendMode.FAKE
    assert request.training_preset is PresetKind.CHARACTER


def test_window_lands_on_quick_start_and_runs_it_in_the_background(
    qtbot: Any, tmp_path: Path
) -> None:
    controller = QuickController()
    window = MainWindow(controller)  # type: ignore[arg-type]
    qtbot.addWidget(window)
    window.show()

    assert window.pages.currentWidget() is window.quick_start_view
    assert window.quick_start_button.isChecked()
    view = window.quick_start_view
    assert view.gpu.currentData() == GPU_A
    view.auto_start_delay_seconds = 0
    view.set_backend_mode(BackendMode.FAKE)

    view.add_paths((_images(tmp_path / "Hero", 8),))

    qtbot.waitUntil(lambda: window._thread is None and bool(controller.requests), timeout=5000)
    assert controller.thread_names[0] != threading.main_thread().name
    assert window.pages.currentWidget() is window.completion_view
    assert window.progress_view.project_id == "Quick Project"
    assert view.start_button.isEnabled()
    # The finished images must not be mixed into the next drop.
    assert view.input_paths() == ()
    assert view.image_summary.text() == "No images yet."


def test_controllers_without_presets_keep_the_project_editor_landing(qtbot: Any) -> None:
    controller = QuickController()
    controller.model_presets = None  # type: ignore[assignment,method-assign]
    window = MainWindow(controller)  # type: ignore[arg-type]
    qtbot.addWidget(window)
    window.show()

    assert window.pages.currentWidget() is window.project_editor
    assert not window.quick_start_button.isVisible()


def test_links_and_settings_stay_usable_in_both_themes(qtbot: Any) -> None:
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QScrollArea

    from lora_factory.gui.theme import DARK, LIGHT, build_stylesheet, qt_palette

    for theme in (LIGHT, DARK):
        palette = qt_palette(theme)
        assert palette.color(QPalette.ColorRole.Link).name().upper() == theme.text.upper()
        assert "QFrame#dropZone QLabel { background: transparent; }" in build_stylesheet(theme)
    window = MainWindow(QuickController())  # type: ignore[arg-type]
    qtbot.addWidget(window)
    assert window.settings_view.findChild(QScrollArea) is not None
    for theme in (DARK, LIGHT):
        window.apply_theme(theme.name)
        # The model-card link follows the current theme's text colour.
        assert f"color:{theme.text.lower()}" in window.quick_start_view.preset_details.text()


def test_background_action_results_are_handled_on_the_gui_thread(qtbot: Any) -> None:
    """Regression: lambda-connected results used to run on the worker thread and crash Qt."""

    window = MainWindow(QuickController())  # type: ignore[arg-type]
    qtbot.addWidget(window)
    seen: list[tuple[str, str]] = []

    def worker_action() -> str:
        return threading.current_thread().name

    window._launch_action(
        worker_action,
        lambda result: seen.append((str(result), threading.current_thread().name)),
        lambda message: seen.append((message, threading.current_thread().name)),
    )
    qtbot.waitUntil(lambda: window._action_thread is None and bool(seen), timeout=5000)

    worker_thread, handler_thread = seen[0]
    assert worker_thread != threading.main_thread().name
    assert handler_thread == threading.main_thread().name
    assert window._action_callbacks is None


def test_assistant_panel_saves_provider_key_and_tests_connection(qtbot: Any) -> None:
    controller = QuickController()
    window = MainWindow(controller)  # type: ignore[arg-type]
    qtbot.addWidget(window)
    panel = window.settings_view.assistant

    assert panel.selected_provider() == "codex_cli"
    # Opening Settings lists the current provider's models on their own thread, so
    # copy / promote / repair actions are never refused meanwhile.
    window.pages.setCurrentWidget(window.settings_view)
    assert window._action_thread is None
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    assert panel.model.findData("gpt-test") > 0
    assert "1 models available" in panel.models_status.text()

    # A CLI that is not installed on this PC cannot be chosen.
    agy_index = panel.provider.findData("antigravity_cli")
    assert "not installed" in panel.provider.itemText(agy_index)
    item_model = panel.provider.model()
    assert not item_model.flags(item_model.index(agy_index, 0)) & Qt.ItemFlag.ItemIsEnabled

    # Choosing Claude Code fetches its models; the effort list follows the model.
    panel.provider.setCurrentIndex(panel.provider.findData("claude_cli"))
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    assert controller.model_requests[-1]["provider"] == "claude_cli"
    assert not panel.base_url.isVisibleTo(panel)  # API fields are hidden for CLIs
    panel.model.setCurrentIndex(panel.model.findData("opus"))
    assert [panel.effort.itemData(i) for i in range(panel.effort.count())] == [
        "",
        "low",
        "high",
        "max",
    ]
    panel.model.setCurrentIndex(0)  # "Default (provider setting)" means: no model flag
    assert panel.selected_model() == ""
    panel.model.setCurrentIndex(panel.model.findData("opus"))
    panel.effort.setCurrentIndex(panel.effort.findData("high"))
    panel.save_button.click()
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    saved = controller.saved_assistant[-1]
    assert (saved["provider"], saved["model"], saved["effort"]) == ("claude_cli", "opus", "high")

    panel.provider.setCurrentIndex(panel.provider.findData("anthropic"))
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    line_edit = panel.model.lineEdit()
    assert line_edit is not None and line_edit.placeholderText() == "claude-sonnet-5-5"
    assert panel.api_key_env.placeholderText() == "ANTHROPIC_API_KEY"

    panel.api_key.setText("sk-ant-gui-value")
    panel.save_key_button.click()
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    assert controller.saved_keys == [("anthropic", "sk-ant-gui-value")]
    assert panel.api_key.text() == ""

    panel.provider.setCurrentIndex(panel.provider.findData("ollama"))
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    panel.model.setEditText("qwen-vl")  # a model ID typed by hand
    checks_before = controller.setup_calls
    panel.save_button.click()
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    assert controller.setup_calls == checks_before + 1  # Setup reflects the new provider
    assert controller.saved_assistant[-1]["provider"] == "ollama"
    assert controller.saved_assistant[-1]["model"] == "qwen-vl"
    notice = window.project_editor.codex_image_upload_notice.text()
    assert "runs on this PC" in notice

    panel.test_button.click()
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)
    assert "answered in 1.2 s" in panel.status.text()

    # "None" never calls an AI: nothing to test, even after a busy/idle cycle.
    panel.provider.setCurrentIndex(panel.provider.findData("none"))
    assert not panel.test_button.isEnabled()
    panel.set_busy(True)
    panel.set_busy(False)
    assert not panel.test_button.isEnabled()
    panel.provider.setCurrentIndex(panel.provider.findData("ollama"))
    assert panel.test_button.isEnabled()
    qtbot.waitUntil(lambda: _idle(window), timeout=5000)


def test_closing_the_window_never_starts_a_queued_model_listing(qtbot: Any) -> None:
    """A listing queued behind a running one must not start after the window closed.

    Qt aborts the whole process when a window is destroyed while a child QThread runs.
    """

    release = threading.Event()
    calls: list[str] = []

    class SlowModels(QuickController):
        def assistant_models(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
            calls.append(str(values.get("provider")))
            release.wait(5)
            return {"models": [], "efforts": [], "default_effort": "", "source": "test"}

    window = MainWindow(SlowModels())  # type: ignore[arg-type]
    qtbot.addWidget(window)
    window._list_assistant_models({"provider": "claude_cli"})
    window._list_assistant_models({"provider": "ollama"})  # queued behind the first
    assert window._pending_models_request is not None

    release.set()
    window.close()
    qtbot.wait(200)  # let the queued thread-finished slot run

    assert calls == ["claude_cli"]
    assert window._models_thread is None
    assert window._pending_models_request is None


def test_rapid_provider_switches_list_models_without_qthreads(qtbot: Any) -> None:
    """Many back-to-back listings settle on the latest request and never touch QThread.

    Regression: creating and destroying one QThread per listing intermittently aborted
    Qt (or deadlocked on the GIL) while switching providers.
    """

    from PySide6.QtCore import QThread

    controller = QuickController()
    window = MainWindow(controller)  # type: ignore[arg-type]
    qtbot.addWidget(window)
    threads_before = len(window.findChildren(QThread))
    for index in range(40):
        window._list_assistant_models({"provider": ("claude_cli", "ollama")[index % 2], "n": index})
    qtbot.waitUntil(lambda: _idle(window), timeout=10_000)

    assert controller.model_requests[0]["n"] == 0
    assert controller.model_requests[-1]["n"] == 39  # only the latest queued request runs
    assert len(window.findChildren(QThread)) == threads_before
