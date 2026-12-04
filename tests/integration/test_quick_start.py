"""Quick Start end to end: preset download, automatic project, fake training to READY."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from safetensors.numpy import save_file

import lora_factory.application.service as application_service
from lora_factory.application.service import LoRAFactoryController
from lora_factory.config.models import (
    AppSettings,
    AssistantProvider,
    BackendMode,
    PresetKind,
    ProjectConfig,
    QuickStartRequest,
)
from lora_factory.model.catalog import BaseModelPreset, PresetGroup, RemoteFile
from lora_factory.model.downloads import ModelStore
from lora_factory.model.families import ModelFamily, PredictionType

GPU_UUID = "GPU-00000000-0000-0000-0000-000000000001"


@dataclass
class _Response:
    payload: bytes
    status: int = 200
    cursor: int = 0

    def read(self, size: int = -1) -> bytes:
        end = len(self.payload) if size < 0 else self.cursor + size
        block = self.payload[self.cursor : end]
        self.cursor += len(block)
        return block


@dataclass
class _Hub:
    files: dict[str, bytes]
    calls: list[str] = field(default_factory=list)

    @contextmanager
    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> Iterator[_Response]:
        del headers, timeout
        self.calls.append(url)
        yield _Response(self.files[url])


def _sdxl_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "source-checkpoint.safetensors"
    save_file(
        {
            "model.diffusion_model.input_blocks.0.0.weight": np.zeros((1, 1), dtype=np.float32),
            "conditioner.embedders.1.model.text_projection": np.ones((1, 1), dtype=np.float32),
        },
        path,
        metadata={"modelspec.title": "Illustrious-XL test"},
    )
    return path.read_bytes()


def _images(root: Path, count: int = 8) -> None:
    root.mkdir(parents=True)
    for index in range(count):
        generator = np.random.default_rng(3100 + index)
        pixels = generator.integers(0, 256, size=(544, 640, 3), dtype=np.uint8)
        pixels[:, :, index % 3] = np.clip(
            pixels[:, :, index % 3].astype(np.int16) + index * 9, 0, 255
        ).astype(np.uint8)
        Image.fromarray(pixels, mode="RGB").save(root / f"image {index + 1}.png")


def _controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LoRAFactoryController, _Hub, BaseModelPreset]:
    app_root = tmp_path / "portable-app"
    monkeypatch.setattr(application_service, "application_root", lambda: app_root)
    checkpoint = _sdxl_bytes(tmp_path)
    remote = RemoteFile(
        "test-owner/illustrious-test",
        "b" * 40,
        "Illustrious-test.safetensors",
        len(checkpoint),
        hashlib.sha256(checkpoint).hexdigest(),
    )
    preset = BaseModelPreset(
        preset_id="illustrious-test",
        label="Illustrious test",
        group=PresetGroup.ILLUSTRIOUS,
        family=ModelFamily.SDXL,
        prediction=PredictionType.EPSILON,
        summary="test preset",
        license_name="test",
        model_card_url="https://huggingface.co/test-owner/illustrious-test",
        files=(remote,),
        recommended=True,
    )
    hub = _Hub({remote.url: checkpoint})
    settings = AppSettings(
        projects_root=app_root / "Project",
        managed_runtime_root=app_root / "runtime",
        codex_runtime_root=app_root / "data" / "codex-scratch",
    )
    controller = LoRAFactoryController(
        settings,
        model_store=ModelStore(app_root / "models", transport=hub),
        model_presets=(preset,),
    )
    return controller, hub, preset


def test_quick_start_downloads_preset_names_project_and_trains_to_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, hub, preset = _controller(tmp_path, monkeypatch)
    source = tmp_path / "My Character"
    _images(source)
    presets = controller.model_presets()
    assert presets[0]["missing_bytes"] == preset.download_bytes
    assert presets[0]["default"] is False  # the default id names a catalog preset

    events: list[dict[str, Any]] = []
    result = controller.quick_start(
        QuickStartRequest(
            preset_id=preset.preset_id,
            input_paths=(source,),
            gpu_uuid=GPU_UUID,
            backend_mode=BackendMode.FAKE,
        ),
        events.append,
    )

    assert result["status"] == "READY"
    assert hub.calls == [preset.checkpoint.url]
    assert controller.model_presets()[0]["missing_bytes"] == 0
    event_types = [event["event_type"] for event in events]
    assert event_types[0] == "model_download"
    created = next(event for event in events if event["event_type"] == "quick_start_project")
    assert created["details"]["project_id"] == "My Character"

    config = controller.projects.load_config("My Character")
    assert isinstance(config, ProjectConfig)
    assert config.preset is PresetKind.CHARACTER
    assert config.model_family is ModelFamily.SDXL
    assert config.prediction_type is PredictionType.EPSILON
    assert config.base_model == controller.model_store.path_for(preset.checkpoint)
    assert config.output_root == controller.projects.layout_for("My Character").output_model
    assert config.selected_gpu_uuids == (GPU_UUID,)
    assert controller.settings.quick_start_preset == preset.preset_id
    assert controller.settings.quick_start_gpu_uuid == GPU_UUID
    saved = json.loads((tmp_path / "portable-app" / "data" / "settings.json").read_text("utf-8"))
    assert saved["quick_start_preset"] == preset.preset_id

    # A second Quick Start reuses the verified download and picks a fresh project name.
    second = controller.quick_start(
        QuickStartRequest(
            preset_id=preset.preset_id,
            input_paths=(source,),
            gpu_uuid=GPU_UUID,
            trigger_token="mychara_lfx",  # noqa: S106 - domain trigger word
            backend_mode=BackendMode.FAKE,
        ),
        lambda _event: None,
    )
    assert second["status"] == "READY"
    assert len(hub.calls) == 1
    second_config = controller.projects.load_config("My Character_2")
    assert second_config.trigger_token == "mychara_lfx"  # noqa: S105 - domain trigger word


def test_quick_start_imports_subfolders_and_survives_unusable_folder_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _hub, preset = _controller(tmp_path, monkeypatch)
    dataset = tmp_path / "dataset"
    _images(dataset / "10_hero")  # kohya-style subfolder, no images at the top level

    result = controller.quick_start(
        QuickStartRequest(
            preset_id=preset.preset_id,
            input_paths=(dataset,),
            gpu_uuid=GPU_UUID,
            backend_mode=BackendMode.FAKE,
        ),
        lambda _event: None,
    )

    assert result["status"] == "READY"
    config = controller.projects.load_config("dataset")
    assert config.advanced.recursive_import is True

    reserved = QuickStartRequest(
        preset_id=preset.preset_id,
        input_paths=(tmp_path / "CON" / "image.png",),
        gpu_uuid=GPU_UUID,
        backend_mode=BackendMode.FAKE,
    )
    assert controller._unique_project_name("", reserved) == "LoRA"


def test_quick_start_rejects_unknown_presets_and_missing_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, hub, _preset = _controller(tmp_path, monkeypatch)
    with pytest.raises(KeyError, match="Unknown base-model preset"):
        controller.quick_start(
            QuickStartRequest(
                preset_id="flux-dev",
                input_paths=(tmp_path,),
                gpu_uuid=GPU_UUID,
                backend_mode=BackendMode.FAKE,
            ),
            lambda _event: None,
        )
    with pytest.raises(FileNotFoundError):
        controller.quick_start(
            QuickStartRequest(
                preset_id="illustrious-test",
                input_paths=(tmp_path / "missing",),
                gpu_uuid=GPU_UUID,
                backend_mode=BackendMode.FAKE,
            ),
            lambda _event: None,
        )
    assert hub.calls == []


def test_concurrent_settings_saves_keep_every_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AI settings (worker thread), theme and destinations (GUI) saved at once all survive."""

    import threading
    import time

    controller, _hub, _preset = _controller(tmp_path, monkeypatch)
    original_write = application_service.write_json_atomic

    def slow_write(path: Path, payload: Any) -> None:
        time.sleep(0.2)  # widen the read-merge-write window
        original_write(path, payload)

    monkeypatch.setattr(application_service, "write_json_atomic", slow_write)
    destination = tmp_path / "webui"
    saves = (
        lambda: controller.save_assistant_settings({"provider": "ollama", "model": "qwen-vl"}),
        lambda: controller.save_ui_theme("dark"),
        lambda: controller.save_destinations(
            [{"kind": "a1111", "root": str(destination), "enabled": True}]
        ),
    )
    threads = [threading.Thread(target=save) for save in saves]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    for settings in (controller.settings, application_service.default_app_settings()):
        assert settings.assistant.provider is AssistantProvider.OLLAMA
        assert settings.ui_theme == "dark"
        assert [item.root for item in settings.destinations] == [destination]


def test_controller_saves_provider_settings_and_filters_codex_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _hub, _preset = _controller(tmp_path, monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    providers = {item["provider"] for item in controller.assistant_providers()}
    assert {"codex_cli", "openai", "anthropic", "gemini", "ollama", "none"} <= providers

    state = controller.save_assistant_settings(
        {"provider": "openrouter", "model": "vendor/model", "send_images": False}
    )
    assert state["provider"] == "openrouter"
    assert state["ready"] is False  # no key yet
    assert controller.settings.assistant.provider is AssistantProvider.OPENROUTER
    reloaded = application_service.default_app_settings()
    assert reloaded.assistant.model == "vendor/model"
    assert reloaded.assistant.send_images is False

    names = {str(check["name"]) for check in controller.setup_checks()}
    assert "AI Assistant" in names
    assert "Runtime Codex" not in names
    assert "Codex Authentication" not in names

    with pytest.raises(ValueError):
        controller.save_assistant_settings({"provider": "openai", "base_url": "http://x.org"})
    assert controller.settings.assistant.provider is AssistantProvider.OPENROUTER


def test_controller_marks_missing_clis_and_lists_models_of_installed_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lora_factory.assistant.discovery as discovery_module

    controller, _hub, _preset = _controller(tmp_path, monkeypatch)
    claude_exe = tmp_path / "claude.exe"
    claude_exe.write_bytes(b"MZ")

    def fake_find(spec: Any, executable: str = "") -> str | None:
        return str(claude_exe) if spec.provider is AssistantProvider.CLAUDE_CLI else None

    monkeypatch.setattr(application_service, "find_cli", fake_find)
    monkeypatch.setattr(discovery_module, "find_cli", fake_find)
    providers = {item["provider"]: item for item in controller.assistant_providers()}
    assert providers["claude_cli"]["installed"] is True
    assert providers["antigravity_cli"]["installed"] is False
    assert providers["codex_cli"]["installed"] is False
    assert providers["openai"]["installed"] is True  # APIs need no local install
    assert providers["claude_cli"]["route"] == "cli"

    controller._assistant_command_runner = lambda argv, timeout: (
        "--effort <level> (low, medium, high)\n--model <model> (e.g. 'opus', or 'sonnet')"
    )
    catalog = controller.assistant_models({"provider": "claude_cli"})
    assert [model["id"] for model in catalog["models"]] == ["opus", "sonnet", "haiku"]
    assert catalog["efforts"] == ["low", "medium", "high"]
    missing = controller.assistant_models({"provider": "antigravity_cli"})
    assert missing["installed"] is False and "not installed" in missing["error"]
