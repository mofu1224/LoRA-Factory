"""Discover the models and reasoning-effort levels a provider offers on this PC.

CLIs are asked through commands that never start a model turn or spend quota:
``codex debug models`` (local catalog with per-model effort levels),
``agy models`` and ``claude --help`` / ``agy --help`` (alias and effort
choices).  HTTP providers list their models through ``GET <base>/models``.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lora_factory.assistant.providers import (
    ProviderSpec,
    WireProtocol,
    effective_base_url,
    find_cli,
    provider_spec,
)
from lora_factory.config.models import AssistantSettings

_GENERIC_API_EFFORTS = ("low", "medium", "high")
_NON_CHAT_MODEL = re.compile(
    r"(?i)(embed|whisper|tts|dall-e|moderation|transcribe|audio|realtime|image-gen|davinci|babbage)"
)


@dataclass(frozen=True, slots=True)
class ModelOption:
    model_id: str
    label: str
    efforts: tuple[str, ...] = ()
    default_effort: str = ""


@dataclass(frozen=True, slots=True)
class ModelCatalog:
    provider: str
    models: tuple[ModelOption, ...] = ()
    efforts: tuple[str, ...] = ()
    source: str = ""
    error: str = ""
    installed: bool = True
    executable: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "models": [
                {
                    "id": item.model_id,
                    "label": item.label,
                    "efforts": list(item.efforts),
                    "default_effort": item.default_effort,
                }
                for item in self.models
            ],
            "efforts": list(self.efforts),
            "source": self.source,
            "error": self.error,
            "installed": self.installed,
            "executable": self.executable,
        }


CommandRunner = Callable[[Sequence[str], float], str]
HttpGetter = Callable[[str, Mapping[str, str], float], bytes]


def _run_command(argv: Sequence[str], timeout: float) -> str:
    done = subprocess.run(  # noqa: S603 - resolved .exe, fixed read-only subcommands.
        list(argv),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if "--help" in argv:
        # Some CLIs (agy) print usage to stderr and may exit non-zero for --help.
        return f"{done.stdout}\n{done.stderr}"
    if done.returncode != 0:
        raise RuntimeError((done.stderr or done.stdout).strip()[:200] or "command failed")
    return done.stdout


def _http_get(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
    request = urllib.request.Request(url, headers=dict(headers))  # noqa: S310
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        data: bytes = response.read(8 * 1024 * 1024)
        return data


def _choices_after(help_text: str, option: str) -> tuple[str, ...]:
    """Parse ``(a, b, c)`` / ``(a|b|c)`` choice lists from an option's help line."""

    for line_index, line in enumerate(help_text.splitlines()):
        if option not in line:
            continue
        window = " ".join(help_text.splitlines()[line_index : line_index + 3])
        match = re.search(r"\(([a-z]+(?:\s*[,|]\s*[a-z]+)+)\)", window)
        if match:
            return tuple(part.strip() for part in re.split(r"[,|]", match.group(1)))
    return ()


def _claude_aliases(help_text: str) -> tuple[str, ...]:
    for line_index, line in enumerate(help_text.splitlines()):
        if "--model" in line:
            window = " ".join(help_text.splitlines()[line_index : line_index + 4])
            aliases = re.findall(r"'([a-z0-9-]+)'", window)
            if aliases:
                return tuple(dict.fromkeys([*aliases, "haiku"]))
    return ("opus", "sonnet", "haiku")


def _codex_catalog(output: str) -> tuple[ModelOption, ...]:
    payload = json.loads(output)
    items = payload.get("models", payload) if isinstance(payload, dict) else payload
    options: list[ModelOption] = []
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict) or item.get("visibility") not in {None, "list"}:
            continue
        modalities = item.get("input_modalities") or ["text", "image"]
        if "image" not in modalities:
            continue
        levels = tuple(
            str(level.get("effort", "")) if isinstance(level, dict) else str(level)
            for level in item.get("supported_reasoning_levels", ())
        )
        options.append(
            ModelOption(
                model_id=str(item.get("slug", "")),
                label=str(item.get("display_name") or item.get("slug", "")),
                efforts=tuple(level for level in levels if level),
                default_effort=str(item.get("default_reasoning_level") or ""),
            )
        )
    return tuple(option for option in options if option.model_id)


def _cli_catalog(
    spec: ProviderSpec, executable: str, run: CommandRunner
) -> tuple[tuple[ModelOption, ...], tuple[str, ...], str]:
    if spec.protocol is WireProtocol.CODEX_CLI:
        models = _codex_catalog(run([executable, "debug", "models"], 30))
        efforts = tuple(dict.fromkeys(level for model in models for level in model.efforts))
        return models, efforts, "codex debug models"
    help_text = run([executable, "--help"], 30)
    efforts = _choices_after(help_text, "--effort")
    if spec.protocol is WireProtocol.CLAUDE_CLI:
        models = tuple(
            ModelOption(alias, f"Latest {alias.title()} model", efforts)
            for alias in _claude_aliases(help_text)
        )
        return models, efforts, "claude --help"
    listing = run([executable, "models"], 60)
    agy_models: list[ModelOption] = []
    for line in listing.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and " " not in parts[0].strip():
            agy_models.append(ModelOption(parts[0].strip(), parts[1].strip(), efforts))
    return tuple(agy_models), efforts, "agy models"


def _api_catalog(
    spec: ProviderSpec,
    settings: AssistantSettings,
    api_key: str | None,
    get: HttpGetter,
) -> tuple[tuple[ModelOption, ...], tuple[str, ...], str]:
    base = effective_base_url(settings)
    if not base:
        raise RuntimeError("Set the API base URL first")
    headers = {"User-Agent": "LoRA-Factory"}
    if spec.protocol is WireProtocol.ANTHROPIC_MESSAGES:
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["x-api-key"] = api_key
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if spec.requires_key and not api_key:
        raise RuntimeError("Save an API key or set its environment variable first")
    payload = json.loads(get(f"{base}/models", headers, 20).decode("utf-8"))
    items = payload.get("data", payload.get("models", [])) if isinstance(payload, dict) else []
    models: list[ModelOption] = []
    efforts = () if spec.protocol is WireProtocol.ANTHROPIC_MESSAGES else _GENERIC_API_EFFORTS
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or item.get("name") or "").removeprefix("models/")
        if not model_id or _NON_CHAT_MODEL.search(model_id):
            continue
        label = str(item.get("display_name") or item.get("name") or model_id)
        models.append(ModelOption(model_id, label if label != model_id else model_id, efforts))
    models.sort(key=lambda option: option.model_id)
    return tuple(models), efforts, "GET /models"


def discover_models(
    settings: AssistantSettings,
    *,
    api_key: str | None = None,
    run: CommandRunner | None = None,
    get: HttpGetter | None = None,
) -> ModelCatalog:
    """Never raises: problems are reported in ``ModelCatalog.error``."""

    spec = provider_spec(settings.provider)
    if spec.protocol is WireProtocol.DISABLED:
        return ModelCatalog(spec.provider.value, source="none")
    try:
        if spec.is_cli:
            executable = find_cli(spec, settings.executable)
            if executable is None:
                return ModelCatalog(
                    spec.provider.value,
                    installed=False,
                    error=f"{spec.label} is not installed on this PC. {spec.install_hint}.",
                )
            models, efforts, source = _cli_catalog(spec, executable, run or _run_command)
            return ModelCatalog(spec.provider.value, models, efforts, source, executable=executable)
        models, efforts, source = _api_catalog(spec, settings, api_key, get or _http_get)
        return ModelCatalog(spec.provider.value, models, efforts, source)
    except urllib.error.HTTPError as error:
        reason = "rejected the API key" if error.code in {401, 403} else f"HTTP {error.code}"
        return ModelCatalog(spec.provider.value, error=f"Model list {reason}")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        message = " ".join(str(error).split())[:200] or type(error).__name__
        return ModelCatalog(spec.provider.value, error=f"Could not list models: {message}")
