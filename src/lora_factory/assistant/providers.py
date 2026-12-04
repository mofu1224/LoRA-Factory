"""Static description of every selectable AI provider and CLI detection."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from lora_factory.config.models import AssistantProvider, AssistantSettings


class WireProtocol(StrEnum):
    CODEX_CLI = "codex_cli"
    CLAUDE_CLI = "claude_cli"
    ANTIGRAVITY_CLI = "antigravity_cli"
    OPENAI_CHAT = "openai_chat"
    ANTHROPIC_MESSAGES = "anthropic_messages"
    DISABLED = "disabled"


class ProviderRoute(StrEnum):
    CLI = "cli"
    API = "api"
    LOCAL = "local"
    NONE = "none"


CLI_PROTOCOLS = frozenset(
    {WireProtocol.CODEX_CLI, WireProtocol.CLAUDE_CLI, WireProtocol.ANTIGRAVITY_CLI}
)
HTTP_PROTOCOLS = frozenset({WireProtocol.OPENAI_CHAT, WireProtocol.ANTHROPIC_MESSAGES})


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    provider: AssistantProvider
    label: str
    protocol: WireProtocol
    route: ProviderRoute
    default_base_url: str = ""
    default_key_env: str = ""
    requires_key: bool = False
    default_model: str = ""
    model_hint: str = ""
    remote: bool = True
    executable_names: tuple[str, ...] = ()
    install_hint: str = ""

    @property
    def needs_model(self) -> bool:
        """HTTP APIs need an explicit model; CLIs fall back to their own default."""

        return self.protocol in HTTP_PROTOCOLS

    @property
    def is_cli(self) -> bool:
        return self.protocol in CLI_PROTOCOLS


PROVIDER_SPECS: dict[AssistantProvider, ProviderSpec] = {
    AssistantProvider.CODEX_CLI: ProviderSpec(
        AssistantProvider.CODEX_CLI,
        "CLI · Codex (ChatGPT / OpenAI sign-in)",
        WireProtocol.CODEX_CLI,
        ProviderRoute.CLI,
        model_hint="Blank uses the model configured in Codex",
        executable_names=("codex",),
        install_hint="Install the Codex CLI and sign in with `codex login`",
    ),
    AssistantProvider.CLAUDE_CLI: ProviderSpec(
        AssistantProvider.CLAUDE_CLI,
        "CLI · Claude Code (Claude sign-in)",
        WireProtocol.CLAUDE_CLI,
        ProviderRoute.CLI,
        model_hint="Blank uses the Claude Code default model",
        executable_names=("claude",),
        install_hint="Install Claude Code and sign in by running `claude` once",
    ),
    AssistantProvider.ANTIGRAVITY_CLI: ProviderSpec(
        AssistantProvider.ANTIGRAVITY_CLI,
        "CLI · Antigravity (agy, Google sign-in)",
        WireProtocol.ANTIGRAVITY_CLI,
        ProviderRoute.CLI,
        model_hint="Blank uses the Antigravity default model",
        executable_names=("agy",),
        install_hint="Install the Antigravity CLI and sign in by running `agy` once",
    ),
    AssistantProvider.OPENAI: ProviderSpec(
        AssistantProvider.OPENAI,
        "API · OpenAI (GPT / Codex models)",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.API,
        default_base_url="https://api.openai.com/v1",
        default_key_env="OPENAI_API_KEY",
        requires_key=True,
        model_hint="Model ID with image input",
    ),
    AssistantProvider.ANTHROPIC: ProviderSpec(
        AssistantProvider.ANTHROPIC,
        "API · Anthropic (Claude)",
        WireProtocol.ANTHROPIC_MESSAGES,
        ProviderRoute.API,
        default_base_url="https://api.anthropic.com/v1",
        default_key_env="ANTHROPIC_API_KEY",
        requires_key=True,
        default_model="claude-sonnet-5-5",
        model_hint="Claude model ID, for example claude-sonnet-5-5",
    ),
    AssistantProvider.GEMINI: ProviderSpec(
        AssistantProvider.GEMINI,
        "API · Google Gemini (Antigravity models)",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.API,
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_key_env="GEMINI_API_KEY",
        requires_key=True,
        model_hint="Gemini model ID with image input",
    ),
    AssistantProvider.OPENROUTER: ProviderSpec(
        AssistantProvider.OPENROUTER,
        "API · OpenRouter",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.API,
        default_base_url="https://openrouter.ai/api/v1",
        default_key_env="OPENROUTER_API_KEY",
        requires_key=True,
        model_hint="OpenRouter model slug, for example vendor/model",
    ),
    AssistantProvider.OLLAMA: ProviderSpec(
        AssistantProvider.OLLAMA,
        "Local · Ollama",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.LOCAL,
        default_base_url="http://localhost:11434/v1",
        model_hint="Local vision model name",
        remote=False,
    ),
    AssistantProvider.LM_STUDIO: ProviderSpec(
        AssistantProvider.LM_STUDIO,
        "Local · LM Studio",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.LOCAL,
        default_base_url="http://localhost:1234/v1",
        model_hint="Model identifier loaded in LM Studio",
        remote=False,
    ),
    AssistantProvider.OPENAI_COMPATIBLE: ProviderSpec(
        AssistantProvider.OPENAI_COMPATIBLE,
        "API · Other OpenAI-compatible",
        WireProtocol.OPENAI_CHAT,
        ProviderRoute.API,
        model_hint="Model ID served by the endpoint",
    ),
    AssistantProvider.NONE: ProviderSpec(
        AssistantProvider.NONE,
        "None (local rules only)",
        WireProtocol.DISABLED,
        ProviderRoute.NONE,
        remote=False,
    ),
}


def provider_spec(provider: AssistantProvider | str) -> ProviderSpec:
    return PROVIDER_SPECS[AssistantProvider(provider)]


def effective_base_url(settings: AssistantSettings) -> str:
    return settings.base_url or provider_spec(settings.provider).default_base_url


def effective_model(settings: AssistantSettings) -> str:
    return settings.model or provider_spec(settings.provider).default_model


def effective_key_env(settings: AssistantSettings) -> str:
    return settings.api_key_env or provider_spec(settings.provider).default_key_env


_UNSAFE_LAUNCHERS = frozenset({".cmd", ".bat", ".ps1", ".vbs", ".js"})


def find_cli(spec: ProviderSpec, executable: str = "") -> str | None:
    """Return the installed CLI executable, or ``None`` when it is not on this PC.

    A custom path wins; otherwise PATH is searched.  Script launchers (``.cmd``
    shims) are refused because Windows re-parses their arguments through
    ``cmd.exe``; a native ``.exe`` next to the shim is used when one exists.
    """

    if not spec.is_cli:
        return None
    if executable:
        candidate = Path(executable)
        return str(candidate) if candidate.is_file() else None
    for name in spec.executable_names:
        if os.name == "nt":
            # Only a native .exe: npm installs an extension-less shell script and a
            # .cmd shim beside it, neither of which CreateProcess can run safely.
            found = shutil.which(f"{name}.exe")
            if found and Path(found).suffix.lower() == ".exe":
                return found
            continue
        found = shutil.which(name)
        if found and Path(found).suffix.lower() not in _UNSAFE_LAUNCHERS:
            return found
    return None
