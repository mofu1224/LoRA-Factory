"""Static description of every selectable AI provider."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from lora_factory.config.models import AssistantProvider, AssistantSettings


class WireProtocol(StrEnum):
    CODEX_CLI = "codex_cli"
    OPENAI_CHAT = "openai_chat"
    ANTHROPIC_MESSAGES = "anthropic_messages"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    provider: AssistantProvider
    label: str
    protocol: WireProtocol
    default_base_url: str
    default_key_env: str
    requires_key: bool
    default_model: str
    model_hint: str
    remote: bool

    @property
    def needs_model(self) -> bool:
        return self.protocol in {WireProtocol.OPENAI_CHAT, WireProtocol.ANTHROPIC_MESSAGES}


PROVIDER_SPECS: dict[AssistantProvider, ProviderSpec] = {
    AssistantProvider.CODEX_CLI: ProviderSpec(
        AssistantProvider.CODEX_CLI,
        "Codex CLI (signed-in ChatGPT / OpenAI account)",
        WireProtocol.CODEX_CLI,
        "",
        "",
        False,
        "",
        "Uses the model configured for the installed Codex CLI",
        True,
    ),
    AssistantProvider.OPENAI: ProviderSpec(
        AssistantProvider.OPENAI,
        "OpenAI API",
        WireProtocol.OPENAI_CHAT,
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        True,
        "",
        "Model ID with image input, from your OpenAI account",
        True,
    ),
    AssistantProvider.ANTHROPIC: ProviderSpec(
        AssistantProvider.ANTHROPIC,
        "Anthropic API (Claude)",
        WireProtocol.ANTHROPIC_MESSAGES,
        "https://api.anthropic.com/v1",
        "ANTHROPIC_API_KEY",
        True,
        "claude-sonnet-5-5",
        "Claude model ID, for example claude-sonnet-5-5",
        True,
    ),
    AssistantProvider.GEMINI: ProviderSpec(
        AssistantProvider.GEMINI,
        "Google Gemini API",
        WireProtocol.OPENAI_CHAT,
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        True,
        "",
        "Gemini model ID with image input",
        True,
    ),
    AssistantProvider.OPENROUTER: ProviderSpec(
        AssistantProvider.OPENROUTER,
        "OpenRouter",
        WireProtocol.OPENAI_CHAT,
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        True,
        "",
        "OpenRouter model slug, for example vendor/model",
        True,
    ),
    AssistantProvider.OLLAMA: ProviderSpec(
        AssistantProvider.OLLAMA,
        "Ollama (local)",
        WireProtocol.OPENAI_CHAT,
        "http://localhost:11434/v1",
        "",
        False,
        "",
        "Local vision model name, for example a Qwen-VL or Gemma 3 tag",
        False,
    ),
    AssistantProvider.LM_STUDIO: ProviderSpec(
        AssistantProvider.LM_STUDIO,
        "LM Studio (local)",
        WireProtocol.OPENAI_CHAT,
        "http://localhost:1234/v1",
        "",
        False,
        "",
        "Model identifier loaded in LM Studio",
        False,
    ),
    AssistantProvider.OPENAI_COMPATIBLE: ProviderSpec(
        AssistantProvider.OPENAI_COMPATIBLE,
        "Other OpenAI-compatible API",
        WireProtocol.OPENAI_CHAT,
        "",
        "",
        False,
        "",
        "Model ID served by the endpoint",
        True,
    ),
    AssistantProvider.NONE: ProviderSpec(
        AssistantProvider.NONE,
        "None (local rules only)",
        WireProtocol.DISABLED,
        "",
        "",
        False,
        "",
        "",
        False,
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
