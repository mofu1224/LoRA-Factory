"""Choose the review gateway for the provider selected in Settings."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from lora_factory.assistant.cli_gateway import CliAssistantGateway, CliRunner
from lora_factory.assistant.credentials import CredentialStore, CredentialStoreError
from lora_factory.assistant.http_gateway import HttpAssistantGateway, Transport
from lora_factory.assistant.providers import (
    WireProtocol,
    effective_base_url,
    effective_key_env,
    effective_model,
    find_cli,
    provider_spec,
)
from lora_factory.codex.fallback import deterministic_fallback
from lora_factory.codex.gateway import CodexAudit, CodexGateway, CodexGatewayResult
from lora_factory.codex.image_attachment import PreparedCodexImage
from lora_factory.codex.runtime import CodexRuntimeAdapter
from lora_factory.codex.schemas import CodexTaskType
from lora_factory.config.models import AppSettings, AssistantProvider, AssistantSettings
from lora_factory.core.cancellation import CancellationToken


class ReviewGateway(Protocol):
    def review(
        self,
        task_type: CodexTaskType,
        sanitized_input: dict[str, Any],
        *,
        images: Sequence[PreparedCodexImage] = (),
        allow_fallback: bool,
        cancellation: CancellationToken | None = None,
    ) -> CodexGatewayResult: ...


class DisabledGateway:
    """Provider "None": always the deterministic local rules, never a network call."""

    def review(
        self,
        task_type: CodexTaskType,
        sanitized_input: dict[str, Any],
        *,
        images: Sequence[PreparedCodexImage] = (),
        allow_fallback: bool,
        cancellation: CancellationToken | None = None,
    ) -> CodexGatewayResult:
        del images
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        audit = CodexAudit(
            call_id=uuid4().hex,
            task_type=task_type,
            timestamp=datetime.now(UTC),
            prompt_sha256="",
            schema_sha256="",
            input_sha256="",
            result_sha256=None,
            exit_code=None,
            duration_seconds=0.0,
            version=None,
            timed_out=False,
            fallback_used=True,
            attempts=0,
            applied_changes={},
            image_input_sha256s=(),
            image_count=0,
            environment=AssistantProvider.NONE.value,
            runtime_profile="disabled",
        )
        # The user explicitly chose no AI, so the local rules are the requested
        # behaviour even where a failed AI call would otherwise be fatal.
        del allow_fallback
        message = "AI assistant is turned off; deterministic local rules were used"
        return CodexGatewayResult(
            response=deterministic_fallback(task_type, sanitized_input),
            audit=audit,
            warning=message,
        )


def resolve_api_key(settings: AssistantSettings, store: CredentialStore) -> str | None:
    """Environment variable first, then the DPAPI-protected saved key."""

    env_name = effective_key_env(settings)
    if env_name:
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    if not store.available():
        return None
    try:
        return store.load(settings.provider)
    except CredentialStoreError:
        return None


def build_review_gateway(
    settings: AppSettings,
    *,
    codex_runtime: CodexRuntimeAdapter,
    secrets_root: Path,
    transport: Transport | None = None,
    cli_runner: CliRunner | None = None,
) -> ReviewGateway:
    assistant = settings.assistant
    spec = provider_spec(assistant.provider)
    if spec.protocol is WireProtocol.DISABLED:
        return DisabledGateway()
    if spec.protocol is WireProtocol.CODEX_CLI:
        return CodexGateway(
            settings.codex_runtime_root,
            timeout_seconds=settings.codex_timeout_seconds,
            startup_timeout_seconds=settings.codex_startup_timeout_seconds,
            idle_timeout_seconds=settings.codex_idle_timeout_seconds,
            retry_backoff_seconds=settings.codex_retry_backoff_seconds,
            # Honour the "CLI path" setting, which also decides whether Codex counts as
            # installed; otherwise a different (or missing) codex would be run.
            runtime=codex_runtime.with_executable(assistant.executable.strip()),
            model=assistant.model,
            effort=assistant.effort,
        )
    if spec.protocol in {WireProtocol.CLAUDE_CLI, WireProtocol.ANTIGRAVITY_CLI}:
        return CliAssistantGateway(
            spec,
            assistant,
            executable=find_cli(spec, assistant.executable),
            scratch_root=settings.codex_runtime_root,
            timeout_seconds=settings.codex_timeout_seconds,
            runner=cli_runner,
        )
    return HttpAssistantGateway(
        spec,
        assistant,
        api_key=resolve_api_key(assistant, CredentialStore(secrets_root)),
        scratch_root=settings.codex_runtime_root,
        timeout_seconds=settings.codex_timeout_seconds,
        transport=transport,
    )


@dataclass(frozen=True, slots=True)
class AssistantStatus:
    ready: bool
    label: str
    detail: str
    remote: bool


def assistant_status(settings: AssistantSettings, secrets_root: Path) -> AssistantStatus:
    """Configuration-only readiness (no model call); Codex sign-in is checked by Setup."""

    spec = provider_spec(settings.provider)
    if spec.protocol is WireProtocol.DISABLED:
        return AssistantStatus(True, spec.label, "Deterministic local rules only", False)
    if spec.is_cli:
        executable = find_cli(spec, settings.executable)
        if executable is None:
            return AssistantStatus(
                False, spec.label, f"not installed on this PC. {spec.install_hint}", True
            )
        choice = ", ".join(
            item
            for item in (
                f"model {settings.model}" if settings.model else "CLI default model",
                f"effort {settings.effort}" if settings.effort else "",
            )
            if item
        )
        return AssistantStatus(True, spec.label, f"{choice}; {Path(executable).name} found", True)
    problems: list[str] = []
    if not effective_base_url(settings):
        problems.append("base URL is not set")
    model = effective_model(settings)
    if not model:
        problems.append("model ID is not set")
    if settings.effort:
        model = f"{model} ({settings.effort})"
    key_source = ""
    if spec.requires_key:
        store = CredentialStore(secrets_root)
        env_name = effective_key_env(settings)
        if env_name and os.environ.get(env_name, "").strip():
            key_source = f"key from {env_name}"
        elif store.available() and store.has_key(settings.provider):
            key_source = "saved key (Windows-protected)"
        else:
            problems.append(
                "no API key: save one in Settings" + (f" or set {env_name}" if env_name else "")
            )
    if problems:
        return AssistantStatus(False, spec.label, "; ".join(problems), spec.remote)
    detail = ", ".join(
        item for item in (f"model {model}", key_source, effective_base_url(settings)) if item
    )
    return AssistantStatus(True, spec.label, detail, spec.remote)
