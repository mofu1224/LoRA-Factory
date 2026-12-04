"""Selectable AI providers: request formats, structured answers, fallback, and keys."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from lora_factory.assistant.credentials import CredentialStore, CredentialStoreError
from lora_factory.assistant.factory import (
    DisabledGateway,
    assistant_status,
    build_review_gateway,
    resolve_api_key,
)
from lora_factory.assistant.http_gateway import HttpAssistantGateway, HttpReply
from lora_factory.assistant.providers import PROVIDER_SPECS, WireProtocol, provider_spec
from lora_factory.codex.gateway import CodexCallError, CodexGateway
from lora_factory.codex.image_attachment import DEFAULT_CODEX_IMAGE_PROFILE, PreparedCodexImage
from lora_factory.codex.runtime import CodexRuntimeAdapter
from lora_factory.codex.schemas import CodexTaskType, DatasetReview
from lora_factory.config.models import AppSettings, AssistantProvider, AssistantSettings
from lora_factory.core.cancellation import CancellationToken

REVIEW_ANSWER = {
    "approved": True,
    "warnings": [],
    "reason_summary": "Looks consistent.",
    "confidence": 0.8,
}


@dataclass
class _Transport:
    replies: list[HttpReply]
    calls: list[tuple[str, dict[str, str], dict[str, Any]]] = field(default_factory=list)

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> HttpReply:
        assert timeout > 0
        self.calls.append((url, dict(headers), json.loads(body)))
        return self.replies.pop(0)


def _openai_reply(content: str, status: int = 200) -> HttpReply:
    body = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    return HttpReply(status, json.dumps(body).encode("utf-8"))


def _gateway(
    tmp_path: Path,
    provider: AssistantProvider,
    transport: _Transport,
    *,
    api_key: str | None = "sk-test-value",
    **settings: Any,
) -> HttpAssistantGateway:
    values = {"provider": provider, "model": "test-model", **settings}
    return HttpAssistantGateway(
        provider_spec(provider),
        AssistantSettings.model_validate(values),
        api_key=api_key,
        scratch_root=tmp_path / "runtime",
        timeout_seconds=30,
        transport=transport,
    )


def test_every_provider_is_described_and_http_providers_have_endpoints() -> None:
    assert set(PROVIDER_SPECS) == set(AssistantProvider)
    for spec in PROVIDER_SPECS.values():
        if spec.protocol in {WireProtocol.OPENAI_CHAT, WireProtocol.ANTHROPIC_MESSAGES}:
            assert spec.needs_model
            if spec.provider is not AssistantProvider.OPENAI_COMPATIBLE:
                assert spec.default_base_url.startswith(("https://", "http://localhost"))
    assert not provider_spec(AssistantProvider.OLLAMA).remote
    assert provider_spec(AssistantProvider.ANTHROPIC).default_model


def test_openai_request_uses_strict_json_schema_and_bearer_key(tmp_path: Path) -> None:
    transport = _Transport([_openai_reply(json.dumps(REVIEW_ANSWER))])
    gateway = _gateway(tmp_path, AssistantProvider.OPENAI, transport)

    result = gateway.review(
        CodexTaskType.DATASET_REVIEW, {"accepted_count": 12}, allow_fallback=False
    )

    assert isinstance(result.response, DatasetReview)
    assert result.response.approved
    assert not result.audit.fallback_used
    assert result.audit.environment == "openai"
    assert result.audit.version == "openai:test-model"
    url, headers, body = transport.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-value"
    assert body["model"] == "test-model"
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert set(schema["schema"]["required"]) == set(DatasetReview.model_fields)
    assert "accepted_count" in body["messages"][1]["content"][0]["text"]


def test_compatible_server_without_json_schema_is_retried_with_prompt_only(
    tmp_path: Path,
) -> None:
    transport = _Transport(
        [
            HttpReply(400, b'{"error": "response_format json_schema unsupported"}'),
            _openai_reply("```json\n" + json.dumps(REVIEW_ANSWER) + "\n```"),
        ]
    )
    gateway = _gateway(tmp_path, AssistantProvider.OLLAMA, transport, api_key=None)

    result = gateway.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False)

    assert result.response.model_dump()["approved"] is True
    assert result.audit.attempts == 2
    assert "response_format" in transport.calls[0][2]
    assert "response_format" not in transport.calls[1][2]
    assert transport.calls[0][0] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in transport.calls[0][1]


def test_reasoning_effort_is_sent_and_dropped_when_a_server_rejects_it(tmp_path: Path) -> None:
    transport = _Transport(
        [
            HttpReply(400, b'{"error": {"message": "unknown parameter reasoning_effort"}}'),
            _openai_reply(json.dumps(REVIEW_ANSWER)),
        ]
    )
    gateway = _gateway(tmp_path, AssistantProvider.OPENAI, transport, effort="high")

    result = gateway.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False)

    assert not result.audit.fallback_used
    assert transport.calls[0][2]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in transport.calls[1][2]


def test_anthropic_uses_forced_tool_and_reads_tool_input(tmp_path: Path) -> None:
    reply = {
        "content": [
            {"type": "text", "text": "Here is the review."},
            {"type": "tool_use", "name": "submit_review", "input": REVIEW_ANSWER},
        ]
    }
    transport = _Transport([HttpReply(200, json.dumps(reply).encode("utf-8"))])
    gateway = _gateway(tmp_path, AssistantProvider.ANTHROPIC, transport)

    result = gateway.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False)

    assert not result.audit.fallback_used
    url, headers, body = transport.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-test-value"
    assert headers["anthropic-version"]
    assert body["tool_choice"] == {"type": "tool", "name": "submit_review"}
    assert body["tools"][0]["input_schema"]["type"] == "object"


def _prepared(tmp_path: Path, name: str) -> PreparedCodexImage:
    path = tmp_path / "runtime" / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1, 1), "white").save(path, format="JPEG")
    return PreparedCodexImage(
        asset_id=path.stem,
        path=path,
        relative_name=name,
        source_sha256="a" * 64,
        output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        width=1,
        height=1,
        quality=95,
        byte_count=path.stat().st_size,
        profile=DEFAULT_CODEX_IMAGE_PROFILE,
    )


def _refinement_payload(image: PreparedCodexImage) -> dict[str, Any]:
    return {
        "assets": [{"asset_id": image.asset_id, "effective_tags": ["blue_hair"]}],
        "images": [
            {
                "asset_id": image.asset_id,
                "relative_name": image.relative_name,
                "working_sha256": image.source_sha256,
                "image_sha256": image.output_sha256,
                "width": image.width,
                "height": image.height,
                "quality": image.quality,
                "byte_count": image.byte_count,
                "profile": image.profile.model_dump(mode="json"),
            }
        ],
    }


def test_refinement_images_are_sent_inline_as_jpeg_data(tmp_path: Path) -> None:
    image = _prepared(tmp_path, "asset-a.jpg")
    answer = {
        "assets": [
            {
                "asset_id": "asset-a",
                "decision": "keep",
                "effective_tags": ["blue_hair"],
                "reason": "matches",
                "confidence": 0.9,
            }
        ],
        "trigger_word_candidates": [],
    }
    transport = _Transport([_openai_reply(json.dumps(answer))])
    gateway = _gateway(tmp_path, AssistantProvider.OPENROUTER, transport)

    result = gateway.review(
        CodexTaskType.DATASET_REFINEMENT,
        _refinement_payload(image),
        images=(image,),
        allow_fallback=False,
    )

    assert result.audit.image_count == 1
    content = transport.calls[0][2]["messages"][1]["content"]
    data_url = content[1]["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(data_url.split(",", 1)[1]) == image.path.read_bytes()
    assert str(tmp_path) not in json.dumps(transport.calls[0][2])


def test_image_upload_can_be_turned_off(tmp_path: Path) -> None:
    image = _prepared(tmp_path, "asset-a.jpg")
    transport = _Transport([])
    gateway = _gateway(tmp_path, AssistantProvider.OPENAI, transport, send_images=False)

    result = gateway.review(
        CodexTaskType.DATASET_REFINEMENT,
        _refinement_payload(image),
        images=(image,),
        allow_fallback=True,
    )

    assert transport.calls == []
    assert result.audit.fallback_used
    assert "image upload is turned off" in (result.warning or "")


def test_missing_key_or_model_falls_back_without_calling(tmp_path: Path) -> None:
    transport = _Transport([])
    no_key = _gateway(tmp_path, AssistantProvider.GEMINI, transport, api_key=None)
    result = no_key.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True)
    assert result.audit.fallback_used
    assert "no API key" in (result.warning or "")

    no_model = _gateway(tmp_path, AssistantProvider.OPENAI, transport, model="")
    with pytest.raises(CodexCallError, match="model ID"):
        no_model.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False)
    assert transport.calls == []


def test_rejected_key_and_schema_violations_are_reported(tmp_path: Path) -> None:
    unauthorized = _Transport([HttpReply(401, b"{}")])
    with pytest.raises(CodexCallError, match="rejected the API key"):
        _gateway(tmp_path, AssistantProvider.OPENAI, unauthorized).review(
            CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False
        )
    assert len(unauthorized.calls) == 1

    invalid = _Transport([_openai_reply('{"approved": "maybe"}')] * 3)
    result = _gateway(tmp_path, AssistantProvider.OPENAI, invalid).review(
        CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True
    )
    assert result.audit.fallback_used
    assert result.audit.attempts == 3
    assert "outside the schema" in (result.warning or "")


def test_rate_limits_are_retried_after_a_pause_and_errors_explain_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pauses: list[float] = []
    clock = {"now": 1000.0}
    monkeypatch.setattr("lora_factory.assistant.http_gateway.time.monotonic", lambda: clock["now"])

    def fake_sleep(seconds: float) -> None:
        pauses.append(seconds)
        clock["now"] += max(seconds, 0.05)

    monkeypatch.setattr("lora_factory.assistant.http_gateway.time.sleep", fake_sleep)
    limited = _Transport(
        [
            HttpReply(429, b'{"error": {"message": "Rate limit reached for model"}}'),
            _openai_reply(json.dumps(REVIEW_ANSWER)),
        ]
    )
    result = _gateway(tmp_path, AssistantProvider.OPENAI, limited).review(
        CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False
    )
    assert not result.audit.fallback_used
    assert len(limited.calls) == 2
    assert sum(pauses) >= 1.0  # waited before retrying

    missing_model = _Transport(
        [
            HttpReply(
                404,
                b'{"error": {"message": "The model gpt-x does not exist for '
                b'key sk-abcdef1234567"}}',
            )
        ]
    )
    with pytest.raises(CodexCallError) as raised:
        _gateway(tmp_path, AssistantProvider.OPENAI, missing_model).review(
            CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False
        )
    assert len(missing_model.calls) == 1  # 404 is not retried
    message = str(raised.value)
    assert "HTTP 404" in message and "does not exist" in message
    assert "sk-abcdef1234567" not in message and "[redacted]" in message


def test_image_upload_off_is_a_choice_even_when_ai_is_required(tmp_path: Path) -> None:
    image = _prepared(tmp_path, "asset-a.jpg")
    transport = _Transport([])
    result = _gateway(tmp_path, AssistantProvider.OPENAI, transport, send_images=False).review(
        CodexTaskType.DATASET_REFINEMENT,
        _refinement_payload(image),
        images=(image,),
        allow_fallback=False,
    )
    assert transport.calls == []
    assert result.audit.fallback_used
    assert "local rules were used" in (result.warning or "")


def test_cancelling_a_review_closes_the_in_flight_http_request(tmp_path: Path) -> None:
    """Cancel must cut the connection, not leave a request generating until its timeout."""

    import socket
    import threading
    import time

    from lora_factory.codex.gateway import CodexCallCancelled

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    request_seen = threading.Event()
    closed_after: list[float] = []

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            connection.settimeout(10)
            connection.recv(65536)  # the request arrives; never answer (a slow model)
            request_seen.set()
            started = time.monotonic()
            try:
                while connection.recv(65536):
                    pass
            except OSError:
                pass
            closed_after.append(time.monotonic() - started)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    gateway = HttpAssistantGateway(
        provider_spec(AssistantProvider.OPENAI_COMPATIBLE),
        AssistantSettings.model_validate(
            {
                "provider": AssistantProvider.OPENAI_COMPATIBLE,
                "model": "slow-model",
                "base_url": f"http://127.0.0.1:{port}/v1",
            }
        ),
        api_key="local",
        scratch_root=tmp_path / "runtime",
        timeout_seconds=60,
    )
    token = CancellationToken()
    threading.Thread(target=lambda: request_seen.wait(10) and token.cancel(), daemon=True).start()

    with pytest.raises(CodexCallCancelled):
        gateway.review(
            CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True, cancellation=token
        )
    thread.join(5)
    server.close()

    assert request_seen.is_set()
    assert closed_after and closed_after[0] < 3  # the server saw the client hang up


def test_cancellation_stops_before_calling(tmp_path: Path) -> None:
    token = CancellationToken()
    token.cancel()
    transport = _Transport([])
    with pytest.raises(Exception, match="cancel"):
        _gateway(tmp_path, AssistantProvider.OPENAI, transport).review(
            CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True, cancellation=token
        )
    assert transport.calls == []


def test_settings_reject_unsafe_urls_and_variable_names() -> None:
    with pytest.raises(ValueError, match="local server"):
        AssistantSettings(provider=AssistantProvider.OPENAI_COMPATIBLE, base_url="http://x.org")
    with pytest.raises(ValueError, match="credentials"):
        AssistantSettings(base_url="https://user:pass@example.org/v1")
    with pytest.raises(ValueError, match="environment variable"):
        AssistantSettings(api_key_env="MY KEY")
    local = AssistantSettings(base_url="http://127.0.0.1:8080/v1/")
    assert local.base_url == "http://127.0.0.1:8080/v1"
    # Settings files written before providers existed still load with Codex as default.
    legacy = AppSettings.model_validate(
        {"projects_root": "p", "managed_runtime_root": "r", "codex_runtime_root": "c"}
    )
    assert legacy.assistant.provider is AssistantProvider.CODEX_CLI


def _settings(tmp_path: Path, provider: AssistantProvider, **values: Any) -> AppSettings:
    return AppSettings(
        projects_root=tmp_path / "projects",
        managed_runtime_root=tmp_path / "runtime",
        codex_runtime_root=tmp_path / "codex",
        assistant=AssistantSettings(provider=provider, **values),
    )


def test_factory_returns_the_gateway_for_the_selected_provider(tmp_path: Path) -> None:
    adapter = CodexRuntimeAdapter()
    secrets = tmp_path / "secrets"
    codex = build_review_gateway(
        _settings(tmp_path, AssistantProvider.CODEX_CLI),
        codex_runtime=adapter,
        secrets_root=secrets,
    )
    assert isinstance(codex, CodexGateway)
    disabled = build_review_gateway(
        _settings(tmp_path, AssistantProvider.NONE), codex_runtime=adapter, secrets_root=secrets
    )
    assert isinstance(disabled, DisabledGateway)
    result = disabled.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False)
    assert result.audit.fallback_used and result.audit.environment == "none"
    http = build_review_gateway(
        _settings(tmp_path, AssistantProvider.LM_STUDIO, model="local"),
        codex_runtime=adapter,
        secrets_root=secrets,
    )
    assert isinstance(http, HttpAssistantGateway)
    assert http.base_url == "http://localhost:1234/v1"


def test_codex_gateway_runs_the_configured_cli_path(tmp_path: Path) -> None:
    adapter = CodexRuntimeAdapter(probe=True)
    custom = tmp_path / "tools" / "codex.exe"
    custom.parent.mkdir()
    custom.write_bytes(b"MZ")

    gateway = build_review_gateway(
        _settings(tmp_path, AssistantProvider.CODEX_CLI, executable=str(custom)),
        codex_runtime=adapter,
        secrets_root=tmp_path / "secrets",
    )
    assert isinstance(gateway, CodexGateway)
    assert gateway.runtime.executable == str(custom)
    assert gateway.runtime.resolve_executable() == str(custom.resolve())
    assert gateway.runtime.probe is True
    # The same variant (and its probed profiles) is reused for later reviews.
    again = build_review_gateway(
        _settings(tmp_path, AssistantProvider.CODEX_CLI, executable=str(custom)),
        codex_runtime=adapter,
        secrets_root=tmp_path / "secrets",
    )
    assert isinstance(again, CodexGateway) and again.runtime is gateway.runtime
    default = build_review_gateway(
        _settings(tmp_path, AssistantProvider.CODEX_CLI),
        codex_runtime=adapter,
        secrets_root=tmp_path / "secrets",
    )
    assert isinstance(default, CodexGateway) and default.runtime is adapter


def test_api_key_comes_from_environment_and_status_never_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = AssistantSettings(provider=AssistantProvider.OPENAI, model="m")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    status = assistant_status(settings, tmp_path)
    assert not status.ready and "OPENAI_API_KEY" in status.detail

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    assert resolve_api_key(settings, CredentialStore(tmp_path)) == "sk-secret-value"
    status = assistant_status(settings, tmp_path)
    assert status.ready
    assert "sk-secret-value" not in status.detail

    assert assistant_status(AssistantSettings(provider=AssistantProvider.NONE), tmp_path).ready


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")
def test_saved_key_is_encrypted_with_dpapi_and_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CredentialStore(tmp_path / "secrets")
    store.save(AssistantProvider.ANTHROPIC, "  sk-ant-test-value  ")

    stored = (tmp_path / "secrets" / "anthropic.dpapi").read_bytes()
    assert b"sk-ant-test-value" not in stored
    assert store.load(AssistantProvider.ANTHROPIC) == "sk-ant-test-value"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = AssistantSettings(provider=AssistantProvider.ANTHROPIC)
    assert resolve_api_key(settings, store) == "sk-ant-test-value"
    assert assistant_status(settings, tmp_path / "secrets").ready

    (tmp_path / "secrets" / "anthropic.dpapi").write_bytes(b"not-dpapi")
    with pytest.raises(CredentialStoreError):
        store.load(AssistantProvider.ANTHROPIC)
    assert resolve_api_key(settings, store) is None
    store.delete(AssistantProvider.ANTHROPIC)
    assert not store.has_key(AssistantProvider.ANTHROPIC)
    with pytest.raises(CredentialStoreError, match="empty"):
        store.save(AssistantProvider.ANTHROPIC, "   ")
