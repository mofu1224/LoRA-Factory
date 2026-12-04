"""Structured reviews through HTTP AI providers (OpenAI-style or Anthropic).

The gateway honours the same contract as the Codex CLI gateway: the input is
sanitized, the answer must validate against the task's strict schema, every
call leaves an audit record, and a failure falls back to deterministic local
rules when the caller allows it.  Only the sanitized JSON and the already
metadata-free, resized JPEG derivatives leave the machine.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lora_factory.assistant.providers import (
    ProviderSpec,
    WireProtocol,
    effective_base_url,
    effective_model,
)
from lora_factory.codex.fallback import deterministic_fallback
from lora_factory.codex.gateway import (
    CodexAudit,
    CodexCallCancelled,
    CodexCallError,
    CodexGatewayResult,
)
from lora_factory.codex.image_attachment import (
    PreparedCodexImage,
    validate_codex_image_attachments,
)
from lora_factory.codex.prompts import ASSISTANT_SYSTEM_PROMPT, inline_prompt_for
from lora_factory.codex.schemas import (
    SCHEMA_MODELS,
    CodexTaskType,
    StrictModel,
    strict_output_schema,
)
from lora_factory.config.models import AssistantSettings
from lora_factory.core.cancellation import CancellationToken
from lora_factory.packaging.metadata import sanitize_public_metadata
from lora_factory.util.hashing import sha256_bytes, sha256_file

_ANTHROPIC_VERSION = "2023-06-01"
_TOOL_NAME = "submit_review"
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
# Rate limits, overload and server errors are worth retrying after a pause.
_TRANSIENT_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_SECRET_LIKE = re.compile(r"(?i)\b(?:sk|pk|rk|hf|ghp|gho|xox[abp]|aiza)[-_A-Za-z0-9]{6,}")


def _error_detail(body: bytes) -> str:
    """Short, secret-free reason from a provider error body (JSON or plain text)."""

    text = body[:4096].decode("utf-8", errors="replace").strip()
    message: object = ""
    try:
        payload = json.loads(text)
    except ValueError:
        message = "" if text.startswith("<") else text
    else:
        if isinstance(payload, dict):
            error = payload.get("error", payload.get("message", ""))
            message = error.get("message", "") if isinstance(error, dict) else error
    cleaned = _SECRET_LIKE.sub("[redacted]", " ".join(str(message).split()))
    return cleaned[:200]


@dataclass(frozen=True, slots=True)
class HttpReply:
    status: int
    body: bytes


Transport = Callable[[str, Mapping[str, str], bytes, float], HttpReply]


class AssistantUnavailable(RuntimeError):
    """The provider is not configured well enough to be called."""


class _ConnectionTracker:
    """Remember the open sockets of in-flight requests so Cancel can cut them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connections: set[http.client.HTTPConnection] = set()

    def track(self, connection: http.client.HTTPConnection) -> http.client.HTTPConnection:
        with self._lock:
            self._connections.add(connection)
        return connection

    def forget(self, connection: http.client.HTTPConnection) -> None:
        with self._lock:
            self._connections.discard(connection)

    def abort_all(self) -> int:
        with self._lock:
            connections = list(self._connections)
            self._connections.clear()
        for connection in connections:
            sock = connection.sock
            if sock is not None:
                # Unblocks a pending send/recv on the worker thread at once.
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            connection.close()
        return len(connections)


class _TrackingHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, tracker: _ConnectionTracker) -> None:
        super().__init__()
        self._tracker = tracker

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        def connect(host: str, **kwargs: Any) -> http.client.HTTPConnection:
            return self._tracker.track(http.client.HTTPConnection(host, **kwargs))

        return self.do_open(connect, req)


class _TrackingHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, tracker: _ConnectionTracker) -> None:
        super().__init__()
        self._tracker = tracker

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        def connect(host: str, **kwargs: Any) -> http.client.HTTPConnection:
            return self._tracker.track(http.client.HTTPSConnection(host, **kwargs))

        return self.do_open(connect, req, context=self._context)  # type: ignore[attr-defined]


class UrllibTransport:
    """Default transport: urllib (honours proxy variables) with an ``abort`` hook.

    Cancelling a review closes the connection instead of leaving a daemon thread
    uploading images or waiting for a paid generation until the timeout.
    """

    def __init__(self) -> None:
        self._tracker = _ConnectionTracker()

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> HttpReply:
        request = urllib.request.Request(  # noqa: S310 - scheme validated by AssistantSettings.
            url, data=body, headers=dict(headers), method="POST"
        )
        opener = urllib.request.build_opener(
            _TrackingHTTPHandler(self._tracker), _TrackingHTTPSHandler(self._tracker)
        )
        try:
            with opener.open(request, timeout=timeout) as response:
                return HttpReply(int(response.status), response.read(_MAX_RESPONSE_BYTES))
        except urllib.error.HTTPError as error:
            return HttpReply(int(error.code), error.read(_MAX_RESPONSE_BYTES))

    def abort(self) -> None:
        self._tracker.abort_all()


def urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes, timeout: float
) -> HttpReply:
    """One-shot request without an abort hook (kept for callers that pass a function)."""

    return UrllibTransport()(url, headers, body, timeout)


class _CallTimedOut(RuntimeError):
    pass


class _CallCancelled(RuntimeError):
    pass


def _call_with_cancellation(
    transport: Transport,
    arguments: tuple[str, Mapping[str, str], bytes, float],
    *,
    deadline: float,
    cancellation: CancellationToken | None,
) -> HttpReply:
    """Run a blocking request in a daemon thread so Cancel stays responsive."""

    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["reply"] = transport(*arguments)
        except BaseException as error:  # re-raised on the caller thread
            outcome["error"] = error

    worker = threading.Thread(target=target, name="assistant-http", daemon=True)
    worker.start()
    while worker.is_alive():
        stop: type[RuntimeError] | None = None
        if cancellation is not None and cancellation.cancelled:
            stop = _CallCancelled
        elif time.monotonic() >= deadline:
            stop = _CallTimedOut
        if stop is not None:
            # Cut the in-flight request so it stops uploading / generating (and billing).
            abort = getattr(transport, "abort", None)
            if callable(abort):
                abort()
                worker.join(2.0)
            raise stop
        worker.join(0.05)
    if "error" in outcome:
        raise outcome["error"]
    reply: HttpReply = outcome["reply"]
    return reply


def _json_from_text(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The provider answer contains no JSON object")
    return json.loads(stripped[start : end + 1])


class HttpAssistantGateway:
    """Same ``review`` contract as :class:`CodexGateway`, over an HTTP API."""

    def __init__(
        self,
        spec: ProviderSpec,
        settings: AssistantSettings,
        *,
        api_key: str | None,
        scratch_root: Path,
        timeout_seconds: int = 180,
        max_attempts: int = 3,
        transport: Transport | None = None,
    ) -> None:
        if spec.protocol not in {WireProtocol.OPENAI_CHAT, WireProtocol.ANTHROPIC_MESSAGES}:
            raise ValueError(f"{spec.label} is not an HTTP provider")
        if timeout_seconds <= 0 or not 1 <= max_attempts <= 4:
            raise ValueError("Invalid assistant timeout or attempt budget")
        self.spec = spec
        self.settings = settings
        self.api_key = api_key
        self.scratch_root = scratch_root
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.transport: Transport = transport or UrllibTransport()
        self.base_url = effective_base_url(settings)
        self.model = effective_model(settings)

    @property
    def version(self) -> str:
        return f"{self.spec.provider.value}:{self.model or 'unset'}"

    def unavailable_reason(self) -> str | None:
        if not self.base_url:
            return f"{self.spec.label}: set the API base URL in Settings"
        if not self.model:
            return f"{self.spec.label}: set a model ID in Settings"
        if self.spec.requires_key and not self.api_key:
            return f"{self.spec.label}: no API key is saved or set in the environment"
        return None

    # Request construction ---------------------------------------------------------------

    def _image_payloads(self, images: Sequence[PreparedCodexImage]) -> list[str]:
        return [base64.b64encode(image.path.read_bytes()).decode("ascii") for image in images]

    def _openai_request(
        self, prompt: str, schema: dict[str, Any], images: list[str], *, structured: bool
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content += [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}
            for data in images
        ]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ASSISTANT_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        if structured:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "lora_factory_review", "strict": True, "schema": schema},
            }
            if self.settings.effort:
                # Dropped together with response_format when a server rejects either.
                body["reasoning_effort"] = self.settings.effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url}/chat/completions", headers, body

    def _anthropic_request(
        self, prompt: str, schema: dict[str, Any], images: list[str]
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
            }
            for data in images
        ]
        content.append({"type": "text", "text": prompt})
        body = {
            "model": self.model,
            "max_tokens": 8192,
            "system": ASSISTANT_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
            "tools": [
                {
                    "name": _TOOL_NAME,
                    "description": "Submit the structured LoRA Factory review.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": _TOOL_NAME},
        }
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return f"{self.base_url}/messages", headers, body

    def _answer(self, reply: HttpReply) -> Any:
        payload = json.loads(reply.body.decode("utf-8"))
        if self.spec.protocol is WireProtocol.ANTHROPIC_MESSAGES:
            for block in payload.get("content", ()):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return block.get("input")
            raise ValueError("The Anthropic answer has no tool_use block")
        message = payload["choices"][0]["message"]
        if message.get("refusal"):
            raise ValueError("The provider refused the request")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        return _json_from_text(str(content or ""))

    # Review --------------------------------------------------------------------------------

    def review(
        self,
        task_type: CodexTaskType,
        sanitized_input: dict[str, Any],
        *,
        images: Sequence[PreparedCodexImage] = (),
        allow_fallback: bool,
        cancellation: CancellationToken | None = None,
    ) -> CodexGatewayResult:
        if cancellation is not None:
            cancellation.raise_if_cancelled()
        sanitized = sanitize_public_metadata(sanitized_input)
        if not isinstance(sanitized, dict):
            raise ValueError("Assistant input must remain a mapping after sanitization")
        image_records = tuple(
            PreparedCodexImage.model_validate(image.model_dump(mode="python")) for image in images
        )
        if task_type is CodexTaskType.DATASET_REFINEMENT:
            if not image_records:
                raise ValueError("Dataset refinement requires at least one image")
            raw_images = sanitized.get("images")
            if not isinstance(raw_images, (list, tuple)) or not all(
                isinstance(item, dict) for item in raw_images
            ):
                raise ValueError("Dataset refinement payload must contain image mappings")
            image_records = validate_codex_image_attachments(
                image_records, raw_images, scratch_root=self.scratch_root
            )
        response_model = SCHEMA_MODELS[task_type]
        schema = strict_output_schema(response_model)
        prompt = inline_prompt_for(task_type, sanitized, schema, images=image_records)
        image_hashes = tuple(sha256_file(image.path) for image in image_records)
        call_id = uuid.uuid4().hex
        started = time.monotonic()
        deadline = started + float(self.timeout_seconds)
        state: dict[str, Any] = {
            "attempts": 0,
            "status": None,
            "timed_out": False,
            "result_sha": None,
            "completed": False,
        }

        def audit(*, fallback_used: bool) -> CodexAudit:
            return CodexAudit(
                call_id=call_id,
                task_type=task_type,
                timestamp=datetime.now(UTC),
                prompt_sha256=sha256_bytes(prompt.encode("utf-8")),
                schema_sha256=sha256_bytes(json.dumps(schema, sort_keys=True).encode("utf-8")),
                input_sha256=sha256_bytes(
                    json.dumps(sanitized, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ),
                result_sha256=state["result_sha"],
                exit_code=state["status"],
                duration_seconds=time.monotonic() - started,
                version=self.version,
                timed_out=state["timed_out"],
                fallback_used=fallback_used,
                attempts=state["attempts"],
                applied_changes={},
                image_input_sha256s=image_hashes,
                image_count=len(image_hashes),
                environment=self.spec.provider.value,
                runtime_profile=self.model or "unset",
                completion_observed=state["completed"],
            )

        if image_records and not self.settings.send_images:
            # The user chose not to upload images: local rules are the requested
            # behaviour, so this is never a failure even where AI is mandatory.
            return CodexGatewayResult(
                response=deterministic_fallback(task_type, sanitized),
                audit=audit(fallback_used=True),
                warning=f"{self.spec.label}: image upload is turned off; local rules were used",
            )
        warning = self.unavailable_reason()
        response: StrictModel | None = None
        structured = True

        def back_off(attempt: int) -> None:
            """Wait 1 s, 2 s, … before retrying a transient failure, within the budget."""

            if attempt >= self.max_attempts:
                return  # no retry follows the last attempt, so do not wait for one
            pause_until = min(deadline, time.monotonic() + float(attempt))
            while time.monotonic() < pause_until:
                if cancellation is not None and cancellation.cancelled:
                    raise CodexCallCancelled(audit=audit(fallback_used=False))
                time.sleep(min(0.05, max(0.0, pause_until - time.monotonic())))

        if warning is None:
            encoded_images = self._image_payloads(image_records)
            while state["attempts"] < self.max_attempts and response is None:
                if cancellation is not None and cancellation.cancelled:
                    raise CodexCallCancelled(audit=audit(fallback_used=False))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    state["timed_out"] = True
                    warning = f"{self.spec.label} timed out"
                    break
                state["attempts"] += 1
                if self.spec.protocol is WireProtocol.ANTHROPIC_MESSAGES:
                    url, headers, body = self._anthropic_request(prompt, schema, encoded_images)
                else:
                    url, headers, body = self._openai_request(
                        prompt, schema, encoded_images, structured=structured
                    )
                try:
                    reply = _call_with_cancellation(
                        self.transport,
                        (url, headers, json.dumps(body).encode("utf-8"), remaining),
                        deadline=deadline,
                        cancellation=cancellation,
                    )
                except _CallCancelled:
                    raise CodexCallCancelled(audit=audit(fallback_used=False)) from None
                except _CallTimedOut:
                    state["timed_out"] = True
                    warning = f"{self.spec.label} timed out"
                    break
                except OSError as error:
                    warning = f"{self.spec.label} could not be reached ({type(error).__name__})"
                    back_off(state["attempts"])
                    continue
                state["status"] = reply.status
                state["result_sha"] = sha256_bytes(reply.body)
                if (
                    reply.status == 400
                    and structured
                    and self.spec.protocol is WireProtocol.OPENAI_CHAT
                ):
                    # Some compatible servers reject json_schema; retry once with the
                    # schema in the prompt only.
                    structured = False
                    warning = f"{self.spec.label} rejected structured output; retried without it"
                    continue
                if reply.status in {401, 403}:
                    warning = f"{self.spec.label} rejected the API key (HTTP {reply.status})"
                    break
                if reply.status != 200:
                    detail = _error_detail(reply.body)
                    warning = f"{self.spec.label} returned HTTP {reply.status}" + (
                        f": {detail}" if detail else ""
                    )
                    if reply.status in _TRANSIENT_STATUSES:
                        back_off(state["attempts"])
                        continue
                    break  # 404 model not found, 422 invalid request: retrying cannot help.
                state["completed"] = True
                try:
                    response = response_model.model_validate(self._answer(reply))
                except (ValueError, KeyError, IndexError, TypeError):
                    warning = f"{self.spec.label} returned an answer outside the schema"
                    response = None
                else:
                    warning = None
        if response is None:
            if not allow_fallback:
                raise CodexCallError(
                    warning or f"{self.spec.label} is unavailable",
                    audit=audit(fallback_used=False),
                )
            return CodexGatewayResult(
                response=deterministic_fallback(task_type, sanitized),
                audit=audit(fallback_used=True),
                warning=warning or f"{self.spec.label} is unavailable",
            )
        return CodexGatewayResult(response=response, audit=audit(fallback_used=False))
