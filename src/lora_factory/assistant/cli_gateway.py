"""Structured reviews through locally installed agent CLIs (Claude Code, Antigravity).

Each call runs in its own throw-away folder under the scratch root that holds
only the sanitized request and the resized, metadata-free image copies.  The
CLIs run non-interactively with a JSON Schema for the answer, read-only tools
(Claude: only ``Read``, confined to that folder; Antigravity: plan mode in its
sandbox), no saved session, and a minimal environment.  Like the HTTP gateway,
any failure falls back to deterministic local rules when the caller allows it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lora_factory.assistant.http_gateway import _json_from_text
from lora_factory.assistant.providers import ProviderSpec, WireProtocol
from lora_factory.codex.environment import build_codex_environment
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
from lora_factory.util.process_tree import ProcessTree, process_tree_popen_kwargs

# Variables each CLI needs to find its sign-in and reach the network; nothing else
# from the application's environment is inherited.
_SHARED_KEYS = frozenset(
    {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "PROGRAMDATA", "PROGRAMFILES"}
)
_CLI_KEYS: dict[WireProtocol, frozenset[str]] = {
    WireProtocol.CLAUDE_CLI: frozenset(
        {
            "CLAUDE_CONFIG_DIR",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CODE_GIT_BASH_PATH",
        }
    ),
    WireProtocol.ANTIGRAVITY_CLI: frozenset(
        {
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "GOOGLE_CLOUD_PROJECT",
        }
    ),
}


def build_cli_environment(protocol: WireProtocol, source: Mapping[str, str]) -> dict[str, str]:
    environment = build_codex_environment(source)
    allowed = _SHARED_KEYS | _CLI_KEYS.get(protocol, frozenset())
    environment.update({key: value for key, value in source.items() if key.upper() in allowed})
    # Never look like a nested agent session of the CLI that may have launched us.
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        environment.pop(key, None)
    environment["NO_COLOR"] = "1"
    return environment


@dataclass(frozen=True, slots=True)
class CliInvocation:
    argv: tuple[str, ...]
    cwd: Path
    stdin: bytes | None
    environment: dict[str, str]
    timeout_seconds: float
    cancellation: CancellationToken | None = None


@dataclass(frozen=True, slots=True)
class CliOutcome:
    return_code: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    cancelled: bool = False


CliRunner = Callable[[CliInvocation], CliOutcome]


def run_cli(invocation: CliInvocation) -> CliOutcome:
    """Run one CLI with bounded time, responsive cancel, and whole-tree cleanup."""

    process = subprocess.Popen(  # noqa: S603 - fixed argv, shell=False, resolved .exe.
        list(invocation.argv),
        cwd=invocation.cwd,
        env=invocation.environment,
        stdin=subprocess.PIPE if invocation.stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        **process_tree_popen_kwargs(),
    )
    tree = ProcessTree(process)
    deadline = time.monotonic() + invocation.timeout_seconds
    pending_input = invocation.stdin
    timed_out = cancelled = False
    stdout = stderr = b""
    try:
        while True:
            if invocation.cancellation is not None and invocation.cancellation.cancelled:
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                stdout, stderr = process.communicate(
                    input=pending_input, timeout=min(0.25, remaining)
                )
            except subprocess.TimeoutExpired:
                pending_input = None  # input is only sent on the first call
                continue
            break
        if timed_out or cancelled:
            tree.kill()
            try:
                stdout, stderr = process.communicate(timeout=5)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                stdout, stderr = b"", b""
    finally:
        tree.close()
    return CliOutcome(process.returncode, stdout or b"", stderr or b"", timed_out, cancelled)


def _structured_answer(protocol: WireProtocol, stdout: bytes) -> Any:
    payload = json.loads(stdout.decode("utf-8", errors="replace").strip())
    if not isinstance(payload, dict):
        raise ValueError("The CLI did not print a JSON object")
    if protocol is WireProtocol.CLAUDE_CLI:
        if payload.get("is_error") or payload.get("subtype") not in {None, "success"}:
            raise ValueError(str(payload.get("result") or payload.get("subtype") or "error"))
        text_field = "result"
    else:
        if str(payload.get("status", "SUCCESS")).upper() != "SUCCESS":
            raise ValueError(str(payload.get("error") or payload.get("status")))
        text_field = "response"
    structured = payload.get("structured_output")
    if isinstance(structured, dict):
        return structured
    return _json_from_text(str(payload.get(text_field) or ""))


class CliAssistantGateway:
    """Same ``review`` contract as the Codex and HTTP gateways, over an agent CLI."""

    def __init__(
        self,
        spec: ProviderSpec,
        settings: AssistantSettings,
        *,
        executable: str | None,
        scratch_root: Path,
        timeout_seconds: int = 180,
        max_attempts: int = 2,
        runner: CliRunner | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        if spec.protocol not in {WireProtocol.CLAUDE_CLI, WireProtocol.ANTIGRAVITY_CLI}:
            raise ValueError(f"{spec.label} is not handled by the generic CLI gateway")
        self.spec = spec
        self.settings = settings
        self.executable = executable
        self.scratch_root = scratch_root
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.runner = runner or run_cli
        self.environment = build_cli_environment(
            spec.protocol, os.environ if environment is None else environment
        )

    @property
    def version(self) -> str:
        return f"{self.spec.provider.value}:{self.settings.model or 'cli-default'}"

    def _arguments(
        self, call_dir: Path, schema_path: Path, *, has_images: bool, remaining: float
    ) -> tuple[list[str], bool]:
        """Return argv and whether the prompt travels on stdin."""

        assert self.executable is not None
        schema_text = schema_path.read_text(encoding="utf-8")
        if self.spec.protocol is WireProtocol.CLAUDE_CLI:
            argv = [
                self.executable,
                "-p",
                "--output-format",
                "json",
                "--json-schema",
                schema_text,
                "--system-prompt",
                ASSISTANT_SYSTEM_PROMPT,
                "--no-session-persistence",
                "--safe-mode",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--permission-prompts",
                "none",
                "--tools",
                "Read" if has_images else "",
            ]
            if has_images:
                argv.append("--restricted")  # file tools confined to the call folder
            if self.settings.model:
                argv += ["--model", self.settings.model]
            if self.settings.effort:
                argv += ["--effort", self.settings.effort]
            return argv, True
        argv = [
            self.executable,
            "-p",
            "Read the file request.md in the current folder and follow it exactly. "
            "Answer only with the structured result it asks for.",
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--mode",
            "plan",
            "--sandbox",
            "--disable-slash-commands",
            "--print-timeout",
            f"{max(10, int(remaining) - 5)}s",
        ]
        if self.settings.model:
            argv += ["--model", self.settings.model]
        if self.settings.effort:
            argv += ["--effort", self.settings.effort]
        del call_dir
        return argv, False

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
            raw_images = sanitized.get("images")
            if not image_records or not isinstance(raw_images, (list, tuple)):
                raise ValueError("Dataset refinement requires image mappings and images")
            image_records = validate_codex_image_attachments(
                image_records, raw_images, scratch_root=self.scratch_root
            )
        schema = strict_output_schema(SCHEMA_MODELS[task_type])
        prompt = inline_prompt_for(task_type, sanitized, schema, images=image_records)
        image_hashes = tuple(sha256_file(image.path) for image in image_records)
        call_id = uuid.uuid4().hex
        started = time.monotonic()
        deadline = started + float(self.timeout_seconds)
        state: dict[str, Any] = {
            "attempts": 0,
            "exit": None,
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
                exit_code=state["exit"],
                duration_seconds=time.monotonic() - started,
                version=self.version,
                timed_out=state["timed_out"],
                fallback_used=fallback_used,
                attempts=state["attempts"],
                applied_changes={},
                image_input_sha256s=image_hashes,
                image_count=len(image_hashes),
                environment=self.spec.provider.value,
                runtime_profile=self.settings.model or "cli-default",
                completion_observed=state["completed"],
            )

        if image_records and not self.settings.send_images:
            return CodexGatewayResult(
                response=deterministic_fallback(task_type, sanitized),
                audit=audit(fallback_used=True),
                warning=f"{self.spec.label}: image upload is turned off; local rules were used",
            )
        warning: str | None = None
        response: StrictModel | None = None
        if self.executable is None:
            warning = f"{self.spec.label} is not installed on this PC"
        call_dir = self.scratch_root / "cli-calls" / call_id
        try:
            if warning is None:
                call_dir.mkdir(parents=True)
                schema_path = call_dir / "schema.json"
                schema_path.write_text(json.dumps(schema), encoding="utf-8")
                image_note = ""
                if image_records:
                    (call_dir / "images").mkdir()
                    for image in image_records:
                        shutil.copyfile(image.path, call_dir / "images" / image.relative_name)
                    image_note = (
                        "\n\nThe images are the files images/<name> in the current folder, in "
                        "asset order: "
                        + ", ".join(f"images/{image.relative_name}" for image in image_records)
                        + ". Open every image with your file-reading tool before answering."
                    )
                full_prompt = prompt + image_note
                (call_dir / "request.md").write_text(full_prompt, encoding="utf-8")
                while state["attempts"] < self.max_attempts and response is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 1:
                        state["timed_out"] = True
                        warning = f"{self.spec.label} timed out"
                        break
                    state["attempts"] += 1
                    argv, via_stdin = self._arguments(
                        call_dir,
                        schema_path,
                        has_images=bool(image_records),
                        remaining=remaining,
                    )
                    try:
                        outcome = self.runner(
                            CliInvocation(
                                argv=tuple(argv),
                                cwd=call_dir,
                                stdin=full_prompt.encode("utf-8") if via_stdin else None,
                                environment=self.environment,
                                timeout_seconds=remaining,
                                cancellation=cancellation,
                            )
                        )
                    except OSError as error:
                        warning = f"{self.spec.label} could not be started ({type(error).__name__})"
                        break
                    if outcome.cancelled:
                        raise CodexCallCancelled(audit=audit(fallback_used=False))
                    state["exit"] = outcome.return_code
                    state["result_sha"] = sha256_bytes(outcome.stdout)
                    if outcome.timed_out:
                        state["timed_out"] = True
                        warning = f"{self.spec.label} timed out"
                        break
                    try:
                        answer = _structured_answer(self.spec.protocol, outcome.stdout)
                        state["completed"] = True
                        response = SCHEMA_MODELS[task_type].model_validate(answer)
                    except (ValueError, TypeError) as error:
                        detail = " ".join(str(error).split())[:200]
                        if outcome.return_code not in (0, None) and not detail:
                            detail = f"exit code {outcome.return_code}"
                        warning = f"{self.spec.label} returned no valid answer" + (
                            f": {detail}" if detail else ""
                        )
                        response = None
                    else:
                        warning = None
        finally:
            shutil.rmtree(call_dir, ignore_errors=True)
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
