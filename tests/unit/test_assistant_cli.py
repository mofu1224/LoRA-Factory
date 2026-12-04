"""CLI providers (Codex, Claude Code, Antigravity): detection, discovery and gateway."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from lora_factory.assistant import discovery
from lora_factory.assistant.cli_gateway import (
    CliAssistantGateway,
    CliInvocation,
    CliOutcome,
    build_cli_environment,
    run_cli,
)
from lora_factory.assistant.discovery import discover_models
from lora_factory.assistant.providers import (
    PROVIDER_SPECS,
    ProviderRoute,
    WireProtocol,
    find_cli,
    provider_spec,
)
from lora_factory.codex.gateway import CodexCallError
from lora_factory.codex.process import build_codex_arguments
from lora_factory.codex.schemas import CodexTaskType, DatasetReview
from lora_factory.codex.scratch_repo import ScratchCall
from lora_factory.config.models import AssistantProvider, AssistantSettings
from lora_factory.core.cancellation import CancellationToken

REVIEW = {"approved": True, "warnings": [], "reason_summary": "fine", "confidence": 0.6}

CLAUDE_HELP = """
  --effort <level>                      Effort level for the current session
                                        (low, medium, high, xhigh, max)
  --model <model>                       Model for the current session. Provide
                                        an alias for the latest model (e.g.
                                        'fable', 'opus', or 'sonnet') or a
"""
AGY_HELP = "  --effort    Reasoning effort for the current CLI session (low|medium|high|xhigh|max)"
AGY_MODELS = "Fetching available models...\nmodel-a-high\tModel A (High)\nmodel-b\tModel B\n"
CODEX_MODELS = json.dumps(
    {
        "models": [
            {
                "slug": "gpt-listed",
                "display_name": "GPT Listed",
                "visibility": "list",
                "input_modalities": ["text", "image"],
                "default_reasoning_level": "medium",
                "supported_reasoning_levels": [{"effort": "low"}, {"effort": "medium"}],
            },
            {"slug": "gpt-hidden", "visibility": "hide", "input_modalities": ["text", "image"]},
            {"slug": "gpt-text-only", "visibility": "list", "input_modalities": ["text"]},
        ]
    }
)


def test_cli_and_api_routes_are_offered_for_codex_claude_and_antigravity() -> None:
    routes = {spec.provider: spec.route for spec in PROVIDER_SPECS.values()}
    for cli in (
        AssistantProvider.CODEX_CLI,
        AssistantProvider.CLAUDE_CLI,
        AssistantProvider.ANTIGRAVITY_CLI,
    ):
        assert routes[cli] is ProviderRoute.CLI
        assert provider_spec(cli).is_cli and not provider_spec(cli).needs_model
    for api in (AssistantProvider.OPENAI, AssistantProvider.ANTHROPIC, AssistantProvider.GEMINI):
        assert routes[api] is ProviderRoute.API


def test_find_cli_uses_native_executables_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = provider_spec(AssistantProvider.CLAUDE_CLI)
    shim = tmp_path / "claude.cmd"
    shim.write_text("@echo off", encoding="utf-8")
    monkeypatch.setattr(
        "lora_factory.assistant.providers.shutil.which",
        lambda name: str(shim) if name.startswith("claude") else None,
    )
    assert find_cli(spec) is None  # a .cmd shim is never executed

    exe = tmp_path / "claude.exe"
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(
        "lora_factory.assistant.providers.shutil.which",
        lambda name: str(exe) if name == ("claude.exe" if os.name == "nt" else "claude") else None,
    )
    assert find_cli(spec) == str(exe)
    assert find_cli(spec, str(exe)) == str(exe)
    assert find_cli(spec, str(tmp_path / "missing.exe")) is None
    assert find_cli(provider_spec(AssistantProvider.OPENAI)) is None


def _installed(monkeypatch: pytest.MonkeyPatch, path: str = "C:/tools/cli.exe") -> None:
    monkeypatch.setattr(discovery, "find_cli", lambda spec, executable="": path)


def test_discovery_reads_each_cli_without_starting_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch)
    calls: list[tuple[str, ...]] = []

    def run(argv: Sequence[str], timeout: float) -> str:
        calls.append(tuple(argv[1:]))
        return CODEX_MODELS

    codex = discover_models(AssistantSettings(provider=AssistantProvider.CODEX_CLI), run=run)
    assert calls == [("debug", "models")]  # a local catalog: no model turn, no quota
    assert [model.model_id for model in codex.models] == ["gpt-listed"]
    assert codex.models[0].efforts == ("low", "medium")
    assert codex.models[0].default_effort == "medium"

    claude = discover_models(
        AssistantSettings(provider=AssistantProvider.CLAUDE_CLI),
        run=lambda argv, timeout: CLAUDE_HELP,
    )
    assert [model.model_id for model in claude.models] == ["fable", "opus", "sonnet", "haiku"]
    assert claude.efforts == ("low", "medium", "high", "xhigh", "max")

    agy = discover_models(
        AssistantSettings(provider=AssistantProvider.ANTIGRAVITY_CLI),
        run=lambda argv, timeout: AGY_MODELS if argv[1:] == ["models"] else AGY_HELP,
    )
    assert [(model.model_id, model.label) for model in agy.models] == [
        ("model-a-high", "Model A (High)"),
        ("model-b", "Model B"),
    ]
    assert agy.efforts == ("low", "medium", "high", "xhigh", "max")


def test_discovery_reports_missing_cli_and_api_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "find_cli", lambda spec, executable="": None)
    missing = discover_models(AssistantSettings(provider=AssistantProvider.ANTIGRAVITY_CLI))
    assert not missing.installed and "not installed" in missing.error

    needs_key = discover_models(AssistantSettings(provider=AssistantProvider.OPENAI))
    assert "API key" in needs_key.error

    def get(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        assert url == "https://api.anthropic.com/v1/models"
        assert headers["x-api-key"] == "k" and headers["anthropic-version"]
        return json.dumps(
            {"data": [{"id": "claude-b", "display_name": "B"}, {"id": "claude-a"}]}
        ).encode()

    anthropic = discover_models(
        AssistantSettings(provider=AssistantProvider.ANTHROPIC), api_key="k", get=get
    )
    assert [model.model_id for model in anthropic.models] == ["claude-a", "claude-b"]
    assert anthropic.efforts == ()  # forced tool use cannot take an effort setting

    def openai_get(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        assert headers["Authorization"] == "Bearer k"
        return json.dumps(
            {"data": [{"id": "gpt-x"}, {"id": "text-embedding-3"}, {"id": "whisper-1"}]}
        ).encode()

    openai = discover_models(
        AssistantSettings(provider=AssistantProvider.OPENAI), api_key="k", get=openai_get
    )
    assert [model.model_id for model in openai.models] == ["gpt-x"]
    assert openai.efforts == ("low", "medium", "high")


class _FakeCli:
    def __init__(self, stdout: dict[str, Any] | bytes, *, timed_out: bool = False) -> None:
        self.stdout = stdout if isinstance(stdout, bytes) else json.dumps(stdout).encode()
        self.timed_out = timed_out
        self.invocations: list[CliInvocation] = []
        self.seen_files: list[list[str]] = []

    def __call__(self, invocation: CliInvocation) -> CliOutcome:
        self.invocations.append(invocation)
        self.seen_files.append(
            sorted(str(path.relative_to(invocation.cwd)) for path in invocation.cwd.rglob("*"))
        )
        return CliOutcome(0, self.stdout, b"", timed_out=self.timed_out)


def _cli_gateway(
    tmp_path: Path, provider: AssistantProvider, runner: _FakeCli, **settings: Any
) -> CliAssistantGateway:
    return CliAssistantGateway(
        provider_spec(provider),
        AssistantSettings(provider=provider, **settings),
        executable="C:/tools/cli.exe",
        scratch_root=tmp_path / "runtime",
        timeout_seconds=60,
        runner=runner,
        environment={"PATH": "x", "OPENAI_API_KEY": "secret", "CLAUDECODE": "1"},
    )


def test_claude_cli_runs_read_only_with_schema_and_prompt_on_stdin(tmp_path: Path) -> None:
    runner = _FakeCli({"type": "result", "subtype": "success", "structured_output": REVIEW})
    gateway = _cli_gateway(
        tmp_path, AssistantProvider.CLAUDE_CLI, runner, model="opus", effort="high"
    )

    result = gateway.review(CodexTaskType.DATASET_REVIEW, {"accepted": 3}, allow_fallback=False)

    assert isinstance(result.response, DatasetReview) and not result.audit.fallback_used
    invocation = runner.invocations[0]
    argv = list(invocation.argv)
    assert argv[:2] == ["C:/tools/cli.exe", "-p"]
    assert argv[argv.index("--tools") + 1] == ""  # no tools without images
    for flag in ("--no-session-persistence", "--safe-mode", "--strict-mcp-config"):
        assert flag in argv
    assert argv[argv.index("--model") + 1] == "opus"
    assert argv[argv.index("--effort") + 1] == "high"
    assert json.loads(argv[argv.index("--json-schema") + 1])["type"] == "object"
    assert invocation.stdin is not None and b'"accepted": 3' in invocation.stdin
    assert "OPENAI_API_KEY" not in invocation.environment  # other providers' secrets dropped
    assert "CLAUDECODE" not in invocation.environment
    assert not (tmp_path / "runtime" / "cli-calls").exists() or not any(
        (tmp_path / "runtime" / "cli-calls").iterdir()
    )


def test_antigravity_cli_reads_its_request_file_in_plan_mode(tmp_path: Path) -> None:
    runner = _FakeCli({"status": "SUCCESS", "response": json.dumps(REVIEW)})
    gateway = _cli_gateway(tmp_path, AssistantProvider.ANTIGRAVITY_CLI, runner, model="m-high")

    result = gateway.review(CodexTaskType.DATASET_REVIEW, {"accepted": 3}, allow_fallback=False)

    assert not result.audit.fallback_used  # parsed from the text response
    argv = list(runner.invocations[0].argv)
    assert argv[argv.index("--mode") + 1] == "plan"
    assert "--sandbox" in argv
    assert Path(argv[argv.index("--json-schema") + 1]).name == "schema.json"
    assert runner.invocations[0].stdin is None
    assert runner.seen_files[0] == ["request.md", "schema.json"]


def test_cli_errors_timeouts_and_missing_installs_fall_back(tmp_path: Path) -> None:
    failing = _FakeCli({"type": "result", "is_error": True, "result": "Not logged in"})
    result = _cli_gateway(tmp_path, AssistantProvider.CLAUDE_CLI, failing).review(
        CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True
    )
    assert result.audit.fallback_used and "Not logged in" in (result.warning or "")
    assert len(failing.invocations) == 2  # one retry

    slow = _FakeCli(b"", timed_out=True)
    with pytest.raises(CodexCallError, match="timed out"):
        _cli_gateway(tmp_path, AssistantProvider.ANTIGRAVITY_CLI, slow).review(
            CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=False
        )
    assert len(slow.invocations) == 1

    missing = CliAssistantGateway(
        provider_spec(AssistantProvider.CLAUDE_CLI),
        AssistantSettings(provider=AssistantProvider.CLAUDE_CLI),
        executable=None,
        scratch_root=tmp_path / "runtime",
    )
    result = missing.review(CodexTaskType.DATASET_REVIEW, {"x": 1}, allow_fallback=True)
    assert "not installed" in (result.warning or "")


def test_run_cli_feeds_stdin_and_stops_on_cancel(tmp_path: Path) -> None:
    import sys

    echo = run_cli(
        CliInvocation(
            argv=(sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"),
            cwd=tmp_path,
            stdin=b"hello",
            environment=dict(os.environ),
            timeout_seconds=30,
        )
    )
    assert echo.return_code == 0 and echo.stdout.strip() == b"HELLO"

    token = CancellationToken()
    token.cancel()
    stopped = run_cli(
        CliInvocation(
            argv=(sys.executable, "-c", "import time; time.sleep(30)"),
            cwd=tmp_path,
            stdin=None,
            environment=dict(os.environ),
            timeout_seconds=30,
            cancellation=token,
        )
    )
    assert stopped.cancelled


def test_cli_environment_keeps_only_sign_in_and_os_variables() -> None:
    source = {
        "PATH": "p",
        "USERPROFILE": "u",
        "ANTHROPIC_API_KEY": "a",
        "GEMINI_API_KEY": "g",
        "OPENAI_API_KEY": "o",
        "HTTPS_PROXY": "proxy",
    }
    claude = build_cli_environment(WireProtocol.CLAUDE_CLI, source)
    agy = build_cli_environment(WireProtocol.ANTIGRAVITY_CLI, source)
    assert {"PATH", "USERPROFILE", "ANTHROPIC_API_KEY", "HTTPS_PROXY"} <= set(claude)
    assert "GEMINI_API_KEY" not in claude and "OPENAI_API_KEY" not in claude
    assert "GEMINI_API_KEY" in agy and "ANTHROPIC_API_KEY" not in agy


def test_codex_receives_the_chosen_model_and_effort(tmp_path: Path) -> None:
    call = ScratchCall(
        root=tmp_path,
        input_path=tmp_path / "input.json",
        schema_path=tmp_path / "schema.json",
        output_path=tmp_path / "output.json",
        events_path=tmp_path / "events.jsonl",
        stderr_path=tmp_path / "stderr.log",
    )
    argv = build_codex_arguments(
        executable="codex", call=call, prompt="p", model="gpt-listed", effort="high"
    )
    assert argv[argv.index("--model") + 1] == "gpt-listed"
    assert 'model_reasoning_effort="high"' in argv
    plain = build_codex_arguments(executable="codex", call=call, prompt="p")
    assert "--model" not in plain


def test_model_and_effort_are_plain_tokens() -> None:
    with pytest.raises(ValueError, match="Model and effort"):
        AssistantSettings(model="opus --dangerously-skip-permissions")
    with pytest.raises(ValueError, match="Model and effort"):
        AssistantSettings(effort='high" ; rm')
    with pytest.raises(ValueError, match=r"\.exe"):
        AssistantSettings(executable="C:/tools/claude.cmd")
    assert AssistantSettings(model="vendor/model:free", effort="xhigh").model == "vendor/model:free"
