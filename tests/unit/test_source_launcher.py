from __future__ import annotations

import re

from lora_factory.application.service import repository_root
from lora_factory.runtime.toolchain import UV_PIN


def _launch_script() -> str:
    return (repository_root() / "scripts" / "launch.ps1").read_text(encoding="utf-8")


def _launcher_constant(name: str) -> str:
    match = re.search(rf"^\${name} = '?([^'\r\n]+)'?\s*$", _launch_script(), re.MULTILINE)
    assert match is not None, name
    return match.group(1)


def test_launcher_downloads_the_same_pinned_uv_as_the_application() -> None:
    assert _launcher_constant("UvVersion") == UV_PIN.version
    assert _launcher_constant("UvUrl") == UV_PIN.url
    assert _launcher_constant("UvSha256") == UV_PIN.sha256
    assert int(_launcher_constant("UvSize")) == UV_PIN.size_bytes


def test_launcher_installs_the_locked_environment_inside_the_checkout() -> None:
    script = _launch_script()

    assert "'sync', '--frozen', '--no-dev'" in script
    assert "$env:UV_PYTHON_PREFERENCE = 'only-managed'" in script
    assert "Join-Path $root 'python'" in script
    assert "Join-Path $root 'cache\\uv'" in script
    assert "Join-Path $root 'tools\\uv'" in script


def test_launcher_scripts_are_ascii_for_windows_powershell_and_cmd() -> None:
    root = repository_root()
    for path in (root / "LoRA-Factory.cmd", root / "scripts" / "launch.ps1"):
        path.read_bytes().decode("ascii")


def test_cmd_waits_only_for_a_failed_double_click_launch() -> None:
    script = (repository_root() / "LoRA-Factory.cmd").read_text(encoding="ascii")
    lines = [line.strip().lower() for line in script.splitlines()]

    assert lines.count("pause") == 1
    assert lines.index(":failed") < lines.index("pause")
    assert 'if "%~1"=="" goto interactive' in lines
    assert '"%lf_root%.venv\\scripts\\lora-factory.exe" %*' in lines
