"""Batched sd-scripts sampling and family-specific sampler arguments."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from lora_factory.application import service as application_service
from lora_factory.config.models import ModelComponents
from lora_factory.core.cancellation import CancellationToken
from lora_factory.model.families import ModelFamily
from lora_factory.sampling.backend import SampleRequest
from lora_factory.sampling.sd_scripts_backend import SdScriptsSampler
from lora_factory.training.process_manager import ManagedProcessResult

GPU_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class RecordingSdScripts:
    """Fake process manager that mimics sd-scripts' sequential PNG output."""

    def __init__(self, *, return_code: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.return_code = return_code

    def run(
        self,
        arguments: list[str],
        *,
        cwd: Path,
        environment: dict[str, str],
        stdout_path: Path,
        stderr_path: Path,
        cancellation: CancellationToken,
        timeout_seconds: int | None,
        on_line: Callable[[str, str], None],
    ) -> ManagedProcessResult:
        del cwd, environment, cancellation, timeout_seconds, on_line
        self.calls.append(list(arguments))
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        outdir = Path(arguments[arguments.index("--outdir") + 1])
        if self.return_code == 0:
            if "--from_file" in arguments:
                lines = Path(arguments[arguments.index("--from_file") + 1]).read_text(
                    encoding="utf-8"
                )
                seeds = [int(match) for match in re.findall(r"--d (\d+)", lines)]
                for index, seed in enumerate(seeds, start=1):
                    _png(outdir / f"im_{index:06d}.png", seed)
            else:
                _png(outdir / "im_single.png", int(arguments[arguments.index("--seed") + 1]))
        return ManagedProcessResult(
            return_code=self.return_code,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            cancelled=False,
            timed_out=False,
            duration_seconds=0.0,
        )


def _png(path: Path, seed: int) -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text("seed", str(seed))
    Image.new("RGB", (8, 8), (seed % 255, 0, 0)).save(path, pnginfo=info)


def _requests(tmp_path: Path, checkpoint_count: int) -> list[SampleRequest]:
    requests: list[SampleRequest] = []
    for checkpoint in range(checkpoint_count):
        for weight in (0.6, 1.0):
            for seed in (101, 202):
                requests.append(
                    SampleRequest(
                        checkpoint_id=f"epoch-{checkpoint + 1}",
                        checkpoint_path=tmp_path / f"epoch-{checkpoint + 1}.safetensors",
                        base_model_path=tmp_path / "base.safetensors",
                        prompt_id="portrait",
                        prompt="lfx_token, 1girl, portrait",
                        negative_prompt="lowres",
                        seed=seed,
                        weight=weight,
                        width=768,
                        height=768,
                    )
                )
    return requests


def _sampler(tmp_path: Path, runner: RecordingSdScripts, **kwargs: object) -> SdScriptsSampler:
    return SdScriptsSampler(
        python_executable=tmp_path / "python.exe",
        sd_scripts_root=tmp_path / "sd-scripts",
        commit="0" * 40,
        gpu_uuid=GPU_UUID,
        process_manager=runner,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


def test_sdxl_samples_load_the_model_once_per_checkpoint(tmp_path: Path) -> None:
    runner = RecordingSdScripts()
    sampler = _sampler(tmp_path, runner)
    requests = _requests(tmp_path, checkpoint_count=3)
    seen: list[str] = []

    results = sampler.sample_many(
        requests, tmp_path / "samples", lambda result: seen.append(result.request.checkpoint_id)
    )

    # 12 images, 3 checkpoints -> 3 sampler processes instead of 12 model loads.
    assert len(runner.calls) == 3
    assert len(results) == len(requests) == len(seen)
    assert all(result.success for result in results)
    assert [result.request for result in results] == requests
    for result in results:
        assert result.image_path.is_file()
        assert result.metadata_path.is_file()
        with Image.open(result.image_path) as image:
            assert image.text["seed"] == str(result.request.seed)
    first = runner.calls[0]
    assert first[1].endswith("sdxl_gen_img.py")
    assert "--sequential_file_name" in first
    prompt_lines = (
        Path(first[first.index("--from_file") + 1]).read_text(encoding="utf-8").splitlines()
    )
    assert prompt_lines[0] == (
        "lfx_token, 1girl, portrait --n lowres --w 768 --h 768 --s 24 --l 5.0 --d 101 --am 0.6"
    )


def test_batch_failure_marks_every_request_failed(tmp_path: Path) -> None:
    runner = RecordingSdScripts(return_code=1)
    results = _sampler(tmp_path, runner).sample_many(
        _requests(tmp_path, checkpoint_count=1), tmp_path / "samples"
    )

    assert len(runner.calls) == 1
    assert [result.success for result in results] == [False] * 4
    assert all(result.error == "sd-scripts sampler exited with 1" for result in results)


def test_prompts_that_cannot_be_line_encoded_fall_back_to_single_runs(tmp_path: Path) -> None:
    runner = RecordingSdScripts()
    requests = [
        request.model_copy(update={"prompt": "token --d 999 injected"})
        for request in _requests(tmp_path, checkpoint_count=1)[:2]
    ]

    results = _sampler(tmp_path, runner).sample_many(requests, tmp_path / "samples")

    assert len(runner.calls) == 2
    assert all("--from_file" not in call for call in runner.calls)
    assert all(result.success for result in results)


def test_sdxl_v_prediction_uses_gen_img_with_v_parameterization(tmp_path: Path) -> None:
    sampler = _sampler(
        tmp_path,
        RecordingSdScripts(),
        v_parameterization=True,
        zero_terminal_snr=True,
    )
    arguments = sampler.build_arguments(_requests(tmp_path, 1)[0], tmp_path / "out")

    assert arguments[1].endswith("gen_img.py")
    assert "--sdxl" in arguments
    assert "--v_parameterization" in arguments
    assert "--zero_terminal_snr" in arguments


def test_anima_sampler_passes_lora_and_components_to_minimal_inference(tmp_path: Path) -> None:
    components = ModelComponents(
        qwen3=tmp_path / "qwen_3_06b_base.safetensors",
        vae=tmp_path / "qwen_image_vae.safetensors",
    )
    runner = RecordingSdScripts()
    sampler = _sampler(tmp_path, runner, model_family=ModelFamily.ANIMA, components=components)
    request = _requests(tmp_path, 1)[0]

    arguments = sampler.build_arguments(request, tmp_path / "out")

    assert arguments[1].endswith("anima_minimal_inference.py")
    assert arguments[arguments.index("--dit") + 1] == str(request.base_model_path)
    assert arguments[arguments.index("--lora_weight") + 1] == str(request.checkpoint_path)
    assert arguments[arguments.index("--lora_multiplier") + 1] == "0.6"
    assert arguments[arguments.index("--text_encoder") + 1] == str(components.qwen3)
    assert arguments[arguments.index("--vae") + 1] == str(components.vae)
    assert not sampler.spec.batched_sampling


def test_link_or_copy_hard_links_and_falls_back_to_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "asset.png"
    source.write_bytes(b"png-bytes")
    linked = tmp_path / "train" / "asset.png"
    linked.parent.mkdir()

    application_service._link_or_copy(source, linked)
    assert linked.read_bytes() == b"png-bytes"
    assert os.path.samefile(source, linked)

    def refuse(_source: object, _destination: object) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr(application_service.os, "link", refuse)
    copied = tmp_path / "other" / "asset.png"
    copied.parent.mkdir()
    application_service._link_or_copy(source, copied)
    assert copied.read_bytes() == b"png-bytes"
    assert not os.path.samefile(source, copied)
