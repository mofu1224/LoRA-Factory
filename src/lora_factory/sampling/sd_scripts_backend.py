"""Pinned sd-scripts sampler adapter with one selected visible GPU.

SD 1.x and SDXL checkpoints are sampled in batches: every request for one
LoRA checkpoint goes through a single ``--from_file`` invocation, so the base
model is loaded once per checkpoint instead of once per image.  Per-line
``--d``/``--am``/``--w``/``--h`` options keep seeds, LoRA weights, and sizes
exactly as requested.  Flow-matching families use their minimal inference
scripts one request at a time.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from PIL import Image

from lora_factory.config.models import ModelComponents
from lora_factory.core.cancellation import CancellationToken
from lora_factory.gpu.models import GpuBinding
from lora_factory.model.families import ComponentRole, ModelFamily, family_spec
from lora_factory.sampling.backend import SampleRequest, SampleResult
from lora_factory.training.process_manager import ManagedProcessResult, ProcessManager
from lora_factory.util.json import write_json_atomic

_LUMINA_SYSTEM_PROMPT = (
    "You are an assistant designed to generate high-quality images based on user prompts."
)


class ProcessRunner(Protocol):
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
    ) -> ManagedProcessResult: ...


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "-", value).strip(".-")
    return cleaned[:80] or "sample"


def _request_directory(output_directory: Path, request: SampleRequest) -> Path:
    return output_directory / _safe_component(
        f"{request.checkpoint_id}-{request.prompt_id}-{request.seed}-{request.weight:.2f}"
    )


def _batchable_text(value: str) -> bool:
    return "\n" not in value and "\r" not in value and " --" not in f" {value}"


class SdScriptsSampler:
    def __init__(
        self,
        *,
        python_executable: Path,
        sd_scripts_root: Path,
        commit: str,
        gpu_uuid: str | None = None,
        binding: GpuBinding | None = None,
        precision: str = "bf16",
        process_manager: ProcessManager | None = None,
        cancellation: CancellationToken | None = None,
        timeout_seconds: int = 600,
        model_family: ModelFamily = ModelFamily.SDXL,
        v_parameterization: bool = False,
        zero_terminal_snr: bool = False,
        components: ModelComponents | None = None,
    ) -> None:
        if precision not in {"bf16", "fp16", "fp32"}:
            raise ValueError("Unsupported sampler precision")
        resolved_uuid = binding.uuid if binding is not None else gpu_uuid
        if resolved_uuid is None or not resolved_uuid.startswith("GPU-"):
            raise ValueError("A physical NVIDIA GPU UUID is required")
        self.python_executable = python_executable.resolve(strict=False)
        self.sd_scripts_root = sd_scripts_root.resolve(strict=False)
        self.gpu_uuid = resolved_uuid
        self.binding = binding
        self.commit = commit
        self.precision = precision
        self.process_manager = process_manager or ProcessManager()
        self.cancellation = cancellation or CancellationToken()
        self.timeout_seconds = timeout_seconds
        self.model_family = model_family
        self.spec = family_spec(model_family)
        self.v_parameterization = v_parameterization
        self.zero_terminal_snr = zero_terminal_snr
        self.components = (components or ModelComponents()).provided()

    @property
    def version(self) -> str:
        return f"sd-scripts/{self.commit}"

    @property
    def _environment(self) -> dict[str, str]:
        if self.binding is not None:
            return self.binding.environment
        return {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": self.gpu_uuid,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }

    @property
    def _uses_gen_img(self) -> bool:
        return self.model_family is ModelFamily.SD1 or (
            self.model_family is ModelFamily.SDXL and self.v_parameterization
        )

    def _component(self, role: ComponentRole) -> list[str]:
        path = self.components.get(role)
        return [f"--{role.value}", str(path)] if path is not None else []

    def _unet_family_base(self, base_model: Path, output_directory: Path) -> list[str]:
        script = "gen_img.py" if self._uses_gen_img else self.spec.sampling_script
        arguments = [
            str(self.python_executable),
            str(self.sd_scripts_root / script),
            "--ckpt",
            str(base_model),
            "--outdir",
            str(output_directory),
        ]
        if self._uses_gen_img and self.model_family is ModelFamily.SDXL:
            arguments.append("--sdxl")
        if self.model_family is ModelFamily.SD1:
            arguments.extend(("--clip_skip", "2"))
        if self.v_parameterization:
            arguments.append("--v_parameterization")
            if self.zero_terminal_snr:
                arguments.append("--zero_terminal_snr")
        return arguments

    def _precision_flag(self) -> list[str]:
        if self.precision == "bf16":
            return ["--bf16"]
        if self.precision == "fp16":
            return ["--fp16"]
        return []

    def build_arguments(self, request: SampleRequest, output_directory: Path) -> list[str]:
        if self.model_family in {ModelFamily.SD1, ModelFamily.SDXL}:
            prompt_expression = request.prompt
            if request.negative_prompt:
                prompt_expression = f"{prompt_expression} --n {request.negative_prompt}"
            arguments = self._unet_family_base(request.base_model_path, output_directory)
            arguments += [
                "--prompt",
                prompt_expression,
                "--W",
                str(request.width),
                "--H",
                str(request.height),
                "--steps",
                str(request.steps),
                "--sampler",
                request.sampler,
                "--scale",
                str(request.cfg_scale),
                "--seed",
                str(request.seed),
                "--images_per_prompt",
                "1",
                "--batch_size",
                "1",
                "--sdpa",
                "--network_module",
                self.spec.network_module,
                "--network_weights",
                str(request.checkpoint_path),
                "--network_mul",
                str(request.weight),
            ]
            return arguments + self._precision_flag()
        return self._flow_arguments(request, output_directory)

    def _flow_arguments(self, request: SampleRequest, output_directory: Path) -> list[str]:
        script = str(self.sd_scripts_root / self.spec.sampling_script)
        lora = f"{request.checkpoint_path};{request.weight}"
        dtype = "bfloat16" if self.precision == "bf16" else "float16"
        python = str(self.python_executable)
        if self.model_family in {ModelFamily.FLUX, ModelFamily.CHROMA}:
            arguments = [python, script, "--ckpt_path", str(request.base_model_path)]
            if self.model_family is ModelFamily.CHROMA:
                arguments += ["--model_type", "chroma", "--apply_t5_attn_mask"]
                arguments += ["--guidance", "0.0", "--cfg_scale", str(request.cfg_scale)]
                if request.negative_prompt:
                    arguments += ["--negative_prompt", request.negative_prompt]
            else:
                arguments += self._component(ComponentRole.CLIP_L)
                arguments += ["--guidance", "3.5"]
            arguments += self._component(ComponentRole.T5XXL) + self._component(ComponentRole.AE)
            return [
                *arguments,
                "--prompt",
                request.prompt,
                "--output_dir",
                str(output_directory),
                "--seed",
                str(request.seed),
                "--steps",
                str(request.steps),
                "--width",
                str(request.width),
                "--height",
                str(request.height),
                "--dtype",
                dtype,
                "--lora_weights",
                lora,
            ]
        if self.model_family is ModelFamily.SD3:
            arguments = [python, script, "--ckpt_path", str(request.base_model_path)]
            for role in (ComponentRole.CLIP_L, ComponentRole.CLIP_G, ComponentRole.T5XXL):
                arguments += self._component(role)
            arguments += ["--prompt", request.prompt]
            if request.negative_prompt:
                arguments += ["--negative_prompt", request.negative_prompt]
            return [
                *arguments,
                "--cfg_scale",
                str(request.cfg_scale),
                "--output_dir",
                str(output_directory),
                "--seed",
                str(request.seed),
                "--steps",
                str(request.steps),
                "--width",
                str(request.width),
                "--height",
                str(request.height),
                "--lora_weights",
                lora,
                *self._precision_flag(),
            ]
        if self.model_family is ModelFamily.LUMINA:
            arguments = [
                python,
                script,
                "--pretrained_model_name_or_path",
                str(request.base_model_path),
            ]
            if (gemma := self.components.get(ComponentRole.GEMMA2)) is not None:
                arguments += ["--gemma2_path", str(gemma)]
            if (ae := self.components.get(ComponentRole.AE)) is not None:
                arguments += ["--ae_path", str(ae)]
            arguments += ["--prompt", request.prompt]
            if request.negative_prompt:
                arguments += ["--negative_prompt", request.negative_prompt]
            return [
                *arguments,
                "--output_dir",
                str(output_directory),
                "--seed",
                str(request.seed),
                "--steps",
                str(request.steps),
                "--guidance_scale",
                str(request.cfg_scale),
                "--image_width",
                str(request.width),
                "--image_height",
                str(request.height),
                "--dtype",
                "bf16" if self.precision == "bf16" else "fp16",
                "--system_prompt",
                _LUMINA_SYSTEM_PROMPT,
                "--discrete_flow_shift",
                "6.0",
                "--lora_weights",
                lora,
            ]
        # Anima
        arguments = [python, script, "--dit", str(request.base_model_path)]
        if (vae := self.components.get(ComponentRole.VAE)) is not None:
            arguments += ["--vae", str(vae)]
        if (qwen3 := self.components.get(ComponentRole.QWEN3)) is not None:
            arguments += ["--text_encoder", str(qwen3)]
        arguments += ["--prompt", request.prompt]
        if request.negative_prompt:
            arguments += ["--negative_prompt", request.negative_prompt]
        return [
            *arguments,
            "--image_size",
            str(request.height),
            str(request.width),
            "--infer_steps",
            str(request.steps),
            "--guidance_scale",
            str(request.cfg_scale),
            "--save_path",
            str(output_directory),
            "--seed",
            str(request.seed),
            "--lora_weight",
            str(request.checkpoint_path),
            "--lora_multiplier",
            str(request.weight),
            "--qwen_image_vae_2d",
            "--vae_chunk_size",
            "64",
            "--vae_disable_cache",
        ]

    def _run(
        self, arguments: list[str], log_root: Path, *, timeout_seconds: int
    ) -> ManagedProcessResult:
        return self.process_manager.run(
            arguments,
            cwd=self.sd_scripts_root,
            environment=self._environment,
            stdout_path=log_root / "stdout.log",
            stderr_path=log_root / "stderr.log",
            cancellation=self.cancellation,
            timeout_seconds=timeout_seconds,
            on_line=lambda _channel, _line: None,
        )

    @staticmethod
    def _failure(
        process_result: ManagedProcessResult,
        request: SampleRequest,
        root: Path,
        arguments: list[str],
    ) -> SampleResult:
        error = (
            "sd-scripts sampling was cancelled"
            if process_result.cancelled
            else "sd-scripts sampling timed out"
            if process_result.timed_out
            else f"sd-scripts sampler exited with {process_result.return_code}"
        )
        metadata_path = root / "failure.json"
        write_json_atomic(metadata_path, {"error": error, "arguments": arguments})
        return SampleResult(
            request=request,
            image_path=root / "missing.png",
            metadata_path=metadata_path,
            success=False,
            error=error,
        )

    def _success(
        self, request: SampleRequest, image_path: Path, arguments: list[str]
    ) -> SampleResult:
        metadata_path = image_path.with_suffix(".json")
        write_json_atomic(
            metadata_path,
            {
                **request.model_dump(mode="json"),
                "backend": self.version,
                "model_family": self.model_family.value,
                "gpu_uuid": self.gpu_uuid,
                "physical_index": (
                    self.binding.physical_index if self.binding is not None else None
                ),
                "logical_index": 0,
                "arguments": arguments,
                "image_filename": image_path.name,
            },
        )
        return SampleResult(
            request=request,
            image_path=image_path,
            metadata_path=metadata_path,
            success=True,
        )

    def sample(self, request: SampleRequest, output_directory: Path) -> SampleResult:
        request_root = _request_directory(output_directory, request)
        request_root.mkdir(parents=True, exist_ok=True)
        arguments = self.build_arguments(request, request_root)
        process_result = self._run(arguments, request_root, timeout_seconds=self.timeout_seconds)
        images = sorted(request_root.rglob("*.png"), key=lambda path: path.stat().st_mtime_ns)
        if process_result.return_code != 0 or process_result.cancelled or process_result.timed_out:
            return self._failure(process_result, request, request_root, arguments)
        if not images:
            raise RuntimeError("sd-scripts sampling succeeded but produced no PNG")
        return self._success(request, images[-1], arguments)

    # Batched sampling -----------------------------------------------------------------

    def prompt_line(self, request: SampleRequest) -> str:
        parts = [request.prompt]
        if request.negative_prompt:
            parts.append(f"--n {request.negative_prompt}")
        parts += [
            f"--w {request.width}",
            f"--h {request.height}",
            f"--s {request.steps}",
            f"--l {request.cfg_scale}",
            f"--d {request.seed}",
            f"--am {request.weight}",
        ]
        return " ".join(parts)

    def batch_arguments(
        self, requests: Sequence[SampleRequest], prompt_file: Path, output_directory: Path
    ) -> list[str]:
        first = requests[0]
        arguments = self._unet_family_base(first.base_model_path, output_directory)
        return [
            *arguments,
            "--from_file",
            str(prompt_file),
            "--sequential_file_name",
            "--sampler",
            first.sampler,
            "--images_per_prompt",
            "1",
            "--batch_size",
            "1",
            "--sdpa",
            "--network_module",
            self.spec.network_module,
            "--network_weights",
            str(first.checkpoint_path),
            "--network_mul",
            "1.0",
            *self._precision_flag(),
        ]

    def _batchable(self, request: SampleRequest) -> bool:
        return (
            self.spec.batched_sampling
            and _batchable_text(request.prompt)
            and _batchable_text(request.negative_prompt)
        )

    def sample_many(
        self,
        requests: Sequence[SampleRequest],
        output_directory: Path,
        on_result: Callable[[SampleResult], None] | None = None,
    ) -> list[SampleResult]:
        """Sample in request order, loading the model once per checkpoint when possible."""

        results: list[SampleResult] = []

        def emit(result: SampleResult) -> None:
            results.append(result)
            if on_result is not None:
                on_result(result)

        index = 0
        while index < len(requests):
            request = requests[index]
            if not self._batchable(request):
                emit(self.sample(request, output_directory))
                index += 1
                continue
            group = [request]
            index += 1
            while (
                index < len(requests)
                and requests[index].checkpoint_path == request.checkpoint_path
                and requests[index].base_model_path == request.base_model_path
                and requests[index].sampler == request.sampler
                and self._batchable(requests[index])
            ):
                group.append(requests[index])
                index += 1
            if len(group) == 1:
                emit(self.sample(request, output_directory))
                continue
            for result in self._sample_group(group, output_directory):
                emit(result)
        return results

    def _sample_group(
        self, group: Sequence[SampleRequest], output_directory: Path
    ) -> list[SampleResult]:
        batch_root = output_directory / _safe_component(f"{group[0].checkpoint_id}-batch")
        batch_root.mkdir(parents=True, exist_ok=True)
        for stale in batch_root.glob("im_*.png"):
            stale.unlink()
        prompt_file = batch_root / "prompts.txt"
        prompt_file.write_text(
            "\n".join(self.prompt_line(item) for item in group) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        arguments = self.batch_arguments(group, prompt_file, batch_root)
        timeout = self.timeout_seconds + 90 * len(group)
        process_result = self._run(arguments, batch_root, timeout_seconds=timeout)
        failed = (
            process_result.return_code != 0 or process_result.cancelled or process_result.timed_out
        )
        images = sorted(batch_root.glob("im_*.png"))
        results: list[SampleResult] = []
        for position, request in enumerate(group):
            request_root = _request_directory(output_directory, request)
            request_root.mkdir(parents=True, exist_ok=True)
            if failed or position >= len(images) or len(images) != len(group):
                if not failed and len(images) != len(group):
                    raise RuntimeError(
                        f"sd-scripts batch sampling produced {len(images)} PNG files for "
                        f"{len(group)} prompts"
                    )
                results.append(self._failure(process_result, request, request_root, arguments))
                continue
            source = images[position]
            recorded_seed = _png_seed(source)
            if recorded_seed is not None and recorded_seed != request.seed:
                raise RuntimeError(
                    f"Batched sample {source.name} recorded seed {recorded_seed}, "
                    f"expected {request.seed}"
                )
            target = request_root / source.name
            source.replace(target)
            results.append(self._success(request, target, arguments))
        return results


def _png_seed(path: Path) -> int | None:
    try:
        with Image.open(path) as image:
            text = getattr(image, "text", {})
            value = text.get("seed") if isinstance(text, dict) else None
    except OSError:
        return None
    if value is None:
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        return None
