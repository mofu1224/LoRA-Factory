# Third-party notices

LoRA Factory itself is distributed under the MIT License in `LICENSE`. Third-party
components remain under their own terms. Exact Factory versions are resolved in `uv.lock`;
exact managed-runtime versions are recorded in `runtime-lock.txt` and
`backend-manifest.json`.

LoRA Factory is distributed as source code only. This repository does not contain or
redistribute any third-party binary. `LoRA-Factory.cmd` downloads every component below
on the user's PC from its official distribution point (uv and Python builds from GitHub,
Python packages from PyPI) into the cloned folder. Each component keeps the license and
notice files supplied by its own distribution, for example under
`.venv/Lib/site-packages/<package>.dist-info/`. This summary does not replace those files
or the upstream license terms.

## Factory environment installed by the launcher

### uv

- Source: <https://github.com/astral-sh/uv>
- Pinned version: `0.13.1` (size and SHA-256 in `scripts/launch.ps1` and `src/lora_factory/runtime/toolchain.py`)
- License: MIT or Apache-2.0

### CPython

- Source and license: <https://docs.python.org/3.12/license.html>
- Version: the latest Python 3.12 build that uv provides
- License: Python Software Foundation License Version 2 and incorporated notices

### Qt for Python / PySide6 / Shiboken6

- Source and licensing overview: <https://doc.qt.io/qtforpython-6/>
- Resolved version: PySide6/Shiboken6 `6.11.1` (recorded in `uv.lock`)
- Available licenses: LGPL-3.0-only, GPL-2.0-only, GPL-3.0-only, or applicable Qt commercial terms

The official PySide6 wheels are installed unmodified from PyPI. The GUI uses only QtCore,
QtGui, QtNetwork, and QtWidgets.

### Python packages

The launcher installs the following direct packages and the transitive packages selected
by the lockfile:

- Alembic, Mako, SQLAlchemy, greenlet, Pydantic, annotated-types, pydantic-core,
  typing-inspection, PyYAML, Rich, markdown-it-py, mdurl, tomlkit, Typer, annotated-doc,
  and colorama: MIT-family licenses as declared by each distribution.
- ImageHash and Pygments: BSD-2-Clause family licenses.
- psutil and MarkupSafe: BSD-3-Clause family licenses.
- Pillow: MIT-CMU.
- safetensors: Apache-2.0.
- shellingham: ISC.
- structlog: MIT or Apache-2.0.
- typing-extensions: PSF-2.0.
- NumPy, SciPy, and PyWavelets: their primary BSD/MIT-family licenses plus notices for
  bundled components such as OpenBLAS, LAPACK, and applicable compiler runtimes.

Scientific wheels can carry additional component-specific terms; the installed
distribution's own files are authoritative.

## Separately installed managed backend

The managed backend is separate from the Factory environment. It is installed into a
versioned directory under the application folder (`runtime/`) from the hash-verified manifest and
lock. A prebuilt managed runtime must not be redistributed without separately collecting
and satisfying the licenses of every package in `runtime-lock.txt`.

### kohya-ss/sd-scripts

- Source: <https://github.com/kohya-ss/sd-scripts>
- Pinned release: `v0.11.1`
- Pinned commit: `6721028c79ee85a78b3a06dfd8954dae310a1cce`
- License: Apache License 2.0

The installer obtains the unmodified pinned source and installs it editable with dependency
resolution disabled. Dependencies come only from the exact-version runtime lock.

### WD EVA02 Large Tagger v3

- Source: <https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3>
- Pinned release/revision: `v1.0` / `c5303bb7139430db980e4c680a778fe79d72b541`
- License: Apache License 2.0

Model files are downloaded separately and verified against the manifest. They are not
part of this repository.

### OpenAI CLIP ViT-L/14 image embedding model

- Source: <https://huggingface.co/openai/clip-vit-large-patch14>
- Pinned revision: `32bd64288804d66eefd0ccbe215aa642df71cc41`
- License: MIT

The vision config and projection weights are installed separately, verified by SHA-256,
and executed only in the isolated managed CUDA runtime. The `clip_embed.py` launcher in
this repository runs in that managed process; the approximately 1.71 GB model file is not
part of this repository.

### PyTorch and torchvision

- Source: <https://pytorch.org/>
- Managed profile: PyTorch 2.13.0 and torchvision 0.28.0, official CUDA 13.0 wheels
- License: BSD-3-Clause

### ONNX Runtime

- Source: <https://onnxruntime.ai/>
- Managed profile: onnxruntime-gpu 1.28.0
- License: MIT

### NVIDIA CUDA runtime

CUDA runtime components remain subject to the NVIDIA CUDA Toolkit End User License
Agreement and redistributable component terms. The managed runtime uses officially
published binary wheels; LoRA Factory does not include the system CUDA Toolkit.

The managed lock also contains `pytorch-optimizer`, whose package metadata is Apache-2.0
but whose documentation identifies component-level non-commercial terms for some
algorithms. The default Factory profiles use `AdamW` or `AdamW8bit`; do not publish a
prebuilt managed runtime or advertise unrestricted commercial use without reviewing every
package and component in the lock and exporting their exact notices.

## User-selected base models

SDXL and Illustrious-derived checkpoints have model-specific licenses. LoRA Factory records
the selected file hash but does not infer or grant a license from its architecture. Users
must review the checkpoint's actual license and usage terms, as well as rights to the
training images and any generated outputs. The pinned CLIP model card also documents
research-oriented intended use and deployment limitations; the model's source license
does not remove those usage warnings.
