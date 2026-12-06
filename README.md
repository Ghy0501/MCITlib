<div align="center">

<h1>MCITlib: Multimodal Continual Instruction Tuning Library & Benchmark</h1>

[![arXiv](https://img.shields.io/badge/arXiv-2508.07307-b31b1b.svg)](https://arxiv.org/abs/2508.07307)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](envs/image-common.txt)

</div>

<p align="center">
  <img src="resources/MCITlib.png" alt="MCITlib Framework" width="90%">
</p>

**MCITlib** is a unified library for **Multimodal Continual Instruction Tuning (MCIT)**. It provides a single configuration schema, CLI workflow, pre-flight environment checker, and continual evaluation suite (`MFT`, `MFN`, `MAA`, `BWT`) across 17 continual learning methods, 4 multimodal backbones, and 4 benchmarks.

---

## Highlights

- **Unified Configuration & CLI**: Run `mcitlib doctor`, `mcitlib train`, `mcitlib eval`, and `mcitlib metrics` consistently across methods, backbones, and benchmarks.
- **Hardware-Agnostic Multi-GPU Scaling**: Pass any GPU IDs via `--gpus` (e.g., `--gpus 0`, `--gpus 0,1`, `--gpus 4,5,6,7`, or 8 GPUs). MCITlib automatically rescales per-device batch size, gradient accumulation steps, and evaluation chunks while preserving the exact effective global batch size.
- **Unified Full-Data Training Defaults**: Every training run defaults to full benchmark annotations with paper-aligned per-task epochs (e.g., `1/3/1/2/1` on MLLM-DCL and `3/1/1/3` on MLLM-ACL), a unified `2e-4` learning rate, and an explicit `--mm_projector_lr 2e-5` across all 17 methods and 4 backbones (preserving PCLR's `5e-5` post-compression integration LR).
- **Pre-Flight Verification (`mcitlib doctor`)**: Validates Python dependencies, tokenizer/runtime imports, GPU capability, input files, intermediate dataflow, and writable output paths before launching training.
- **Deterministic Offline Reproducibility**: All command plans are inspectable via `--dry-run`, with step-level logging and idempotent `--resume` markers.

---

## Supported Matrix

Use `mcitlib list` to print the live compatibility table from the CLI.

### Backbones & Benchmarks

| Backbone | Identifier | Supported Benchmarks | Notes |
| --- | --- | --- | --- |
| LLaVA-1.5-7B | `llava` | `ucit`, `mllm_dcl`, `mllm_acl`, `general` | Default image backbone |
| InternVL-Chat-ViT-6B-Vicuna-7B | `internvl` | `ucit`, `mllm_dcl`, `mllm_acl`, `general` | LLaVA-format InternVL; see [InternVL guide](docs/internvl.md) |
| Video-LLaVA-7B | `videollava` | `cl_vista`, `general_video` | Dedicated video worker; see [Video runtime](docs/video-runtime.md) |
| VideoLLaMA2-7B | `videollama2` | `cl_vista`, `general_video` | Dedicated video worker; see [Video runtime](docs/video-runtime.md) |

- **Benchmarks**:
  - `ucit` (`UCIT`, 6 tasks): `ImageNet-R`, `ArxivQA`, `VizWiz`, `IconQA`, `CLEVR-Math`, `Flickr30k`
  - `mllm_dcl` (`MLLM-DCL`, 5 tasks): `RS`, `Med`, `AD`, `Sci`, `Fin`
  - `mllm_acl` (`MLLM-ACL`, 4 tasks): `OCR`, `Math`, `VP`, `APP`
  - `cl_vista` (`CL-VISTA`, 8 tasks): `counting`, `space`, `traffic`, `movie`, `gui`, `science`, `sports`, `star`
  - `general`: `POPE`, `MME`, `MMBench`, `SEED-Bench`
  - `general_video`: `MVBench`, `NExT-QA`, `LongVideoBench`, `MMBench-Video`, `MMVU`

### Continual Learning Methods (17)

| Method | CLI ID (`--method`) | Image Env Profile | `llava` Coverage | `internvl` Coverage | `cl_vista` Video |
| --- | --- | --- | --- | --- | --- |
| LoRA-FT | `lora_ft` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| Replay | `replay` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| MoELoRA | `moelora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| MR-LoRA | `mrlora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| OLoRA | `olora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| CL-MoE | `clmoe` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| DISCO | `disco` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| HiDe | `hide` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| SMoLoRA | `smolora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| PCLR | `pclr` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| SAME | `same` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| SiGMA | `sigma` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| DGG | `dgg` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| Octopus | `octopus` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| SEFE (RegLoRA) | `sefe` | `envs/llava-t437.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| KeepLoRA | `keeplora` | `envs/llava-t437.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| ModalPrompt | `modalprompt` | `envs/llava-modalprompt-ds126.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |

---

## Installation

Clone from source with Python 3.10 on Linux (`x86_64`) with NVIDIA GPUs (Compute Capability >= 8.0 recommended for `flash-attn` v2):

```bash
git clone --branch v4 https://github.com/Ghy0501/MCITlib.git
cd MCITlib
```

### Image Backbones (`llava`, `internvl`)

Shared dependencies live in [`envs/image-common.txt`](envs/image-common.txt); keep each runtime profile in its own isolated virtual environment or Conda environment:

| Methods | Requirements File | Key Pin Difference |
| --- | --- | --- |
| Standard 14 methods (`lora_ft`, `replay`, `dgg`, ...) | [`envs/llava.txt`](envs/llava.txt) | `transformers==4.31.0`, `deepspeed==0.9.5` |
| `sefe`, `keeplora` | [`envs/llava-t437.txt`](envs/llava-t437.txt) | `transformers==4.37.2`, `deepspeed==0.9.5` |
| `modalprompt` | [`envs/llava-modalprompt-ds126.txt`](envs/llava-modalprompt-ds126.txt) | `transformers==4.31.0`, `deepspeed==0.12.6` |

1. Install **PyTorch `2.0.1` + torchvision `0.15.2`** matching your system CUDA toolkit (see [PyTorch Previous Versions](https://pytorch.org/get-started/previous-versions/), e.g. CUDA 11.8):

   ```bash
   conda create -y -n mcitlib python=3.10
   conda activate mcitlib
   python -m pip install 'setuptools>=68,<81' wheel packaging ninja psutil 'numpy==1.23.5'
   python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
   ```

2. Install the method profile, `flash-attn`, and MCITlib in editable mode:

   ```bash
   python -m pip install --no-build-isolation -r envs/llava.txt
   MAX_JOBS=4 python -m pip install --no-build-isolation flash-attn==2.6.3
   python -m pip install --no-deps -e .
   mcitlib list
   ```

> **Note on precision**: All default image LoRA configurations run in `bf16` (`--bf16 True`) and do not rely on 8-bit `bitsandbytes` quantization, keeping training compatible across Ampere, Ada, and Hopper GPUs. For **video backbones (`cl_vista`)**, install the dedicated worker environments documented in [`docs/video-runtime.md`](docs/video-runtime.md).

---

## Quick Start

### 1. Configure Paths

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Set `model_root`, `data_root`, and `ckpt_root` in `configs/paths.yaml` (or override via `MCITLIB_MODEL_ROOT`, `MCITLIB_DATA_ROOT`, `MCITLIB_CKPT_ROOT`, and `MCITLIB_RESULTS_ROOT`). Logs and resume markers default to `logs/<benchmark>/<backbone>/<method>/`.

### 2. Download Models & Prepare Data

Use [`tools/public_models.py`](tools/public_models.py) to inspect or download pinned public checkpoints per backbone:

```bash
# Inspect exact Hugging Face URLs and target layout without downloading
python tools/public_models.py llava --root /path/to/models

# Download into model_root (use a control/download env with huggingface_hub)
python tools/public_models.py llava --root /path/to/models --download
```

Available groups: `llava`, `internvl`, `videollava`, `videollama2`, `judge`. See [`docs/benchmark-inputs.md`](docs/benchmark-inputs.md) for benchmark dataset preparation (`UCIT`, `MLLM-DCL`, `MLLM-ACL`, `CL-VISTA`).

### 3. Pre-Flight Check, Train, Evaluate & Metrics

Always run `mcitlib doctor` first on the target machine and GPUs, then run training/evaluation with `--gpus` matching your available devices:

```bash
# 1. Pre-flight check (example: single GPU 0, or multi-GPU 0,1)
mcitlib doctor --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0

# 2. Preview planned commands (zero execution)
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1 --dry-run

# 3. Full continual training & evaluation (resumable; global batch size 64 is preserved across GPU counts)
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1 --resume
#    Optional: on high-memory GPUs, disable gradient checkpointing and tune per-GPU batch size (global batch size = 64)
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1,2,3 --per-device-batch-size 8 --no-gradient-checkpointing --resume

# 4. Compute continual-learning metrics (MFT, MFN, MAA, BWT)
mcitlib metrics --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml
```

Running another backbone or single-task evaluation:

```bash
# InternVL on arbitrary GPU IDs
mcitlib doctor --backbone internvl --method lora_ft --benchmark ucit --paths configs/paths.yaml --validation-fixes --gpus 2,3
mcitlib train --backbone internvl --method lora_ft --benchmark ucit --paths configs/paths.yaml --validation-fixes --gpus 2,3 --resume

# Evaluation only after a specific task
mcitlib eval --backbone llava --method lora_ft --benchmark ucit --after-task 1 --paths configs/paths.yaml --validation-fixes --gpus 0

# General-benchmark evaluation (optionally selecting ucit, mllm_dcl, or mllm_acl source config)
mcitlib eval --backbone internvl --method lora_ft --benchmark general --source-benchmark mllm_acl --paths configs/paths.yaml --gpus 0,1
```

> **Tip**: Pass `--validation-fixes` consistently across `doctor`, `train`, and `eval` for complete multi-task continuation and MR-LoRA evaluation plans. For a fast sanity check on synthetic/public inputs before benchmark runs, see [`docs/public-start.md`](docs/public-start.md) and [`docs/first-score-images.md`](docs/first-score-images.md).

---

## Repository Structure

```text
mcitlib/      Core Python package, CLI, runner, doctor, metrics, and backbone/method plugins
configs/      Method YAMLs, benchmark specs, DeepSpeed configs, and path templates
envs/         Modular pinned requirement files (image-common.txt + runtime profiles)
third_party/  Vendored LLaVA and PEFT sources with SHA-256 provenance manifests
tools/        Model download helper, config utilities, and integrity checks
docs/         User guides, method notes, and maintainer contracts
tests/        Unit, core, and integration tests
```

---

## Documentation

Browse the full documentation index in [`DOCUMENTATION.md`](DOCUMENTATION.md), including:
- [Public Quick Start](docs/public-start.md) & [First Image Score](docs/first-score-images.md)
- [Benchmark Data & Layout](docs/benchmark-inputs.md)
- [CL-VISTA Video Runtime](docs/video-runtime.md) & [InternVL Guide](docs/internvl.md)
- Method contracts: [PCLR](docs/pclr.md), [SAME & SiGMA](docs/same_sigma_provenance.md), [Octopus](docs/octopus.md), [DGG](docs/dgg.md), [OLoRA / DISCO / HiDe](docs/llava_implementation.md)
- [Troubleshooting](docs/troubleshooting.md)

---

## Development Checks

Run CPU-only orchestration, lint, SPDX, and third-party provenance checks:

```bash
python -m pip install -e '.[dev]'
ruff check mcitlib tools tests
python tools/add_spdx.py --check
python tools/check_third_party.py
python -m pytest -q tests/core tests/unit/test_config_templates.py   tests/unit/test_registry_and_cli.py tests/unit/test_runner_execution.py   tests/unit/test_metrics.py tests/unit/test_gpus_and_parallel.py
```

See [`docs/ci.md`](docs/ci.md) for the full CI matrix.

---

## Citation & License

MCITlib accompanies [**Multimodal Continual Instruction Tuning Library and Benchmark**](https://arxiv.org/abs/2508.07307) (`arXiv:2508.07307`) and is released under the [Apache-2.0 License](LICENSE).
