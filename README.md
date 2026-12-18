<div align="center">

<h1>MCITlib: Multimodal Continual Instruction Tuning Library & Benchmark</h1>

[![Project Page](https://img.shields.io/badge/Project%20Page-MCITlib-1B365D.svg)](https://ghy0501.github.io/MCITlib/)
[![Docs](https://img.shields.io/badge/Docs-Online%20Portal-2E7D57.svg)](https://ghy0501.github.io/MCITlib/guide/)
[![arXiv](https://img.shields.io/badge/arXiv-2508.07307-b31b1b.svg)](https://arxiv.org/abs/2508.07307)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](pyproject.toml)
[![Runtime Profiles](https://img.shields.io/badge/Runtimes-6%20Pinned%20Profiles-EE4C2C.svg)](envs/)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-MLLM--CL-FFD21E.svg?logo=huggingface&logoColor=000)](https://huggingface.co/MLLM-CL)
[![ModelScope](https://img.shields.io/badge/ModelScope-MLLM--CL-624aff.svg)](https://www.modelscope.cn/organization/MLLM-CL)
[![WeChat@机器之心](https://img.shields.io/badge/-WeChat@机器之心-000000?logo=wechat&logoColor=07C160)](https://mp.weixin.qq.com/s/FBZw95e_0WibVbV075OyCA)
[![WeChat@PaperWeekly](https://img.shields.io/badge/-WeChat@PaperWeekly-000000?logo=wechat&logoColor=07C160)](https://mp.weixin.qq.com/s/8xK7exmEAyDfBzFvvxugig)
[![知乎](https://img.shields.io/badge/-知乎-000000?logo=zhihu&logoColor=0084FF)](https://zhuanlan.zhihu.com/p/1947312085248746812)

</div>

<p align="center">
  <img src="resources/MCITlib.png" alt="MCITlib logo" width="90%">
</p>

**MCITlib v4** (`4.0.0`) is a unified library for **Multimodal Continual Instruction Tuning (MCIT)**. Expanding on the initial paper, v4 supports **17 methods** on **4 multimodal backbones**, with **4 continual learning benchmarks** and **2 general evaluation suites**. Use the CLI to plan training, evaluate checkpoints, and compute `MFT`, `MFN`, `MAA`, and `BWT` from a lower-triangular accuracy matrix.

[Project Page](https://ghy0501.github.io/MCITlib/) · [Online Docs](https://ghy0501.github.io/MCITlib/guide/) · [Paper](https://arxiv.org/abs/2508.07307) · [CPU Quick Start](#cpu-quick-start-no-gpu-required) · [First Image Score](docs/first-score-images.md) · [First Video Score](docs/first-score-video.md) · [Benchmark Data](docs/benchmark-inputs.md)

---

## Highlights

- **Continual evaluation.** `mcitlib metrics` can scan complete CoIN `Result.text` matrices for `ucit` and `mllm_dcl`. For `mllm_acl`, collect the 10 same-scale scores in task order `OCR, Math, VP, APP` (combining CoIN `Result.text`, the Math score CSV, and the externally scored APP submission TSV) into four rows of lengths `1, 2, 3, 4` and run `mcitlib metrics --benchmark mllm_acl --run-dir matrix.json` ([MLLM-ACL score matrices](docs/configuration.md#mllm-acl-score-matrices)). For `cl_vista`, assemble the 36 normalized native judge scores and pass `--run-dir matrix.json` ([CL-VISTA metrics instructions](docs/video-runtime.md#compute-cl-vista-continual-metrics)).
- **Multi-GPU training.** Select devices with `--gpus`. The GPU count must divide the effective global batch size. The planner adjusts the per-device batch size and gradient accumulation to preserve that batch.
- **Full-data training defaults.** The main learning rate is `2e-4`. Trainable projector parameters use `--mm_projector_lr 2e-5`. On image backbones, SAME and Octopus freeze the projector during adapter training. PCLR freezes the base projector weights and trains low-rank updates on its linear layers. PCLR's post-compression integration uses a main learning rate of `5e-5`. The usual image task schedules are `1/3/1/2/1` on MLLM-DCL and `3/1/1/3` on MLLM-ACL. Inspect the method's plan for stage-specific epochs.
- **Pre-flight checks.** The image `doctor` checks the selected environment, GPUs, input files, and planned data dependencies. The video `doctor` checks worker imports, loads the local tokenizer and processor, and decodes a clip.
- **Plan inspection and resume.** `train --dry-run` and `eval --dry-run` print the planned commands. `--resume` reuses completed steps recorded in the run directory.

---

## Supported Matrix

`mcitlib list` prints the method-by-backbone table for the continual benchmarks and identifies the two evaluation-only suites.

### Backbones & Benchmarks

| Backbone | CLI identifier | Continual benchmarks | General evaluation suite |
| --- | --- | --- | --- |
| LLaVA-1.5-7B (default) | `llava` | `ucit`, `mllm_dcl`, `mllm_acl` | `general` |
| [InternVL-Chat-ViT-6B-Vicuna-7B](docs/internvl.md) | `internvl` | `ucit`, `mllm_dcl`, `mllm_acl` | `general` |
| Video-LLaVA-7B | `videollava` | `cl_vista` | [general_video](docs/video-runtime.md#general-video-evaluation) |
| VideoLLaMA2-7B | `videollama2` | `cl_vista` | [general_video](docs/video-runtime.md#general-video-evaluation) |

**Continual learning benchmarks**

  - `ucit` (`UCIT`, 6 tasks): `ImageNet-R`, `ArxivQA`, `VizWiz`, `IconQA`, `CLEVR-Math`, `Flickr30k`
  - `mllm_dcl` (`MLLM-DCL`, 5 tasks): `RS`, `Med`, `AD`, `Sci`, `Fin`
  - `mllm_acl` (`MLLM-ACL`, 4 tasks): `OCR`, `Math`, `VP`, `APP`
  - `cl_vista` (`CL-VISTA`, 8 tasks): `counting`, `space`, `traffic`, `movie`, `gui`, `science`, `sports`, `star`

**General evaluation suites**

  - `general`: `POPE`, `MME`, `MMBench`, `SEED-Bench`
  - `general_video`: `MVBench`, `NExT-QA`, `LongVideoBench`, `MMBench-Video`, `MMVU`

### Continual Learning Methods (17)

| Method | CLI ID (`--method`) | Image Env Profile | `llava` Coverage | `internvl` Coverage | `cl_vista` Video |
| --- | --- | --- | --- | --- | --- |
| LoRA-FT | `lora_ft` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| Replay | `replay` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| MoELoRA | `moelora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl` | `ucit`, `mllm_dcl`, `mllm_acl` | Yes |
| MR-LoRA\* | `mrlora` | `envs/llava.txt` | `ucit`, `mllm_dcl`, `mllm_acl`\* | `ucit`, `mllm_dcl`, `mllm_acl`\* | Yes\* |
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

\* **MR-LoRA evaluation scope:** On `mllm_acl`, MCITlib supports expert training, router training, and routed evaluation on the `general` image suite from those checkpoints; an in-domain 4-task routed score matrix is not implemented ([image evaluation protocol](docs/configuration.md#mr-lora-routed-image-evaluation)). On `ucit`, `mllm_dcl`, and `cl_vista`, routed evaluation draws from the full trained expert pool (early stages can select later-stage experts), so report those routed numbers as **retrospective routing** ([video protocol](docs/video-runtime.md#compute-cl-vista-continual-metrics)).

---

## Installation

Clone from source with Python 3.10 on Linux (`x86_64`) with NVIDIA GPUs (Compute Capability >= 8.0 recommended for `flash-attn` v2):

```bash
git clone --branch v4 https://github.com/Ghy0501/MCITlib.git
cd MCITlib
```

### CPU Quick Start (No GPU Required)

Verify the checkout, inspect the full compatibility matrix, and preview an execution plan on CPU (installs only `PyYAML`):

```bash
python3.10 -m venv .venv-control
source .venv-control/bin/activate
python -m pip install -e .
mcitlib list
mcitlib config validate --json
mcitlib train --method lora_ft --benchmark mllm_dcl --task 1 --dry-run
```

See the [public quick start](docs/public-start.md#1-verify-the-checkout-cpu-only) for the full CPU verification workflow before installing a GPU runtime below.

### Image Backbones (`llava`, `internvl`)

Shared dependencies live in [`envs/image-common.txt`](envs/image-common.txt); keep each runtime profile in its own isolated virtual environment or Conda environment:

| Methods | Requirements File | Key Pin Difference |
| --- | --- | --- |
| Standard 14 methods (`lora_ft`, `replay`, `dgg`, ...) | [`envs/llava.txt`](envs/llava.txt) | `transformers==4.31.0`, `deepspeed==0.9.5` |
| `sefe`, `keeplora` | [`envs/llava-t437.txt`](envs/llava-t437.txt) | `transformers==4.37.2`, `deepspeed==0.9.5` |
| `modalprompt` | [`envs/llava-modalprompt-ds126.txt`](envs/llava-modalprompt-ds126.txt) | `transformers==4.31.0`, `deepspeed==0.12.6` |

1. Install **PyTorch `2.0.1` + torchvision `0.15.2`** matching your system CUDA toolkit (see [PyTorch Previous Versions](https://pytorch.org/get-started/previous-versions/), e.g. CUDA 11.8):

   ```bash
   # Choose llava, llava-t437, or llava-modalprompt-ds126 from the table above.
   PROFILE=llava
   conda create -y -n "mcit-$PROFILE" python=3.10 pip
   conda activate "mcit-$PROFILE"
   python -m pip install 'setuptools>=77,<81' wheel packaging ninja psutil 'numpy==1.23.5'
   python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
   ```

2. Install the method profile, `flash-attn`, and MCITlib in editable mode:

   ```bash
   python -m pip install --no-build-isolation -r "envs/$PROFILE.txt"
   MAX_JOBS="${MAX_JOBS:-4}" python -m pip install --no-build-isolation flash-attn==2.6.3
   python -m pip install --no-deps -e .
   mcitlib list
   ```

The default image LoRA plans use `bf16`. For a video backbone, install its own pinned worker environment with the matching CUDA toolkit. [Video runtime setup](docs/video-runtime.md#install-the-runtimes)

---

## Quick Start

To check the checkout on CPU, run `mcitlib config validate --json` in the [control environment](docs/public-start.md#1-verify-the-checkout-cpu-only). With local model weights and a GPU, try a one-step [image](docs/first-score-images.md) or [video](docs/first-score-video.md) smoke run before preparing a full benchmark. For bounded training on image benchmark samples, `mcitlib smoke --help` describes the preview and execution options. The steps below use an image backbone.

### 1. Configure Paths

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Set `model_root`, `data_root`, and `ckpt_root` in `configs/paths.yaml` (or override via `MCITLIB_MODEL_ROOT`, `MCITLIB_DATA_ROOT`, `MCITLIB_CKPT_ROOT`, and `MCITLIB_RESULTS_ROOT`). Logs and resume markers default to `logs/<benchmark>/<backbone>/<method>/`.

### 2. Download Models & Prepare Data

#### Base Model Weights (`model_root`)

Use [`tools/public_models.py`](tools/public_models.py) to inspect or download pinned public checkpoints per backbone into `model_root`. The script creates the exact directory names expected by v4 configs (including `mm_projector.bin` shipped inside the LLaVA and InternVL snapshots):

```bash
# Inspect exact Hugging Face URLs and target layout without downloading
python tools/public_models.py llava --root /path/to/models

# Download into model_root from the separate control environment
python -m pip install huggingface_hub==0.36.0
python tools/public_models.py llava --root /path/to/models --download
```

| Group | Expected Folders Under `model_root` | Approx. Size |
| --- | --- | --- |
| `llava` | `llava-v1.5-7b/` (contains `mm_projector.bin`), `clip-vit-large-patch14-336/` | ~14.2 GiB |
| `internvl` | `InternVL-Chat-ViT-6B-Vicuna-7B/` (contains `mm_projector.bin`), `InternViT-6B-224px/`, `clip-vit-large-patch14-336/` | ~36.3 GiB |
| `videollava` | `Video-LLaVA-7B/`, `LanguageBind_Image/`, `LanguageBind_Video_merge/`, `clip-vit-large-patch14-336/` | ~19.1 GiB |
| `videollama2` | `VideoLLaMA2-7B/`, `clip-vit-large-patch14-336/` | ~16.6 GiB |
| `judge` | `Qwen3-30B-A3B-Instruct-2507/` (local video judge for `cl_vista` & `general_video`) | ~56.9 GiB |

> **Notes:** (1) For `internvl`, v4 expects the exact directory name `InternVL-Chat-ViT-6B-Vicuna-7B` (not the legacy v3 `Internvl-chat-7b` name). (2) For `videollava` and `videollama2`, pass the model paths via `--video-node` and build a local `model_view` as documented in [Video runtime](docs/video-runtime.md#install-the-runtimes).

#### Benchmark Datasets (`data_root`)

| Benchmark | Primary Source | Root Under `data_root` (or `--video-node`) | Key Layout Notes |
| --- | --- | --- | --- |
| `ucit` | [HaiyangGuo/UCIT (`UCIT/` subtree)](https://huggingface.co/datasets/HaiyangGuo/UCIT) + [UCIT_ReplayData](https://huggingface.co/datasets/MLLM-CL/UCIT_ReplayData) / [UCIT_RouterData](https://huggingface.co/datasets/MLLM-CL/UCIT_RouterData) | `UCIT/` | Annotations live in `ImageNet-R/`, `ArxivQA/`, `VizWiz-caption/`, `IconQA/`, `CLEVR-Math/`, `Flickr30k-cap/`; image media resolves against `UCIT/` (`VizWiz/`, `CLEVR/`, `Flickr30k/`). |
| `mllm_dcl` | [MLLM-CL/MLLM-CL (`domain/`)](https://huggingface.co/datasets/MLLM-CL/MLLM-CL) + [MLLM-CL-ReplayData](https://huggingface.co/datasets/MLLM-CL/MLLM-CL-ReplayData) | `MLLM-CL/` | Flatten `domain/<task>` directly to `MLLM-CL/{RS,Med,AD,Sci,Fin}/` (no `domain/` prefix). |
| `mllm_acl` | [MLLM-CL/MLLM-CL (`ability/`)](https://huggingface.co/datasets/MLLM-CL/MLLM-CL) + [MLLM-CL-ReplayData](https://huggingface.co/datasets/MLLM-CL/MLLM-CL-ReplayData) | `MLLM-CL/` | Flatten train tasks to `{OCR,Math,VP,APP}/` and test splits to `{OCR_test,Math_test,CV-Benchv2,APP_test}/` (`VP_test` maps to `CV-Benchv2`). Place `llava_v1.5_7b_MathVista_MINI.xlsx` and `llava_v1.5_7b_MMT-Bench_ALL_openai_submission.tsv` in the repo root and export judge env vars (`.env.example`). |
| `general` | [LLaVA Eval (`eval.zip`)](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md#scripts) | `general_bench/` | Subdirs: `pope/`, `MME/`, `mmbench/`, `seed_bench/`. |
| `cl_vista` & `general_video` | [MLLM-CL/CL-VISTA](https://huggingface.co/datasets/MLLM-CL/CL-VISTA) & video suites | Bound in `--video-node` JSON | Uses `media` (`CL-VISTA/{Counting,Space,Traffic,Movie,GUI,Science,Sports,STAR}/`) and `general_media_root` / `general_video` (`MVBench`, `nextqa`, `LongVideoBench`, `MMBench-Video`, `MMVU`). |

<details>
<summary>Expected image <code>data_root</code> directory tree (or remap custom folders with <code>path_mappings</code>)</summary>

```text
<data_root>/
├── UCIT/
│   ├── ImageNet-R/{train.json, test_3000.json, train/, test/}
│   ├── ArxivQA/{train_4w.json, test_3000.json, replay.json, router.json, images/}
│   ├── VizWiz-caption/{train.json, test_3000.json, val_coco_type_3000.json, replay.json, router.json}
│   ├── VizWiz/{train/, val/}
│   ├── IconQA/{train.json, test_3000.json, replay.json, router.json, iconqa_data/}
│   ├── CLEVR-Math/{train_4w.json, test_3000.json, replay.json, router.json}
│   ├── CLEVR/images/{train/, val/}
│   ├── Flickr30k-cap/{train_brief_4w.json, test_3000.json, val_coco_type_3000.json, replay.json, router.json}
│   └── Flickr30k/{train/, val/}
├── MLLM-CL/
│   ├── RS/{train.json, test.json, images/}         # add non-empty router.json for MR-LoRA router stage 1
│   ├── Med/, AD/, Sci/, Fin/                       # each: train.json, test.json, replay.json, router.json, images/
│   ├── OCR/, Math/, VP/, APP/                      # train splits (+ replay.json, router.json on stages 2–4)
│   └── OCR_test/, Math_test/, CV-Benchv2/, APP_test/
└── general_bench/
    ├── pope/{llava_pope_test.jsonl, val2014/, coco/}
    ├── MME/{llava_mme.jsonl, MME_Benchmark_release_version/}
    ├── mmbench/mmbench_dev_20230712.tsv
    └── seed_bench/{llava-seed-bench-modified.jsonl, SEED-Bench.json, ...}
```

If your datasets already live under different directory names, remap them without moving files using `path_mappings` in [`configs/paths.example.yaml`](configs/paths.example.yaml) (longest prefix wins).

</details>

See the full file-by-file checklist and download commands in [Benchmark files and data layout](docs/benchmark-inputs.md) and [Judge environment example](.env.example).

### 3. Pre-Flight Check, Train, Evaluate & Metrics

Always run `mcitlib doctor` first on the target machine and GPUs, then run training/evaluation with `--gpus` matching your available devices:

```bash
# 1. Check the GPUs that will run the plan
mcitlib doctor --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1

# 2. Preview planned commands (zero execution)
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1 --dry-run

# 3. Full continual training & evaluation (resumable; global batch size 64 is preserved across GPU counts)
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1 --resume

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

On image benchmarks, `--validation-fixes` enables the repaired ModalPrompt continuation, MR-LoRA UCIT/DCL routing, KeepLoRA DCL stage-2 evaluation and seen-task DISCO and HiDe routing by default. For historical command templates, use `--no-validation-fixes`. See [image checkpoint recovery](docs/image-recovery.md) to rebuild legacy DISCO and HiDe statistics or reuse Octopus Stage1 adapters. Use the same selection for `doctor`, `train`, and `eval`. Both video benchmarks use `--video-node` and reject `--paths` and `--validation-fixes`. [Video training and general evaluation](docs/video-runtime.md)

For image MR-LoRA on MLLM-DCL, prepare the expert and router inputs, then run the expert sequence before the router sequence. The public MLLM-DCL release contains an empty stage-1 router annotation file (`router_DCL/task1.json` is `[]`). Before running `--sequence router`, provide the intended non-empty annotations at `RS/router.json`. The expert sequence can be run independently, and routed scores use retrospective routing over the full expert pool. [MR-LoRA evaluation protocol](docs/configuration.md#mr-lora-routed-image-evaluation)

```bash
# Run from the checkout root with Bash.
args=(--backbone llava --method mrlora --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0,1)
mcitlib train "${args[@]}" --sequence train --resume
mcitlib train "${args[@]}" --sequence router --resume
```

### Run efficiency

After an image run, add `--include-efficiency` to `mcitlib metrics` to include timing with accuracy. To compare wall time, GPU-hours and throughput across recorded runs, use the same paths and backbone.

```bash
mcitlib efficiency --backbone llava --benchmark mllm_dcl --paths configs/paths.yaml --all-methods --format markdown
```

---

## Repository Structure

```text
mcitlib/      Core Python package, CLI, runner, doctor, metrics, and backbone/method plugins
configs/      Method YAMLs, benchmark specs, DeepSpeed configs, and path templates
envs/         Modular pinned requirement files (image-common.txt + runtime profiles)
third_party/  Vendored LLaVA and PEFT sources, video source recipes and patches
assets/       Image SMoLoRA instruction embeddings
examples/     Example model configs for the four backbones
resources/    Project artwork
tools/        Model download helper, config utilities, and integrity checks
docs/         User guides, method notes, and maintainer contracts
site/         VitePress project page, interactive leaderboard, and online documentation portal
tests/        Unit, core, and integration tests
```

---

## Documentation

Browse the online [Project Page](https://ghy0501.github.io/MCITlib/), [Documentation Portal](https://ghy0501.github.io/MCITlib/guide/), and [Interactive Leaderboard](https://ghy0501.github.io/MCITlib/leaderboard.html), or read the repository index in [`DOCUMENTATION.md`](DOCUMENTATION.md):
- [CLI Reference](docs/cli-reference.md) — every command, option, and registry identifier
- [Public Quick Start](docs/public-start.md) & [First Image Score](docs/first-score-images.md)
- [Benchmark Data & Layout](docs/benchmark-inputs.md)
- [CL-VISTA and General Video Evaluation](docs/video-runtime.md) & [InternVL Guide](docs/internvl.md)
- Method contracts: [PCLR](docs/pclr.md), [SAME & SiGMA](docs/same_sigma_provenance.md), [Octopus](docs/octopus.md), [DGG](docs/dgg.md), [OLoRA / DISCO / HiDe](docs/llava_implementation.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md) & [Changelog](CHANGELOG.md)

---

## Development Checks

On Linux, install the development tools and run the CPU, lint, and provenance checks. The queue tests in `tests/core` require Linux process identity and pidfd support.

```bash
python -m pip install -e '.[dev]'
ruff check mcitlib tools tests
python tools/add_spdx.py --check
python tools/check_third_party.py
python -m pytest -q tests/core tests/unit/test_config_templates.py \
  tests/unit/test_registry_and_cli.py tests/unit/test_runner_execution.py \
  tests/unit/test_metrics.py tests/unit/test_gpus_and_parallel.py
```

See [`docs/ci.md`](docs/ci.md) for the full CI matrix.

---

## Citation & License

MCITlib accompanies [**Multimodal Continual Instruction Tuning Library and Benchmark**](https://arxiv.org/abs/2508.07307) (`arXiv:2508.07307`) and is released under the [Apache-2.0 License](LICENSE). Third-party upstream licenses, source acquisition recipes, and method provenance are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

<details>
<summary>BibTeX (MCITlib &amp; CL-VISTA)</summary>

```bibtex
@article{guo2025mcitlib,
  title={MCITlib: Multimodal Continual Instruction Tuning Library and Benchmark},
  author={Guo, Haiyang and Zhu, Fei and Zhao, Hongbo and Zeng, Fanhu and Liu, Wenzhuo and Ma, Shijie and Wang, Da-Han and Zhang, Xu-Yao},
  journal={arXiv preprint arXiv:2508.07307},
  year={2025}
}

@article{guo2026clvista,
  title={CL-VISTA: Benchmarking Continual Learning in Video Large Language Models},
  author={Guo, Haiyang and Shi, Yichen and Zhu, Fei and Liu, Wenzhuo and Zhao, Hongbo and Zeng, Fanhu and Ma, Shijie and Wang, Da-Han and Zhang, Xu-Yao},
  journal={arXiv preprint arXiv:2604.00677},
  year={2026}
}
```

</details>
