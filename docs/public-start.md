# First Run from a Public Checkout

Use a **source checkout** so configurations, method plugins, and vendored `third_party/` code stay aligned.

## 1. Verify the Checkout (CPU-Only)

```bash
git clone --branch v4 https://github.com/Ghy0501/MCITlib.git
cd MCITlib
git rev-parse HEAD
python3.10 -m venv .venv-control
source .venv-control/bin/activate
python -m pip install -e .
mcitlib list
mcitlib config validate --json
```

This lightweight control environment requires no GPU, weights, or datasets and verifies CLI planning and configuration validity.

## 2. Download Models

Inspect pinned model URLs and storage requirements before downloading into an external directory:

```bash
export RUNTIME_ROOT="$HOME/mcit-runtime"
export MODEL_ROOT="$RUNTIME_ROOT/models"
python tools/public_models.py llava --root "$MODEL_ROOT"
```

| Group | Primary Checkpoint | Additional Downloads | Approx. Size |
| --- | --- | --- | --- |
| `llava` | [LLaVA-1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b) | [CLIP ViT-L/14-336](https://huggingface.co/openai/clip-vit-large-patch14-336) | ~14.2 GiB |
| `internvl` | [InternVL-Chat-ViT-6B-Vicuna-7B](https://huggingface.co/OpenGVLab/InternVL-Chat-ViT-6B-Vicuna-7B) (LLaVA format) | [InternViT-6B-224px](https://huggingface.co/OpenGVLab/InternViT-6B-224px); CLIP for guidance methods | ~36.3 GiB |
| `videollava` | [Video-LLaVA-7B](https://huggingface.co/LanguageBind/Video-LLaVA-7B) | `LanguageBind_Image`, `LanguageBind_Video_merge`, CLIP | ~19.1 GiB |
| `videollama2` | [VideoLLaMA2-7B](https://huggingface.co/DAMO-NLP-SG/VideoLLaMA2-7B) | CLIP | ~16.6 GiB |
| `judge` | [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) | Official video judge for `cl_vista` | ~56.9 GiB |

Download inside the control environment (keep separate from GPU training environments):

```bash
python -m pip install huggingface_hub==0.36.0
python tools/public_models.py llava --root "$MODEL_ROOT" --download
```

## 3. Install a GPU Worker Environment

For image backbones (`llava` / `internvl`), use Python 3.10 on Linux (`x86_64`) with a CUDA toolkit matching your PyTorch wheel (e.g. CUDA 11.8):

```bash
# Choose llava (standard), llava-t437 (SEFE and KeepLoRA) or
# llava-modalprompt-ds126 (ModalPrompt). Run once per required profile.
PROFILE=llava
conda create -y -n "mcit-$PROFILE" python=3.10 pip
conda activate "mcit-$PROFILE"
python -m pip install 'setuptools>=77,<81' wheel packaging ninja psutil 'numpy==1.23.5'
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation -r "envs/$PROFILE.txt"
MAX_JOBS="${MAX_JOBS:-4}" python -m pip install --no-build-isolation flash-attn==2.6.3
python -m pip install --no-deps -e .
python -m pip check
```

Keep the three image profiles (`envs/llava.txt`, `envs/llava-t437.txt`, `envs/llava-modalprompt-ds126.txt`) and the video worker environments ([`video-runtime.md`](video-runtime.md)) in separate environments.

## 4. Run on Your Available GPUs

Create `configs/paths.yaml` from `configs/paths.example.yaml`, then pass `--gpus` matching whatever GPUs you have available (`0`, `0,1`, `2,3,4,5`, etc.). MCITlib preserves the effective global batch size by rescaling gradient accumulation / micro-batch size and chunking evaluation accordingly:

```bash
mcitlib doctor --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0
mcitlib train --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml --validation-fixes --gpus 0 --resume
mcitlib metrics --backbone llava --method lora_ft --benchmark mllm_dcl --paths configs/paths.yaml
```

| Next step | Guide |
| --- | --- |
| Try a tiny 1-step image smoke run (`LLaVA` / `InternVL`) | [First image score](first-score-images.md) |
| Try a tiny 1-step video smoke run | [First video score](first-score-video.md) |
| Prepare full benchmark datasets (`UCIT`, `MLLM-DCL`, `MLLM-ACL`, `CL-VISTA`) | [Benchmark sources and layout](benchmark-inputs.md) |
| Train and score the 8-task video sequence | [Video runtime](video-runtime.md) |
