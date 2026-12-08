# Video runtime

Use this guide from a **release checkout** on a Linux x86_64 CUDA host to train and evaluate CL-VISTA or to run the [general video evaluation](#general-video-evaluation). Each video backbone uses its own worker environment. A third environment runs the local Qwen judge. Supply the model weights, tower weights, annotations and media.

## Supported methods

The 17 CLI method IDs for both backbones are `lora_ft`, `replay`, `moelora`, `mrlora`, `olora`, `clmoe`, `disco`, `hide`, `smolora`, `modalprompt`, `sefe`, `keeplora`, `pclr`, `same`, `sigma`, `dgg`, and `octopus`.

## Install the runtimes

Prepare the versioned native code once before launching a worker. It is intentionally not installed from PyPI. See [source provenance and offline preparation](video-dependencies.md) for the file checksums and the no-network alternative.

Run these Bash examples from the repository root, with Conda initialized. Replace `/absolute/path/to/video-runtime` with a private, user-owned directory (not the checkout). Use a compatible NVIDIA driver, CUDA development toolkit, C++ compiler, Ninja, and sufficient host memory and writable space for compiled extensions, optimizer offload, checkpoints and scores. The Torch wheel supplies runtime libraries, **not** the compiler. Video-LLaVA's doctor actually loads the DeepSpeed CPUAdam extension.

| Environment | Python | Torch / CUDA build | Transformers | FlashAttention in reference env |
| --- | --- | --- | --- | --- |
| [Video-LLaVA](../envs/videollava.txt) | 3.10 | 2.0.1 / cu117 | 4.31.0 | 2.6.3 |
| [VideoLLaMA2](../envs/videollama2.txt) | 3.10 | 2.2.0 / cu118 | 4.40.0 | 2.5.8 |
| [Judge](../envs/video-judge.txt) | 3.10 | 2.6.0 / cu118 | 4.57.6 | 2.7.3 (optional backend) |

The files pin the runtime packages; they are not complete machine images. A fresh checkout contains **source recipes**, not installed video packages: run the preparation and checksum commands below. The [public quick start](public-start.md) lists the matching model, towers and judge. A worker must load PEFT 0.4.0 from **its own environment**. Do not install the image-backbone requirements or add image PEFT to your shell's `PYTHONPATH`.

```bash
export RUNTIME_ROOT=/absolute/path/to/video-runtime
export RESULTS_ROOT="$RUNTIME_ROOT/results"
export NODE="$RUNTIME_ROOT/node.json"
export JUDGE_MODEL="$RUNTIME_ROOT/models/Qwen3-30B-A3B-Instruct-2507"
mkdir -p -m 700 "$RUNTIME_ROOT" "$RESULTS_ROOT"

# With a full v4 Git clone (which includes the historical parent commit):
python3 tools/prepare_video_sources.py --output "$RUNTIME_ROOT/sources" --from-git .
# With a shallow clone or a source archive, use --fetch instead of --from-git .
python3 tools/prepare_video_sources.py --output "$RUNTIME_ROOT/sources" --check

# Each invocation creates and installs one independent environment.
install_video_env() (
  set -e
  export MAX_JOBS="${MAX_JOBS:-4}"
  case "$1" in
    videollava)   cu=cu117; pt=2.0.1; vision=0.15.2; fa=2.6.3 ;;
    videollama2)  cu=cu118; pt=2.2.0; vision=0.17.0; fa=2.5.8 ;;
    video-judge)  cu=cu118; pt=2.6.0; vision=; fa= ;;
    *) return 2 ;;
  esac
  conda create -y -c conda-forge -p "$RUNTIME_ROOT/envs/$1" python=3.10 pip
  conda activate "$RUNTIME_ROOT/envs/$1"
  python -m pip install -c "envs/$1.txt" numpy 'setuptools>=77,<81' wheel packaging ninja psutil
  wheels=("torch==$pt+$cu")
  if [[ -n "$vision" ]]; then wheels+=("torchvision==$vision+$cu"); fi
  if [[ "$1" == videollama2 ]]; then wheels+=("torchaudio==$pt+$cu"); fi
  python -m pip install --index-url "https://download.pytorch.org/whl/$cu" "${wheels[@]}"
  python -m pip install --no-build-isolation -r "envs/$1.txt"
  if [[ -n "$fa" ]]; then python -m pip install --no-build-isolation "flash-attn==$fa"; fi
  python -m pip install --no-deps -e .
  python -m pip check
)
install_video_env videollava
install_video_env videollama2
install_video_env video-judge
```

For a single backbone, skip the other worker installation. If FlashAttention is supplied as a binary wheel, install the matching **Python, Torch, CUDA and C++ ABI** build in place of its source install. For a source build, select the compatible toolkit and compiler for that environment before running the function. Limit build parallelism with `MAX_JOBS` on memory-constrained hosts.

On minimal Linux images the pinned OpenCV wheels may need system OpenGL/X11 runtime libraries (including `libGL.so.1`); `pip check` cannot detect missing shared libraries. In each video worker, verify `python -c 'import cv2, decord; print(cv2.__version__, decord.__version__)'` before loading weights. If imports fail, provision the missing system library in the worker image or ask its maintainer. The tiny video demo additionally needs OpenCV's FFmpeg MPEG-4 writer.

## Bind models and data

The worker expects the prepared sources under `RUNTIME_ROOT/sources`. Set `native_sources` in the node JSON or export `MCITLIB_VIDEO_SOURCES` to use a different prepared directory.

```bash
BACKBONE=videollava  # choose the installed worker: videollava or videollama2
conda activate "$RUNTIME_ROOT/envs/$BACKBONE"
python -m mcitlib.backbones.video.binding --root "$RUNTIME_ROOT" > "$NODE"
```

Edit the generated JSON when a path differs. This is a path template; it does not create model views, check files or subsample full data. Keep it private. The defaults are:

| Under the runtime root | What belongs there |
| --- | --- |
| `models/Video-LLaVA-7B` | Model/tokenizer directory; its `config.json` must point `mm_image_tower` at the local `LanguageBind_Image` and `mm_video_tower` at `LanguageBind_Video_merge`. |
| `models/VideoLLaMA2-7B` | VideoLLaMA2 Mistral 7B model/tokenizer with STC connector; set `mm_vision_tower` to the local `clip-vit-large-patch14-336`. |
| `models/<tower>` | The tower directories above. The auxiliary CLIP directory also needs its text assets for methods such as DISCO, HiDe, SAME and ModalPrompt. |
| `envs/videollava`, `envs/videollama2` | Worker prefixes; the active Python prefix must match the chosen binding. |
| `data/full/<domain>/` | Full-data `train.json`, `test_questions.json`, `test_answers.json`. Bind `replay_path` for Replay and for DGG from stage 2 onward, or `router_path` for MR-LoRA. |
| `media/` | Video files preserving the relative paths in the annotations. |
| `checkpoints/`, `results/`, `logs/runner/` | Writable outputs. Keep method history until later tasks and evaluation finish. |

The [example model configs](../examples) illustrate tower fields. Their paths are placeholders and `transformers_version` records checkpoint metadata. Install the worker version listed above and copy the config from the snapshot you will run.

If you downloaded a pinned snapshot into `$RUNTIME_ROOT/models` with `tools/public_models.py`, create a local model view before using the worker. Run this example from the checkout root once per installed backbone with the freshly generated node (remove any existing `$RUNTIME_ROOT/views/<model>` directory before re-running). It creates a new directory, links the snapshot's weights and tokenizer there, writes a separate config with local tower paths, and updates the selected model entry:

```bash
PYTHONPATH=. python - "$NODE" "$BACKBONE" <<'PY'
import json, sys
from pathlib import Path
from tools.first_score_video import model_view

node_file, backbone = Path(sys.argv[1]), sys.argv[2]
node = json.loads(node_file.read_text())
base = Path(node["models"][backbone]["model_view"])
view = Path(node["runtime_root"]) / "views" / base.name
view.parent.mkdir(exist_ok=True)
model_view(backbone, base.parent, view)
node["models"][backbone]["model_view"] = str(view)
node_file.write_text(json.dumps(node, indent=2) + "\n")
PY
```

For a custom model layout, point `model_view` at a directory containing your weights, tokenizer and a **copy** of the model config. Set its tower paths to the same absolute directories as `models.<backbone>.towers` in the node.

The domain order is `counting, space, traffic, movie, gui, science, sports, star`. Supply full-data JSON arrays: training rows have `video` (relative filename including extension) and `conversations`; test questions have `video_name` (relative stem), `question_id`, `question`; answers have the matching `question_id` and `answer`. IDs must pair one-to-one without changing type, and must remain unique when converted to strings for scoring. Bind the full annotation files under `tasks.<domain>.full`.

## Start the judge first

In a second shell on the **same host**, set the same `RUNTIME_ROOT`, `RESULTS_ROOT` and `JUDGE_MODEL` as above. The reference judge is **Qwen3-30B-A3B-Instruct-2507**. Provide the complete local checkpoint and tokenizer with chat template.

```bash
conda activate "$RUNTIME_ROOT/envs/video-judge"
python -m mcitlib.backbones.video.judge_service \
  --runtime-root "$RUNTIME_ROOT" --results-root "$RESULTS_ROOT" \
  --model-path "$JUDGE_MODEL"
```

Wait for **`judge_ready`**, not just the existence of `control/judge.sock`. Leave this terminal running until scoring finishes; Ctrl-C stops it. Use a user-owned runtime root that is not group/world writable and a private `control` directory (0700). The client uses a local Unix socket, not an API key or HTTP endpoint. If using FlashAttention 2, install the compatible `flash-attn==2.7.3` build in the **judge** environment and pass `--attn-implementation flash_attention_2`. Omitting the flag leaves attention selection to Transformers. Record the backend and batch size when comparing scores.

## Train and evaluate

In the worker shell, choose one backbone and activate its matching prefix. Run the block once per desired backbone; the shared run ID below is safe across the two because outputs include the backbone name.

```bash
BACKBONE=videollava       # or: BACKBONE=videollama2
conda activate "$RUNTIME_ROOT/envs/$BACKBONE"
RUN=full-run
common=(--backbone "$BACKBONE" --method lora_ft --benchmark cl_vista
        --video-node "$NODE" --video-run-id "$RUN" --gpus "${CUDA_VISIBLE_DEVICES:?Set the worker GPU IDs}")

# Inspect the full-data plan without loading weights. The next two commands DO use GPUs.
mcitlib train "${common[@]}" --task 1 --dry-run
mcitlib doctor "${common[@]}"
mcitlib train "${common[@]}" --task 1
```

`train --task 1` runs full-data training, reloads the checkpoint, generates held-out answers, then scores them. For task 2, use the **same** method, backbone and run ID with `--task 2` so the preceding checkpoint is found. Use a fresh run ID when changing inputs or settings. To run all eight tasks sequentially, omit `--task`:

```bash
mcitlib train "${common[@]}" --dry-run
```

All 17 methods have CL-VISTA plans for both backbones. The planner rescales per-device batch size and gradient accumulation across compatible GPU counts. CL-VISTA MR-LoRA requires the full retrospective expert/router training plan, with all eight expert and router inputs bound. Run it using `mcitlib train` with the task selector omitted. Standalone MR-LoRA checkpoint evaluation is available on the general video suite below.

### Inference from a saved checkpoint

`mcitlib eval --after-task N` generates and scores each seen domain from checkpoint N without training. Use the same run ID and checkpoint root. A successful training run already scored those cells, so for a second evaluation choose a **fresh results directory** under the judge's authorized tree. This example reuses task 1 from the preceding block; run it once per backbone:

```bash
EVAL_NODE="$RUNTIME_ROOT/node-eval.json"
python - "$NODE" "$RESULTS_ROOT/reeval-01" > "$EVAL_NODE" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    node = json.load(f)
node["results"] = sys.argv[2]
print(json.dumps(node, indent=2))
PY
mcitlib eval --backbone "$BACKBONE" --method lora_ft --benchmark cl_vista \
  --video-node "$EVAL_NODE" --video-run-id "$RUN" \
  --gpus "${CUDA_VISIBLE_DEVICES:?Use the worker allocation}" --after-task 1
```

### Check or score one cell

For the original task-1 run, inspect:

```bash
CELL="$RESULTS_ROOT/full/$BACKBONE/lora_ft/$RUN/task1/counting"
wc -l "$CELL/predictions.jsonl"
cat "$CELL/native-score/results.txt"
```

`predictions.jsonl` carries one `id`, `question`, `answer` and `pred` per held-out row. The judge assigns 0-5 per row; the normalized cell mean is 20 times the raw mean (not exact-match accuracy). Check the sample count against the expected held-out denominator. Per-ID judgments live under `native-score/qwen/`, combined judgments in `native-score/scores.json`.

To defer CL-VISTA judge calls, add `--skip-score` to `train` or `eval`. After the judge is ready, submit each **unscored** cell without repeating training or inference:

```bash
python -m mcitlib.backbones.video.score_client \
  "$RUNTIME_ROOT/control" "$CELL/predictions.jsonl"
```

A successful reply says `scored` and includes the count and result path. The service only accepts a file named `predictions.jsonl` under its configured results root and refuses to overwrite an existing `native-score` directory. An absent or incomplete judgment is not a zero-score benchmark result.

### Compute CL-VISTA continual metrics

For an eight-stage run, each row of the matrix contains the normalized judge score (0–100) for each domain seen so far, in CL-VISTA order. The example reads all 36 cells from a full-data LoRA-FT run, checks each sample count against the bound held-out questions, then passes the completed matrix file to `mcitlib metrics`. Set `NODE` and `RESULTS_ROOT` to the binding and results tree used for this evaluation.

```bash
RUN_ROOT="$RESULTS_ROOT/full/$BACKBONE/lora_ft/$RUN"
(
set -e
python - "$NODE" "$RUN_ROOT" <<'PY'
import json, sys
from pathlib import Path
from mcitlib.backbones.video.workflow import TASKS

node = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
expected = {
    domain: len(json.loads(Path(node["tasks"][domain]["full"]["test_q_path"]).read_text()))
    for domain in TASKS
}
matrix = []
for stage in range(1, len(TASKS) + 1):
    row = []
    for domain in TASKS[:stage]:
        path = root / f"task{stage}" / domain / "native-score" / "results.txt"
        fields = dict(line.split(": ", 1) for line in path.read_text().splitlines())
        count = int(fields["Number of samples"])
        score = float(fields["Normalized Average Score (0-100)"])
        if count != expected[domain] or count < 1 or not 0 <= score <= 100:
            raise ValueError(f"Invalid cell {path}: count={count}, expected={expected[domain]}, score={score}")
        row.append(score)
    matrix.append(row)
(root / "matrix.json").write_text(json.dumps({"tasks": TASKS, "matrix": matrix}, indent=2) + "\n")
PY
mcitlib metrics --run-dir "$RUN_ROOT/matrix.json"
)
```

For another sequential method, substitute its method ID in `RUN_ROOT`. MR-LoRA stores judged answers under `<run>/routed/taskN/<domain>/` and uses the full eight-expert pool at every router stage. To summarize that protocol, set `RUN_ROOT` to `<run>/routed` and identify the resulting metrics as **retrospective routing**. Early stages can select experts trained on later domains.

## General video evaluation

`general_video` evaluates five external datasets with the same node binding. Prepare the [five dataset inputs](benchmark-inputs.md#general-video-evaluation), then use the chosen backbone's worker environment. `--after-task 0` loads the base model. Stages 1–8 load checkpoints from the CL-VISTA run with the same mode, backbone, method and run ID. The default stage is 8.

```bash
general=(--benchmark general_video --backbone "$BACKBONE" --method lora_ft
         --video-node "$NODE" --video-run-id "$RUN"
         --gpus "${CUDA_VISIBLE_DEVICES:?Set the worker GPU IDs}")
mcitlib eval "${general[@]}" --after-task 0 --dry-run
# Evaluate the task-1 checkpoint trained above and defer open-ended judging.
mcitlib eval "${general[@]}" --after-task 1 --skip-score
```

For a base-model run, remove `--dry-run` from the first command. For MR-LoRA after stage N, set `--method mrlora` and the corresponding training run ID. The stage-N router selects among experts 1 through N, and the selected expert answers each question. Each dataset directory records `routing_summary.json` with expert use and fallback counts.

Results are written to `<node.results>/general_video/full/<backbone>/<method>/<run>/after_taskN/<dataset>/`. MVBench and LongVideoBench produce multiple-choice accuracy in `score.json` even with `--skip-score`. NExT-QA and MMBench-Video use the judge's normalized mean in `native-score/results.txt`. MMVU combines multiple-choice and open-ended results by sample count. While its `score.json` has `oe_pending: true`, only the multiple-choice subset has a score. Wait for the open-ended judgments before reporting a full MMVU result.

After the task-1 deferred run above, start the judge, then complete the missing scores. Set `MMVU_DATA` to the directory containing the bound MMVU question and answer files, or substitute their paths from the dry run:

```bash
OUT="$RESULTS_ROOT/general_video/full/$BACKBONE/lora_ft/$RUN/after_task1"
for dataset in nextqa mmbench_video; do
  python -m mcitlib.backbones.video.score_client "$RUNTIME_ROOT/control" "$OUT/$dataset/predictions.jsonl"
done
python -m mcitlib.backbones.video.general_score --eval-type mixed \
  --questions "${MMVU_DATA:?Set the MMVU annotation directory}/MMVU_test_q.json" \
  --answers "$MMVU_DATA/MMVU_test_a.json" --predictions "$OUT/mmvu/predictions.jsonl" \
  --judge-dir "$RUNTIME_ROOT/control" --output "$OUT/mmvu/score.json"
```

Check MMVU's `oe_pending` is false and the split counts match your annotations before reporting the combined score.
