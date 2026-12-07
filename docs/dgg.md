# Dynamic Gradient Guidance (DGG)

DGG approximates the missing gradient of earlier tasks with the displacement
from the preceding task's parameters. From task 2, it makes one Bernoulli draw
per optimizer step. On a successful draw it adds each parameter's
anchor displacement to its gradient, limiting the displacement norm to the
current gradient norm. The current task begins with a fresh LoRA; the preceding
checkpoint supplies the guidance anchor.

The implementation follows [DGG's paper](https://arxiv.org/abs/2511.15164)
and [official source](https://github.com/lisongze/DGG), commit
`f0c7d20552c00e33b05f15ff638894c0c34440bb` (Apache-2.0). Its pinned
Transformers and DeepSpeed submodules are respectively
`b73b600919dde4a48533f5b375c14c13fb91ce12` and
`11d998afb3922b571b72413f12d7d247eb1ecf24`.

DGG trains on UCIT, MLLM-DCL and MLLM-ACL with LLaVA or InternVL, and on CL-VISTA with Video-LLaVA or VideoLLaMA2. Checkpoints support their respective general evaluation suites. From task 2, DGG uses the Replay baseline's `replay_path`. Image plans resolve the images against `router_folder` when configured and otherwise use the task's training image folder.
Training hashes the input dataset and loads the previous task's adapter and non-LoRA parameters as an anchor.

The unified MCITlib configuration uses rank 32, alpha 64, bfloat16,
learning rate 2e-4, effective batch size 64, and V4 full-data epoch schedules (`1` per task for UCIT; `1, 3, 1, 2, 1` for MLLM-DCL; `3, 1, 1, 3` for MLLM-ACL; `1` per task for CL-VISTA). Its Bernoulli
probabilities by task are 0.1, 0.1, 0.1, 0.05, 0.05, and 0.1 on UCIT, and 0.1 on MLLM-DCL, MLLM-ACL, and CL-VISTA. Full-data image and video training use bf16 ZeRO-2 and natively support multi-GPU data parallelism (`--gpus 0,1` or `--gpus 0,1,2,3`, defaulting to 2 GPUs on image benchmarks with global batch size 64).
The hook runs just before `DeepSpeedZeroOptimizer.step()`, after microbatch accumulation and data-parallel reduction have produced ZeRO-2's full-batch `averaged_gradients`. Rank zero broadcasts its draw to all ranks. On active steps, the ranks sum the squared norms of their gradient slices to compute a single clipping factor for each parameter. This applies the original single-GPU step rule to the effective global batch.
Resume a checkpoint with the same world size, per-device batch, and accumulation (`dgg_reference.json` layout version 2, mode `optimizer_step`).

Train and evaluate full-data tasks in order. For an image run, set `PATHS` to your
paths file and `GPU` to a GPU selection such as `0,1` as in the example below.

```bash
mcitlib doctor --method dgg --benchmark ucit --paths "$PATHS" --gpus "$GPU"
mcitlib train --method dgg --benchmark ucit --task 1 --paths "$PATHS" --gpus "$GPU"
mcitlib eval --method dgg --benchmark ucit --after-task 1 --paths "$PATHS" --gpus "$GPU"
mcitlib train --method dgg --benchmark ucit --task 2 --paths "$PATHS" --gpus "$GPU"
mcitlib eval --method dgg --benchmark ucit --after-task 2 --paths "$PATHS" --gpus "$GPU"
```

Use `mllm_dcl` as the benchmark for the corresponding domain sequence. On one
GPU, the evaluation chunks run serially. The UCIT generator follows the DGG
release's RGB and image-processing path and uses a 128-token maximum; it
handles the prompt-prefix convention of the active LLaVA generation API.

A task output contains the adapter and non-LoRA weights, `dgg_reference.json`,
and `dgg_guidance.json`. The reference manifest binds input bytes, guidance
probability, and the preceding checkpoint. For tasks with an anchor, the guidance file records
`optimizer_steps`, `bernoulli_successes`, global gradient-tensor counts, and
each rank's local slices seen and modified. Task 1 records that it has no history. To resume a selected image task with
the same data and reference, pass `--dgg-resume-checkpoint` and a Trainer
checkpoint directory under that task's output. The native checkpoint
includes the optimizer, master weights, and RNG state. Each new DGG checkpoint
also contains `dgg_scheduler_v1.json`, which records the Trainer's separate
scheduler and its actual optimizer-group identity. Resume checks this sidecar
and fails clearly if it is missing or incompatible; older checkpoints without
it cannot be resumed as complete training state. Mid-task `--dgg-resume-checkpoint`
is currently exposed on the image CLI (`llava` and `internvl`); the CL-VISTA video
CLI uses step-level `--resume`.
